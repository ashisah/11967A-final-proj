"""CPU-only greedy inference and complete-label likelihoods from raw logits.

The pinned llama-cpp-python API supplies raw logits directly. Only the last
position is requested: no context-length x vocabulary logit matrix is needed.
Candidate branches share the prompt KV cache and common label-token prefixes.
"""
from __future__ import annotations

import time
import ctypes
from threading import Lock
from unittest.mock import patch

import numpy as np
from scipy.special import logsumexp

from .download_model import file_hash, verify_model

_INITIALIZATION_LOCK = Lock()


def score_token_sequences(sequences, next_logits, advance, rewind, prefix_length):
    """Teacher-force a token trie. Callbacks allow verification against an oracle."""
    tree = {}
    for label, tokens in sequences.items():
        node = tree
        for token in tokens:
            node = node.setdefault(token, {})
        node.setdefault(None, []).append(label)
    result = {}

    def visit(node, depth, token_logprobs):
        for label in node.get(None, []):
            result[label] = list(token_logprobs)
        children = sorted(token for token in node if token is not None)
        if not children:
            return
        logits = np.asarray(next_logits(), dtype=np.float64)
        log_probs = logits - logsumexp(logits)
        for token in children:
            branch = node[token]
            values = [*token_logprobs, float(log_probs[token])]
            if any(key is not None for key in branch):
                rewind(prefix_length + depth)
                advance(token)
                visit(branch, depth + 1, values)
            else:
                for label in branch.get(None, []):
                    result[label] = values

    visit(tree, 0, [])
    return result


class CpuEngine:
    def __init__(self, cfg):
        try:
            import llama_cpp
        except ImportError as exc:
            raise RuntimeError("Install the CPU inference dependencies with make setup-llm") from exc
        self.api = llama_cpp
        self.cfg = cfg
        tick = time.perf_counter()
        path = verify_model(cfg)
        settings = cfg["inference"]
        # 0.3.37 forces Metal ON at build time on macOS and its high-level API
        # does not expose model_params.devices. A NULL-terminated EMPTY device
        # array means CPU only; a NULL array pointer instead auto-selects GPUs.
        # Override only the parameter factory during serialized initialization.
        # Keep the array alive for the model lifetime and restore the API after.
        self._cpu_devices = (ctypes.c_void_p * 1)()
        low_level = llama_cpp.llama_cpp
        with _INITIALIZATION_LOCK:
            default_params = low_level.llama_model_default_params

            def cpu_params():
                params = default_params()
                params.devices = ctypes.addressof(self._cpu_devices)
                return params

            with patch.object(low_level, "llama_model_default_params", cpu_params):
                self.model = llama_cpp.Llama(
                    model_path=str(path), n_gpu_layers=0, offload_kqv=False, op_offload=False,
                    n_ctx=settings["context_tokens"], n_batch=settings["batch_tokens"],
                    n_ubatch=settings["batch_tokens"], n_threads=settings["cpu_threads"],
                    n_threads_batch=settings["cpu_threads"], seed=cfg["seed"],
                    logits_all=False, embedding=False, flash_attn=False, verbose=False,
                )
        if self.model.metadata.get("general.architecture") != "qwen2":
            self.model.close()
            raise ValueError("This prompt/backend supports only the configured Qwen2.5 architecture")
        self.end_tokens = self.model.tokenize(b"<|im_end|>", add_bos=False, special=True)
        if len(self.end_tokens) != 1:
            self.model.close()
            raise ValueError("Expected exactly one Qwen end-of-answer token")
        library = llama_cpp.llama_cpp._lib._name
        self.backend_info = {"system_info": llama_cpp.llama_print_system_info().decode("utf-8"),
                             "native_library_sha256": file_hash(library),
                             "explicit_empty_gpu_device_list": True, "op_offload": False}
        self.load_seconds = time.perf_counter() - tick

    def close(self):
        self.model.close()

    def tokenize(self, prompt):
        return self.model.tokenize(prompt.encode("utf-8"), add_bos=False, special=True)

    def _prefill(self, tokens):
        previous = self.model.input_ids[:self.model.n_tokens]
        shared = 0
        for a, b in zip(previous, tokens):
            if a != b:
                break
            shared += 1
        # Re-evaluate at least the last token so its logits are available.
        shared = min(shared, len(tokens) - 1)
        # Quantized matrix kernels can differ between batched and one-token
        # evaluation. Reuse only complete, aligned prefill batches, so a query
        # has identical batch geometry after another query or a fresh resume.
        shared = (shared // self.model.n_batch) * self.model.n_batch
        self.model.n_tokens = shared
        self.model.eval(tokens[shared:])
        return shared

    def _next_logits(self):
        pointer = self.api.llama_get_logits_ith(self.model.ctx, -1)
        if not pointer:
            raise RuntimeError("The backend did not return next-token logits")
        return np.ctypeslib.as_array(pointer, shape=(self.model.n_vocab(),)).copy()

    def _rewind(self, length):
        # eval() removes KV entries after n_tokens before appending each branch.
        self.model.n_tokens = length

    def _advance(self, token):
        self.model.eval([token])

    def check_context(self, tokens, answer_length):
        if len(tokens) + answer_length > self.cfg["inference"]["context_tokens"]:
            raise ValueError(f"Prompt needs {len(tokens)} + {answer_length} answer tokens; context overflow. No input was truncated.")

    def generate(self, prompt):
        tokens = self.tokenize(prompt)
        limit = self.cfg["inference"]["max_new_tokens"]
        self.check_context(tokens, limit)
        tick = time.perf_counter()
        shared = self._prefill(tokens)
        generated, finish = [], "length"
        for _ in range(limit):
            token = int(np.argmax(self._next_logits()))
            if token in {self.model.token_eos(), *self.end_tokens}:
                finish = "eos"
                break
            generated.append(token)
            if len(generated) < limit:
                self._advance(token)
        return {"raw_output": self.model.detokenize(generated, special=True).decode("utf-8", errors="replace"),
                "prompt_tokens": len(tokens), "output_tokens": len(generated) + int(finish == "eos"),
                "generated_token_ids": generated, "finish_reason": finish,
                "cached_prompt_tokens": shared, "inference_seconds": time.perf_counter() - tick}

    def score(self, prompt, labels, normalization="sum"):
        if normalization not in {"sum", "mean"}:
            raise ValueError("Unknown score normalization")
        tick = time.perf_counter()
        tokens = self.tokenize(prompt)
        sequences = {}
        for label in labels:
            full = self.tokenize(prompt + label)
            if full[:len(tokens)] != tokens:
                raise ValueError("Label tokenization changed the prompt boundary")
            sequences[label] = full[len(tokens):] + self.end_tokens
        self.check_context(tokens, max(map(len, sequences.values())))
        shared = self._prefill(tokens)
        token_logprobs = score_token_sequences(sequences, self._next_logits, self._advance, self._rewind, len(tokens))
        scores = {label: float(sum(values) / (len(values) if normalization == "mean" else 1))
                  for label, values in token_logprobs.items()}
        normalizer = float(logsumexp(list(scores.values())))
        probabilities = {label: float(np.exp(score - normalizer)) for label, score in scores.items()}
        best = min(labels, key=lambda label: (-scores[label], label))
        ordered = sorted(scores.values(), reverse=True)
        return {"raw_output": None, "parsed_prediction": best, "valid_output": True,
                "recovered_prediction": None, "invalid_reason": None,
                "prompt_tokens": len(tokens), "candidate_token_ids": sequences,
                "candidate_token_logprobs": token_logprobs, "candidate_scores": scores,
                "normalized_candidate_scores": probabilities, "max_normalized_score": probabilities[best],
                "top_two_score_margin": ordered[0] - ordered[1], "score_normalization": normalization,
                "score_note": "Uncalibrated relative scores over allowed complete labels, including <|im_end|>; not correctness probabilities.",
                "cached_prompt_tokens": shared, "inference_seconds": time.perf_counter() - tick}
