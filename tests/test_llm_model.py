"""Opt-in real-weight checks: RUN_LLM_MODEL_TESTS=1 make test. Never downloads."""
import json
import os
import unittest

import numpy as np
from scipy.special import logsumexp

from src.common import ROOT, intents
from src.llm_backend import CpuEngine
from src.prompts import render_prompt


@unittest.skipUnless(os.environ.get("RUN_LLM_MODEL_TESTS") == "1", "Set RUN_LLM_MODEL_TESTS=1 to check downloaded CPU model weights")
class RealModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config_path = ROOT / os.environ.get("LLM_TEST_CONFIG", "configs/llm_pilot.json")
        cls.cfg = json.loads(config_path.read_text())
        cls.engine = CpuEngine(cls.cfg)

    @classmethod
    def tearDownClass(cls):
        cls.engine.close()

    def test_cpu_generation_and_complete_label_scores_match_naive_scoring(self):
        engine = self.engine
        self.assertIsNone(engine._cpu_devices[0])
        self.assertEqual(engine.model.model_params.n_gpu_layers, 0)
        self.assertFalse(engine.model.context_params.op_offload)
        taxonomy = intents()
        prompt = render_prompt("Where is my package? Please check its tracking status.", taxonomy)
        generated = engine.generate(prompt)
        self.assertTrue(generated["raw_output"].strip())
        scored = engine.score(prompt, sorted(taxonomy))
        self.assertAlmostEqual(sum(scored["normalized_candidate_scores"].values()), 1.0)
        prefix = engine.tokenize(prompt)
        for label in ["track_order", "track_refund", "contact_human_agent"]:
            engine._prefill(prefix)
            expected = []
            suffix = scored["candidate_token_ids"][label]
            for i, token in enumerate(suffix):
                logits = engine._next_logits().astype(np.float64)
                expected.append(float(logits[token] - logsumexp(logits)))
                if i < len(suffix) - 1:
                    engine._advance(token)
            np.testing.assert_allclose(scored["candidate_token_logprobs"][label], expected, atol=1e-5, rtol=1e-5)
        # A different query must not contaminate a subsequent cached prediction.
        engine.generate(render_prompt("I want to cancel my order.", taxonomy))
        repeated = engine.score(prompt, sorted(taxonomy))
        for label in taxonomy:
            self.assertAlmostEqual(scored["candidate_scores"][label], repeated["candidate_scores"][label], places=3)


if __name__ == "__main__":
    unittest.main()
