import contextlib
import fcntl
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.response_icl import run
from src.common import sha256, write_json, write_jsonl

try:
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


class QueueAndMetricTests(unittest.TestCase):
    def test_waits_for_training_then_holds_lock_and_rejects_failed_queue(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            batch=Path(directory)
            write_json(batch/'queue.json',{'status':'running','current_specialist':'orders'})
            original=(batch/'.queue.lock').open('a')
            fcntl.flock(original,fcntl.LOCK_EX)
            def finish(_):
                write_json(batch/'queue.json',{'status':'complete'})
                for group in ['orders','delivery','refunds','escalation']:
                    write_json(batch/group/'run.json',{'status':'complete'})
                fcntl.flock(original,fcntl.LOCK_UN)
            with patch.object(run.time,'sleep',side_effect=finish) as sleep:
                with run.wait_for_specialists(batch):
                    with (batch/'.queue.lock').open('a') as another:
                        with self.assertRaises(BlockingIOError):
                            fcntl.flock(another,fcntl.LOCK_EX|fcntl.LOCK_NB)
                sleep.assert_called_once()
            original.close()
            write_json(batch/'queue.json',{'status':'failed'})
            with self.assertRaisesRegex(RuntimeError,'before completion'):
                with run.wait_for_specialists(batch):pass

    def test_reference_aggregation_is_token_weighted(self):
        records=[{'reference_loss_sum':2.,'reference_tokens':1,'raw_response':'a','stop_reason':'eos','generation_seconds':1},
                 {'reference_loss_sum':2.,'reference_tokens':3,'raw_response':'b','stop_reason':'length','generation_seconds':2}]
        summary=run.summarize(records)
        self.assertEqual(summary['reference_nll'],1.)
        self.assertEqual(summary['length_limited'],1)
        self.assertEqual(summary['generation_seconds'],3)

    def test_completed_replies_are_verified_before_reuse(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)
            path=folder/'condition/predictions.jsonl'
            write_jsonl(path,[{'example_id':'example','fingerprint':'same','raw_response':'hello'}])
            state={'fingerprint':'same','query_ids':['example'],'conditions':{'condition':{'predictions_sha256':sha256(path)}}}
            run.verify_completed(folder,state)
            path.write_text(path.read_text().replace('hello','changed'))
            with self.assertRaisesRegex(ValueError,'checksum mismatch'):
                run.verify_completed(folder,state)

    @unittest.skipUnless(HAVE_TORCH,'Use .venv-responses for actual tensor checks')
    def test_reference_loss_masks_prompt_and_uses_causal_positions(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        model=Qwen2ForCausalLM(Qwen2Config(vocab_size=64,hidden_size=16,intermediate_size=32,num_hidden_layers=1,
                    num_attention_heads=2,num_key_value_heads=1,max_position_embeddings=64,sliding_window=None)).eval()
        class Tokenizer:
            eos_token='!'
            def __call__(self,text,**kwargs):return {'input_ids':[ord(c)%40+3 for c in text]}
        tokenizer=Tokenizer()
        total,count=run.reference_loss(model,tokenizer,'abc','de','cpu')
        ids=torch.tensor([tokenizer('abcde!')['input_ids']])
        with torch.inference_mode():logprobs=model(ids,use_cache=False).logits.log_softmax(-1)
        expected=sum(-float(logprobs[0,i-1,ids[0,i]]) for i in range(3,6))
        self.assertEqual(count,3)
        self.assertAlmostEqual(total,expected,places=5)

    @unittest.skipUnless(HAVE_TORCH,'Use .venv-responses for actual tensor checks')
    def test_generation_never_receives_query_reference(self):
        class Tokens(dict):
            def __init__(self,ids):super().__init__(input_ids=torch.tensor([ids]),attention_mask=torch.ones((1,len(ids)),dtype=torch.long))
            def __getattr__(self,name):return self[name]
            def to(self,device):return self
        class Tokenizer:
            eos_token_id=2
            pad_token_id=0
            def __call__(self,text,**kwargs):
                self.received=text
                return Tokens([10,11,12])
            def decode(self,ids,**kwargs):return 'generated reply'
        class Model:
            def generate(self,**kwargs):
                self.received=kwargs['input_ids'].clone()
                return torch.tensor([[10,11,12,20,2]])
        tokenizer=Tokenizer();model=Model()
        with patch.object(torch.cuda,'synchronize'):
            result=run.generate_one(model,tokenizer,'QUESTION ONLY',{'reference_response':'REFERENCE SECRET'},
                                    {'max_new_tokens':10,'context_tokens':64,'score_reference_nll':False},'cpu')
        self.assertEqual(tokenizer.received,'QUESTION ONLY')
        self.assertEqual(result['stop_reason'],'eos')
        self.assertEqual(result['raw_response'],'generated reply')


if __name__=='__main__':unittest.main()
