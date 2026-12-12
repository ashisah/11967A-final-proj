# Evidence-grounded customer support

Course project report: **Ashley Sah**.

This project compares three systems for answering customer-support questions using a fictional company policy and simulated order records:

1. **In-context learning (ICL):** original Qwen2.5-1.5B-Instruct with twelve fixed training examples in each prompt.
2. **Generalist:** the same base model with one LoRA adapter trained on all twelve request types.
3. **Routed specialists:** four independently trained LoRA adapters selected by a TF-IDF/logistic-regression router.

The groups cover orders, delivery, refunds, and human help. Every system receives the same policy and record for a question. Replies describe supported next steps; they do not perform transactions.

## Results

| System | Test BERTScore F1 | Estimated training cost | Estimated generation / 1,000 replies |
|---|---:|---:|---:|
| ICL, guided, twelve examples | 0.874074 | USD 0.00 | USD 0.65 |
| Generalist | 0.981518 | USD 3.66 | USD 1.02 |
| TF-IDF specialists | 0.982525 | USD 3.64 total | USD 1.04 |

All systems were evaluated on the same 1,020 held-out messages. The specialists-minus-generalist F1 difference is 0.001007, with a paired 95% confidence interval of [-0.000498, 0.002669], based on 2,000 resamples of duplicate groups. This does not establish a reliable specialization advantage. The generalist is the simpler practical choice, with almost the same score and slightly lower measured generation cost.

Cost scenarios use an assumed USD 1.212/hour for g5.2xlarge in us-east-1, not an account-specific invoice. Generation costs exclude loading, routing, reference scoring, storage, and idle time. ICL's zero training cost excludes prompt-development experiments. See the report for scope and limitations. BERTScore measures reference similarity, not factual accuracy. No systematic human factual-correctness rating is claimed.

## Start here

- [Final report (PDF)](output/pdf/11967-HW12-Ashley-Sah-Final-Report.pdf)
- [LaTeX source](reports/11967-HW12-Ashley-Sah-Final-Report.tex)
- [Methods and reproduction](docs/REPRODUCTION.md)
- [Upload to GitHub](docs/UPLOAD.md)
- [Saved test scores](results/responses/test_gpu/v1/metrics/bertscore-v1/comparison.md)
- [Policy](configs/responses/company_policy.v1.json), [evidence contract](configs/responses/context_contract.v1.json), and [intent definitions](configs/intents.json)
- [Data/model attribution](THIRD_PARTY.md)

## Local checks without downloading models

Use Python 3.11 or 3.12 for the following CPU checks. No AWS account or API key is required.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -p 'test_data_pipeline.py' -v
.venv/bin/python -m unittest discover -s tests -p 'test_baseline.py' -v
.venv/bin/python -m analysis.cost_estimates
```

These tests use small fixtures; they do not train a language model. GPU training was performed with Python 3.12, PyTorch 2.6.0/CUDA 12.4, and an NVIDIA A10G. The router and GPU dependencies use separate environments because their pinned NumPy versions differ.

## Repository layout

```text
src/                     data preparation, classifiers, prompts, and LoRA training
experiments/             ICL, response generation, BERTScore, and routing diagnostics
configs/                 pinned data/model settings, fictional policy, and evidence schema
deployment/tfidf_router/  router packaging and inference
scripts/                 GPU setup and experiment launchers
tests/                   data, training, routing, scoring, and resume checks
analysis/                figures and explicit cost calculations
results/                 saved final predictions, scores, and training curves
reports/                 final manuscript, examples, and aggregate source tables
docs/                    reproduction instructions
```

The repository includes saved test replies and metrics, but excludes model weights, LoRA checkpoints, raw training data, Python environments, and temporary files. Recreating the training data downloads the pinned public dataset. Model training and new response generation require a suitable GPU. Historical run identifiers and checksums are retained to tie code and results to the report.
