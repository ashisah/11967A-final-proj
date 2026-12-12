# Methods and reproduction

## Data and split

The pinned Bitext source contains 26,872 messages across 27 intents. Twelve selected intents yield 8,169 training, 1,019 validation, and 1,020 test messages after quarantine and deduplication. Similar-message groups remain in one split. The saved IDs and manifests are in `data/splits/`; data files themselves are regenerated:

```sh
.venv/bin/python -m src.download_data
.venv/bin/python -m src.inspect_data
.venv/bin/python -m src.preprocess
.venv/bin/python -m src.split_data
.venv/bin/python -m src.verify_data
.venv/bin/python -m src.responses.prepare
```

These commands require internet for the dataset download. Preparation uses the same fixed policy, context generator, and reference-writing rules as the completed experiment. The generated references are templates, not independent human ratings. Do not change frozen split files to make a new experiment fit an old manifest.

## Router

```sh
.venv/bin/python -m src.baseline
.venv/bin/python deployment/tfidf_router/package.py
bash scripts/setup_validation_router.sh
```

The classifier uses TF-IDF word unigrams/bigrams and logistic regression. Its input is the original customer message only. It predicts one of twelve intents and maps that prediction to orders, delivery, refunds, or escalation/human help. The packaging command requires the fitted router's saved validation artifacts and prepared response data. The setup script extracts the package to `$HOME/harborlight-tfidf-router` and creates its own CPU environment.

## Training on a CUDA GPU

Use Python 3.10–3.12 for the pinned GPU stack. Prepare data first, then:

```sh
python3 -m venv .venv-responses
.venv-responses/bin/python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
.venv-responses/bin/python -m pip install -r requirements-responses.txt
.venv-responses/bin/python -m src.responses.tokenizer
bash scripts/setup_response_gpu.sh
bash scripts/run_generalist.sh pilot
bash scripts/run_generalist.sh train
bash scripts/run_specialists_sequential.sh --audit-only --batch-dir results/responses/specialists/reproduction-v1
bash scripts/run_specialists_sequential.sh --batch-dir results/responses/specialists/reproduction-v1
```

The setup script recreates/checks the GPU environment, runs a tokenizer/data audit, and runs response tests. Model assets are downloaded at pinned Hugging Face revisions. All five runs begin with the original Qwen backbone and a fresh adapter. The specialists run sequentially. The shared setup uses LoRA rank 16, alpha 32, dropout 0.05, three epochs, AdamW with peak learning rate 0.0002, bf16, batch size one, and accumulation over up to sixteen examples. Best adapters are selected by validation reply loss. No learning-rate/rank/seed sweep was performed.

The included training logs are evidence from the completed runs, not resumable checkpoints. `best_adapter/`, `final_adapter/`, model weights, and optimizer states must be regenerated or supplied separately. Do not try to resume a log-only directory. For new specialist training, select a fresh directory with `--batch-dir results/responses/specialists/new-run`; a new generalist can use `--run-dir` through the launcher.

## Response generation and scoring

Entry points retained from the completed pipeline:

```sh
bash scripts/run_response_icl.sh --audit-only
bash scripts/run_response_icl_full.sh --audit-only
bash scripts/run_response_validation.sh --audit-only
bash scripts/run_final_test.sh --audit-only
```

For a newly trained specialist batch, pass `--specialist-batch results/responses/specialists/reproduction-v1` to the ICL launchers. The validation runner instead expects the adapter locations described below.

These are dependency/asset audits, not standalone demonstrations: generation requires prepared data, tokenizer/model files, selected adapters, and the packaged router. The full-validation ICL runner uses a completed ICL screen, while validation and final-test runners identify the selected adapter directories. Each command can be run without `--audit-only` once its required assets are present. Do not overwrite the included completed test results.

The final test lock, `experiments/final_test/lock.v1.json`, records the exact source, model, adapter, and data hashes for the archived experiment. It is not a promise that newly trained adapters will have the same hashes. A genuinely new reproduction needs a separate working copy, new run directories and its own lock/package from `experiments.final_test.package`; prerequisite selected training/ICL/router artifacts must exist. Historical run paths inside the packaging code must point to those reproduced runs. The exact archived checkpoint weights are not included, so fresh training is a reproduction, not a byte-for-byte continuation of the old run.

BERTScore uses the pinned RoBERTa-large configuration. Final-test replies and per-example scores are included so results can be inspected without training. Comparison tables are in `results/responses/test_gpu/v1/metrics/bertscore-v1/`. The paired 95% intervals use 2,000 resamples of original duplicate groups. The routing diagnostic reruns only the three messages sent to the wrong specialist group; it does not replace the primary test result.

## Regenerate figures, costs, and report

Python 3.13 was used for the plotting requirements; it can be separate from the GPU environment.

```sh
python3 -m venv .venv-plots
.venv-plots/bin/python -m pip install -r requirements.txt -r requirements-plots.txt
.venv-plots/bin/python -m analysis.plot_final_responses
.venv/bin/python -m analysis.cost_estimates
pdflatex -interaction=nonstopmode -halt-on-error reports/11967-HW12-Ashley-Sah-Final-Report.tex
pdflatex -interaction=nonstopmode -halt-on-error reports/11967-HW12-Ashley-Sah-Final-Report.tex
```

Figures use saved predictions, scores, and training logs; no generation is needed. The PDF is already included. LaTeX requires the figure files in `results/figures/final_response/` and standard packages named in the manuscript. The dollar figures use a documented USD 1.212/hour scenario and are not an AWS bill. No production serving benchmark or systematic human factuality study was performed. The small ICL-screen, full-validation, and corrected-routing score tables in `reports/examples/` are retained aggregate summaries; the primary final-test per-example scores are included in full.
