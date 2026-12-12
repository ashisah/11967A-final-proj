# Data, models, and third-party components

## Bitext data

Credit: Bitext Innovations, 2024. Source: https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset

Dataset revision: `430d1a89bd93bd1fa23c16f29dd53e73f0087443`. The upstream dataset card is retained in `BITEXT_DATASET_CARD.md`.

The upstream license is **Community Data License Agreement – Sharing, Version 1.0 (CDLA-Sharing-1.0)**. Its unmodified terms are available at https://cdla.dev/sharing-1-0/ . Included dataset-derived messages, examples, and records are provided under that agreement, with Bitext attribution preserved.

Changes from the source: twelve intents were selected; conflicting groups and duplicates were removed; messages were split by duplicate group; fictional Harborlight policy/order evidence and new template-based reference replies were added. Original Bitext answers are not the fine-tuning targets. The saved test files combine Bitext messages with this added context, reference replies, model outputs, and evaluation metadata. Those additions are part of the project; they are not original Bitext order data.

## Models and scoring

- Qwen2.5-1.5B-Instruct: https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct
- Auxiliary ICL model, Qwen2.5-0.5B-Instruct: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct
- BERTScore: https://github.com/Tiiiger/bert_score ; Zhang et al., ICLR 2020.
- RoBERTa-large scorer: https://huggingface.co/FacebookAI/roberta-large

Model checkpoints and external library source code are not distributed here. Downloaded models and dependencies retain their respective upstream terms. See the pinned requirements and model revisions in `configs/` and `experiments/bertscore/config.v1.json`.

No additional open-source license is assigned to the project's code by this packaging step.
