# English–Vietnamese Neural Machine Translation (En–Vi NMT)

A modular, config-driven English–Vietnamese Neural Machine Translation system supporting dataset engineering, model-agnostic Seq2Seq fine-tuning (Full & LoRA), reproducible evaluation with statistical significance testing, checkpoint/experiment tracking, and a decoupled FastAPI + Streamlit + CLI translation application.

## Architecture Overview

See [docs/architecture.md](docs/architecture.md) for the full layered design, pipeline diagrams, and directory specifications, and [docs/experiment_protocol.md](docs/experiment_protocol.md) for reproducible benchmarking guidelines.

## Quickstart

### 1. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Prepare Dataset

```bash
python3 scripts/prepare_data.py --data-config configs/data/iwslt15_envi.yaml
```

### 3. Evaluate Pretrained Baseline

```bash
python3 scripts/evaluate.py \
  --data-config configs/data/iwslt15_envi.yaml \
  --model-config configs/models/envit5_base.yaml \
  --eval-config configs/evaluation/standard_eval.yaml \
  --tag baseline
```

### 4. Fine-Tune (Full or LoRA)

```bash
# Full fine-tuning (e.g., EnViT5 or MarianMT)
python3 scripts/train.py \
  --data-config configs/data/iwslt15_envi.yaml \
  --model-config configs/models/envit5_base.yaml \
  --train-config configs/training/full_finetune.yaml \
  --tag envit5_iwslt15

# Parameter-efficient LoRA fine-tuning (e.g., NLLB-200-600M)
python3 scripts/train.py \
  --data-config configs/data/iwslt15_envi.yaml \
  --model-config configs/models/nllb_200_distilled_600m.yaml \
  --train-config configs/training/lora_finetune.yaml \
  --tag nllb_lora
```

### 5. Evaluate Fine-Tuned Run & Compare

```bash
python3 scripts/evaluate.py \
  --run-id <RUN_ID> \
  --data-config configs/data/iwslt15_envi.yaml \
  --eval-config configs/evaluation/standard_eval.yaml

python3 scripts/compare_runs.py --all-evaluated
```

### 6. Promote Best Checkpoint & Launch Translation App

```bash
python3 scripts/promote_model.py --run-id <RUN_ID>
python3 scripts/run_app.py --mode both --app-config configs/app/serving.yaml
```

### 7. Terminal CLI Translation

```bash
nmt translate "Artificial intelligence is transforming modern software engineering."
```

### 8. Run Automated Tests

```bash
pytest
```
