#!/usr/bin/env bash
set -euo pipefail

echo "=== Installing Kaggle dependencies ==="
python -m pip install --no-cache-dir -r requirements-kaggle.txt
python -c "import torch, unsloth, trl, transformers, bitsandbytes; print('OK:', torch.__version__, trl.__version__)"

echo "=== Phase 2: Full GRPO Training (grpo_full_batch_1) ==="
CUDA_VISIBLE_DEVICES=0 python -m src.train_grpo \
  --config configs/grpo_t4_full.yaml \
  --run-id grpo_full_batch_1

echo "=== Phase 2 Batch 1 Complete ==="
