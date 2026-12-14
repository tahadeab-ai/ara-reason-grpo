#!/usr/bin/env bash
set -euo pipefail

echo "=== Installing Kaggle dependencies ==="
python -m pip install --no-cache-dir -r requirements-kaggle.txt
python -m pip install --no-cache-dir gguf protobuf sentencepiece
python -c "import torch, unsloth, trl, transformers, bitsandbytes, peft; print('OK:', torch.__version__, trl.__version__)"

echo "=== Phase 4: Export Merged + GGUF (Q4_K_M & Q8_0) and Publish to Public HF Repo ==="
CUDA_VISIBLE_DEVICES=0 python -m src.export_gguf \
  --checkpoint-repo tahadhiab/ara-reason-grpo-checkpoints \
  --public-repo tahadhiab/ara-reason-qwen3-1.7b-grpo \
  --quants q4_k_m q8_0 \
  --model-card-path docs/HF_MODEL_CARD.md \
  --eval-manifest-path docs/eval_manifest.json \
  --assets-dir docs/assets

echo "=== Phase 4 GGUF Export & HF Publishing Complete ==="
