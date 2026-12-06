#!/usr/bin/env bash
set -euo pipefail

echo "=== Installing Kaggle dependencies ==="
python -m pip install --no-cache-dir -r requirements-kaggle.txt
python -c "import torch, unsloth, trl, transformers, bitsandbytes; print('OK:', torch.__version__, trl.__version__)"

echo "=== GATE 1: 20 steps, 32 samples, use_vllm=false ==="
CUDA_VISIBLE_DEVICES=0 python -m src.train_grpo \
  --config configs/grpo_t4_smoke.yaml \
  --run-id smoke_gate_1

echo "=== GATE 2: 5 steps, use_vllm=true (benchmark/gate) ==="
CUDA_VISIBLE_DEVICES=0 python -m src.train_grpo \
  --config configs/grpo_t4_smoke.yaml \
  --run-id smoke_gate_2_vllm \
  --use-vllm true \
  --max-steps 5 || true

echo "=== GATE 3: resume from step-20 checkpoint for 5 more steps ==="
CUDA_VISIBLE_DEVICES=0 python -m src.train_grpo \
  --config configs/grpo_t4_smoke.yaml \
  --run-id smoke_gate_3_resume \
  --resume \
  --max-steps 25

echo "=== GATE 4: simulated crash at step 2 (verify finally log upload) ==="
CUDA_VISIBLE_DEVICES=0 python -m src.train_grpo \
  --config configs/grpo_t4_smoke.yaml \
  --run-id smoke_gate_4_crash \
  --simulate-failure-at-step 2 || true

echo "=== All 4 Kaggle smoke gates finished ==="
