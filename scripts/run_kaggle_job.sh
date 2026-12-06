#!/usr/bin/env bash
set -euo pipefail

echo "=== Installing Kaggle dependencies ==="
python -m pip install --no-cache-dir -r requirements-kaggle.txt
python -c "import torch, unsloth, trl, transformers, bitsandbytes; print('OK:', torch.__version__, trl.__version__)"

DATASET="IFM/Arabic-gsm8k_verified"
REVISION="7004c5c0783fb16da73e62f5a47cab1c0820fae2"
HF_REPO="tahadhiab/ara-reason-grpo-checkpoints"
MODEL="unsloth/Qwen3-1.7B"

echo "=== Step A: 5-step GRPO sanity verification (enable_thinking=True) ==="
CUDA_VISIBLE_DEVICES=0 python -m src.train_grpo \
  --config configs/grpo_t4_smoke.yaml \
  --run-id smoke_fix_verify \
  --max-steps 5

echo "=== Step B.1: Archive pinned dataset snapshot + eval_manifest.json ==="
python -m src.data_loader \
  --archive-snapshot \
  --dataset-name "$DATASET" \
  --revision "$REVISION" \
  --output-dir /kaggle/working/kaggle_backup/dataset_snapshot \
  --hf-repo "$HF_REPO"

echo "=== Step B.2: Run Phase 1 Baseline Evaluation across 2 parallel T4 shards ==="
CUDA_VISIBLE_DEVICES=0 python -m src.resumable_eval \
  --model-path "$MODEL" \
  --dataset-name "$DATASET" \
  --dataset-revision "$REVISION" \
  --output-jsonl outputs/eval_baseline_shard_0.jsonl \
  --hf-repo "$HF_REPO" \
  --hf-path eval_baseline/shard_0.jsonl \
  --run-id eval_baseline \
  --shard-id 0 \
  --num-shards 2 \
  --batch-size 8 \
  --max-new-tokens 512 \
  --sync-every 50 &

CUDA_VISIBLE_DEVICES=1 python -m src.resumable_eval \
  --model-path "$MODEL" \
  --dataset-name "$DATASET" \
  --dataset-revision "$REVISION" \
  --output-jsonl outputs/eval_baseline_shard_1.jsonl \
  --hf-repo "$HF_REPO" \
  --hf-path eval_baseline/shard_1.jsonl \
  --run-id eval_baseline \
  --shard-id 1 \
  --num-shards 2 \
  --batch-size 8 \
  --max-new-tokens 512 \
  --sync-every 50 &

wait

echo "=== Step B.3: Merge shards, summarize, upload to HF, and back up ==="
python -m src.resumable_eval \
  --merge-inputs outputs/eval_baseline_shard_0.jsonl outputs/eval_baseline_shard_1.jsonl \
  --merged-output outputs/eval_baseline_merged.jsonl \
  --summary-output outputs/eval_baseline_summary.json \
  --hf-repo "$HF_REPO" \
  --hf-path eval_baseline \
  --run-id eval_baseline

cp -f /kaggle/working/kaggle_backup/dataset_snapshot/eval_manifest.json /kaggle/working/kaggle_backup/eval_baseline/eval_manifest.json
echo "=== Step A + Phase 1 Baseline Evaluation Complete ==="
