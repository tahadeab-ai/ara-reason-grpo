#!/usr/bin/env bash
set -euo pipefail

echo "=== Installing Kaggle dependencies ==="
python -m pip install --no-cache-dir -r requirements-kaggle.txt
python -c "import torch, unsloth, trl, transformers, bitsandbytes, peft; print('OK:', torch.__version__, trl.__version__)"

DATASET="IFM/Arabic-gsm8k_verified"
REVISION="7004c5c0783fb16da73e62f5a47cab1c0820fae2"
HF_REPO="tahadhiab/ara-reason-grpo-checkpoints"

echo "=== Step 1: Download step-1000 latest_checkpoint from HF ==="
python -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='$HF_REPO',
    repo_type='model',
    local_dir='outputs/hf_ckpt',
    allow_patterns=['latest_checkpoint/*'],
)
"
ls -la outputs/hf_ckpt/latest_checkpoint

echo "=== Step 2: Run Phase 3 GRPO Evaluation across 2 parallel T4 shards ==="
CUDA_VISIBLE_DEVICES=0 python -m src.resumable_eval \
  --model-path outputs/hf_ckpt/latest_checkpoint \
  --dataset-name "$DATASET" \
  --dataset-revision "$REVISION" \
  --output-jsonl outputs/eval_grpo_shard_0.jsonl \
  --hf-repo "$HF_REPO" \
  --hf-path eval_grpo/shard_0.jsonl \
  --run-id eval_grpo \
  --shard-id 0 \
  --num-shards 2 \
  --batch-size 8 \
  --max-new-tokens 512 \
  --sync-every 50 &

CUDA_VISIBLE_DEVICES=1 python -m src.resumable_eval \
  --model-path outputs/hf_ckpt/latest_checkpoint \
  --dataset-name "$DATASET" \
  --dataset-revision "$REVISION" \
  --output-jsonl outputs/eval_grpo_shard_1.jsonl \
  --hf-repo "$HF_REPO" \
  --hf-path eval_grpo/shard_1.jsonl \
  --run-id eval_grpo \
  --shard-id 1 \
  --num-shards 2 \
  --batch-size 8 \
  --max-new-tokens 512 \
  --sync-every 50 &

wait

echo "=== Step 3: Merge shards, summarize, upload to HF, and back up ==="
python -m src.resumable_eval \
  --merge-inputs outputs/eval_grpo_shard_0.jsonl outputs/eval_grpo_shard_1.jsonl \
  --merged-output outputs/eval_grpo_merged.jsonl \
  --summary-output outputs/eval_grpo_summary.json \
  --hf-repo "$HF_REPO" \
  --hf-path eval_grpo \
  --run-id eval_grpo

mkdir -p /kaggle/working/kaggle_backup/eval_grpo
cp -f docs/eval_manifest.json /kaggle/working/kaggle_backup/eval_grpo/eval_manifest.json
echo "=== Phase 3 GRPO Evaluation Complete ==="
