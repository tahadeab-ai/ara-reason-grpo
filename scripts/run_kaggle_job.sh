#!/usr/bin/env bash
set -euo pipefail

LOG_FILE="/tmp/eval_grpo_v1_1.log"
upload_log() {
  python -c "
from pathlib import Path
from huggingface_hub import HfApi
p = Path('$LOG_FILE')
if p.exists():
    HfApi().upload_file(
        path_or_fileobj=str(p),
        path_in_repo='eval_grpo_v1_1/stdout_stderr.log',
        repo_id='tahadhiab/ara-reason-grpo-checkpoints',
        repo_type='model',
    )
" || true
}
trap upload_log EXIT

{
  echo "=== Installing Kaggle dependencies ==="
  python -m pip install --no-cache-dir -r requirements-kaggle.txt
  python -c "import torch, transformers, peft, datasets; print('OK:', torch.__version__)"

  echo "=== Downloading latest_checkpoint_v1_1 from HF ==="
  python -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='tahadhiab/ara-reason-grpo-checkpoints',
    repo_type='model',
    allow_patterns='latest_checkpoint_v1_1/*',
    local_dir='/kaggle/working/eval_ckpt',
)
"

  echo "=== Running 2-Shard Parallel Evaluation (v1.1.0) on T4x2 ==="
  CUDA_VISIBLE_DEVICES=0 python -m src.resumable_eval \
    --model-path /kaggle/working/eval_ckpt/latest_checkpoint_v1_1 \
    --dataset-name IFM/Arabic-gsm8k_verified \
    --dataset-revision 7004c5c0783fb16da73e62f5a47cab1c0820fae2 \
    --output-jsonl outputs/eval_grpo_v1_1/shard_0.jsonl \
    --hf-repo tahadhiab/ara-reason-grpo-checkpoints \
    --hf-path eval_grpo_v1_1/shard_0.jsonl \
    --shard-id 0 \
    --num-shards 2 \
    --batch-size 8 \
    --max-new-tokens 640 \
    --seed 42 &
  PID0=$!

  CUDA_VISIBLE_DEVICES=1 python -m src.resumable_eval \
    --model-path /kaggle/working/eval_ckpt/latest_checkpoint_v1_1 \
    --dataset-name IFM/Arabic-gsm8k_verified \
    --dataset-revision 7004c5c0783fb16da73e62f5a47cab1c0820fae2 \
    --output-jsonl outputs/eval_grpo_v1_1/shard_1.jsonl \
    --hf-repo tahadhiab/ara-reason-grpo-checkpoints \
    --hf-path eval_grpo_v1_1/shard_1.jsonl \
    --shard-id 1 \
    --num-shards 2 \
    --batch-size 8 \
    --max-new-tokens 640 \
    --seed 42 &
  PID1=$!

  wait "$PID0" "$PID1"

  echo "=== Merging Shards & Uploading eval_grpo_v1_1/merged.jsonl ==="
  python -m src.resumable_eval \
    --merge-inputs outputs/eval_grpo_v1_1/shard_0.jsonl outputs/eval_grpo_v1_1/shard_1.jsonl \
    --merged-output outputs/eval_grpo_v1_1/merged.jsonl \
    --summary-output outputs/eval_grpo_v1_1/summary.json \
    --run-id eval_grpo_v1_1 \
    --hf-repo tahadhiab/ara-reason-grpo-checkpoints \
    --hf-path eval_grpo_v1_1 \
    --seed 42

  echo "=== v1.1.0 Evaluation Complete ==="
} 2>&1 | tee "$LOG_FILE"
