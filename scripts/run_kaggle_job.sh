#!/usr/bin/env bash
set -euo pipefail

LOG_FILE="/tmp/m2_m3_v2.log"
upload_log() {
  python -c "
from pathlib import Path
from huggingface_hub import HfApi
p = Path('$LOG_FILE')
if p.exists():
    HfApi().upload_file(
        path_or_fileobj=str(p),
        path_in_repo='runs/sft_v2_e03/stdout_stderr.log',
        repo_id='tahadhiab/ara-reason-grpo-checkpoints',
        repo_type='model',
    )
" || true
}
trap upload_log EXIT

{
  echo "=== Installing Kaggle dependencies ==="
  python -m pip install --no-cache-dir -q transformers peft bitsandbytes accelerate datasets huggingface_hub scipy pyyaml
  nvidia-smi

  NUM_GPUS=$(python -c "import torch; print(torch.cuda.device_count())")
  echo "Detected GPUs: $NUM_GPUS"

  echo "=== Phase M2: Build Verified Mixed/Long-CoT Arabic Dataset v2 ==="
  if [ "$NUM_GPUS" -ge 2 ]; then
    CUDA_VISIBLE_DEVICES=0 python -m src.data.build_dataset_v2 --shard-id 0 --num-shards 2 --output-dir outputs/dataset_v2 &
    PID0=$!
    CUDA_VISIBLE_DEVICES=1 python -m src.data.build_dataset_v2 --shard-id 1 --num-shards 2 --output-dir outputs/dataset_v2 &
    PID1=$!
    wait "$PID0" "$PID1"
  else
    python -m src.data.build_dataset_v2 --shard-id 0 --num-shards 1 --output-dir outputs/dataset_v2
  fi
  python -m src.data.build_dataset_v2 --merge-only --output-dir outputs/dataset_v2

  echo "=== Phase M3: SFT v2 (E03) ==="
  python -m src.training.sft_v2 --config configs/sft/sft_v2_t4.yaml --dataset-parquet outputs/dataset_v2/arabic_math_cot_v2.parquet

  echo "=== Phase M3: Dev Set Eval (Baseline + E03, N=300, max_new_tokens=768) ==="
  if [ "$NUM_GPUS" -ge 2 ]; then
    CUDA_VISIBLE_DEVICES=0 python -m scripts.eval_dev_set --run-label baseline_dev --shard-id 0 --num-shards 2 --output-dir outputs/eval_dev &
    B0=$!
    CUDA_VISIBLE_DEVICES=1 python -m scripts.eval_dev_set --run-label baseline_dev --shard-id 1 --num-shards 2 --output-dir outputs/eval_dev &
    B1=$!
    wait "$B0" "$B1"
  else
    python -m scripts.eval_dev_set --run-label baseline_dev --shard-id 0 --num-shards 1 --output-dir outputs/eval_dev
  fi
  python -m scripts.eval_dev_set --run-label baseline_dev --merge-only --output-dir outputs/eval_dev

  if [ "$NUM_GPUS" -ge 2 ]; then
    CUDA_VISIBLE_DEVICES=0 python -m scripts.eval_dev_set --run-label sft_v2_e03 --adapter-path outputs/sft_v2_e03/adapter --shard-id 0 --num-shards 2 --output-dir outputs/eval_dev &
    E0=$!
    CUDA_VISIBLE_DEVICES=1 python -m scripts.eval_dev_set --run-label sft_v2_e03 --adapter-path outputs/sft_v2_e03/adapter --shard-id 1 --num-shards 2 --output-dir outputs/eval_dev &
    E1=$!
    wait "$E0" "$E1"
  else
    python -m scripts.eval_dev_set --run-label sft_v2_e03 --adapter-path outputs/sft_v2_e03/adapter --shard-id 0 --num-shards 1 --output-dir outputs/eval_dev
  fi
  python -m scripts.eval_dev_set --run-label sft_v2_e03 --merge-only --output-dir outputs/eval_dev --compare-jsonl outputs/eval_dev/baseline_dev.jsonl

  echo "=== Phase M2 + M3 Complete ==="
} 2>&1 | tee "$LOG_FILE"
