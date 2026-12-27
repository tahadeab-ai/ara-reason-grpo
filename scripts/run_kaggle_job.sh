#!/usr/bin/env bash
set -euo pipefail

export PYTHONUNBUFFERED=1
LOG_FILE="/tmp/m2_m3_v2.log"
: > "$LOG_FILE"

upload_log() {
  for shard_log in outputs/m2_shard0.log outputs/m2_shard1.log; do
    if [ -f "$shard_log" ]; then
      echo "=== $shard_log ===" >> "$LOG_FILE"
      cat "$shard_log" >> "$LOG_FILE"
    fi
  done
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

echo "=== Installing Kaggle dependencies ===" | tee -a "$LOG_FILE"
python -m pip install --no-cache-dir -q transformers peft bitsandbytes accelerate datasets huggingface_hub scipy pyyaml 2>&1 | tee -a "$LOG_FILE"
nvidia-smi 2>&1 | tee -a "$LOG_FILE"

NUM_GPUS=$(python -c "import torch; print(torch.cuda.device_count())")
echo "Detected GPUs: $NUM_GPUS" | tee -a "$LOG_FILE"

echo "=== Phase M2: Build Verified Mixed/Long-CoT Arabic Dataset v2 ===" | tee -a "$LOG_FILE"
mkdir -p outputs/dataset_v2 outputs/eval_dev
upload_log
if [ "$NUM_GPUS" -ge 2 ]; then
  CUDA_VISIBLE_DEVICES=0 python -u -m src.data.build_dataset_v2 --shard-id 0 --num-shards 2 --batch-size 16 --output-dir outputs/dataset_v2 > outputs/m2_shard0.log 2>&1 &
  PID0=$!
  CUDA_VISIBLE_DEVICES=1 python -u -m src.data.build_dataset_v2 --shard-id 1 --num-shards 2 --batch-size 16 --output-dir outputs/dataset_v2 > outputs/m2_shard1.log 2>&1 &
  PID1=$!
  wait "$PID0" "$PID1"
  cat outputs/m2_shard0.log outputs/m2_shard1.log >> "$LOG_FILE"
else
  python -u -m src.data.build_dataset_v2 --shard-id 0 --num-shards 1 --batch-size 16 --output-dir outputs/dataset_v2 2>&1 | tee -a "$LOG_FILE"
fi
python -u -m src.data.build_dataset_v2 --merge-only --output-dir outputs/dataset_v2 2>&1 | tee -a "$LOG_FILE"
upload_log

echo "=== Phase M3: SFT v2 (E03) ===" | tee -a "$LOG_FILE"
python -u -m src.training.sft_v2 --config configs/sft/sft_v2_t4.yaml --dataset-parquet outputs/dataset_v2/arabic_math_cot_v2.parquet 2>&1 | tee -a "$LOG_FILE"
upload_log

echo "=== Phase M3: Dev Set Eval (Baseline + E03, N=300, max_new_tokens=768) ===" | tee -a "$LOG_FILE"
if [ "$NUM_GPUS" -ge 2 ]; then
  CUDA_VISIBLE_DEVICES=0 python -u -m scripts.eval_dev_set --run-label baseline_dev --shard-id 0 --num-shards 2 --output-dir outputs/eval_dev &
  B0=$!
  CUDA_VISIBLE_DEVICES=1 python -u -m scripts.eval_dev_set --run-label baseline_dev --shard-id 1 --num-shards 2 --output-dir outputs/eval_dev &
  B1=$!
  wait "$B0" "$B1"
else
  python -u -m scripts.eval_dev_set --run-label baseline_dev --shard-id 0 --num-shards 1 --output-dir outputs/eval_dev
fi
python -u -m scripts.eval_dev_set --run-label baseline_dev --merge-only --output-dir outputs/eval_dev 2>&1 | tee -a "$LOG_FILE"

if [ "$NUM_GPUS" -ge 2 ]; then
  CUDA_VISIBLE_DEVICES=0 python -u -m scripts.eval_dev_set --run-label sft_v2_e03 --adapter-path outputs/sft_v2_e03/adapter --shard-id 0 --num-shards 2 --output-dir outputs/eval_dev &
  E0=$!
  CUDA_VISIBLE_DEVICES=1 python -u -m scripts.eval_dev_set --run-label sft_v2_e03 --adapter-path outputs/sft_v2_e03/adapter --shard-id 1 --num-shards 2 --output-dir outputs/eval_dev &
  E1=$!
  wait "$E0" "$E1"
else
  python -u -m scripts.eval_dev_set --run-label sft_v2_e03 --adapter-path outputs/sft_v2_e03/adapter --shard-id 0 --num-shards 1 --output-dir outputs/eval_dev
fi
python -u -m scripts.eval_dev_set --run-label sft_v2_e03 --merge-only --output-dir outputs/eval_dev --compare-jsonl outputs/eval_dev/baseline_dev.jsonl 2>&1 | tee -a "$LOG_FILE"

echo "=== Phase M2 + M3 Complete ===" | tee -a "$LOG_FILE"
