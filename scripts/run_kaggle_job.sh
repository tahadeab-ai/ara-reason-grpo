#!/usr/bin/env bash
set -euo pipefail

export PYTHONUNBUFFERED=1
export CUDA_LAUNCH_BLOCKING=1
RUN_ID="dr_grpo_v2_e05_batch_2"
LOG_FILE="/tmp/${RUN_ID}.log"
: > "$LOG_FILE"

upload_log() {
  python -c "
from pathlib import Path
from huggingface_hub import HfApi
p = Path('$LOG_FILE')
if p.exists():
    HfApi().upload_file(
        path_or_fileobj=str(p),
        path_in_repo='runs/${RUN_ID}/kaggle_driver.log',
        repo_id='tahadhiab/ara-reason-grpo-checkpoints',
        repo_type='model',
    )
" || true
}
trap upload_log EXIT

echo "=== Installing Kaggle dependencies ===" | tee -a "$LOG_FILE"
python -m pip install --no-cache-dir -q unsloth trl==1.15.0 peft bitsandbytes accelerate datasets huggingface_hub scipy pyyaml 2>&1 | tee -a "$LOG_FILE"
nvidia-smi 2>&1 | tee -a "$LOG_FILE"

NUM_GPUS=$(python -c "import torch; print(torch.cuda.device_count())")
echo "Detected GPUs: $NUM_GPUS" | tee -a "$LOG_FILE"

echo "=== Phase M6: Dr. GRPO v2 (E05) — Resuming from latest_checkpoint_v2_e05 ===" | tee -a "$LOG_FILE"
mkdir -p outputs/eval_dev /kaggle/working/kaggle_backup/eval_dev
python -u -m src.train_grpo --config configs/dr_grpo/dr_grpo_v2_e05.yaml --run-id "$RUN_ID" --resume 2>&1 | tee -a "$LOG_FILE"
upload_log

ADAPTER_DIR=$(find "outputs/${RUN_ID}/checkpoints" -maxdepth 2 -type d -name "checkpoint-*" | sort -V | tail -n 1 || true)
if [ -z "$ADAPTER_DIR" ]; then
  ADAPTER_DIR="/kaggle/working/kaggle_backup/${RUN_ID}/latest_checkpoint"
fi
echo "Evaluating E05 adapter at: $ADAPTER_DIR" | tee -a "$LOG_FILE"

echo "=== Phase M6: Dev Set Eval (E05, N=300, max_new_tokens=768) ===" | tee -a "$LOG_FILE"
if [ "$NUM_GPUS" -ge 2 ]; then
  CUDA_VISIBLE_DEVICES=0 python -u -m scripts.eval_dev_set --run-label dr_grpo_v2_e05 --adapter-path "$ADAPTER_DIR" --shard-id 0 --num-shards 2 --output-dir outputs/eval_dev &
  E0=$!
  CUDA_VISIBLE_DEVICES=1 python -u -m scripts.eval_dev_set --run-label dr_grpo_v2_e05 --adapter-path "$ADAPTER_DIR" --shard-id 1 --num-shards 2 --output-dir outputs/eval_dev &
  E1=$!
  wait "$E0" "$E1"
else
  python -u -m scripts.eval_dev_set --run-label dr_grpo_v2_e05 --adapter-path "$ADAPTER_DIR" --shard-id 0 --num-shards 1 --output-dir outputs/eval_dev
fi
python -u -m scripts.eval_dev_set --run-label dr_grpo_v2_e05 --merge-only --output-dir outputs/eval_dev 2>&1 | tee -a "$LOG_FILE"

cp -f outputs/eval_dev/dr_grpo_v2_e05.jsonl /kaggle/working/kaggle_backup/eval_dev/dr_grpo_v2_e05.jsonl || true
python -c "
from pathlib import Path
from huggingface_hub import HfApi
p = Path('outputs/eval_dev/dr_grpo_v2_e05.jsonl')
if p.exists():
    HfApi().upload_file(
        path_or_fileobj=str(p),
        path_in_repo='eval_dev/dr_grpo_v2_e05.jsonl',
        repo_id='tahadhiab/ara-reason-grpo-checkpoints',
        repo_type='model',
    )
" || true

echo "=== Phase M6 Complete ===" | tee -a "$LOG_FILE"
