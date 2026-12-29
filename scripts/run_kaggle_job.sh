#!/usr/bin/env bash
set -euo pipefail

export PYTHONUNBUFFERED=1
LOG_FILE="/tmp/eval_v2_main_test.log"
: > "$LOG_FILE"

upload_all() {
  python -c "
from pathlib import Path
from huggingface_hub import HfApi
api = HfApi()
for p in Path('outputs/eval_v2_test').glob('*'):
    if p.is_file():
        api.upload_file(
            path_or_fileobj=str(p),
            path_in_repo=f'eval_v2_test/{p.name}',
            repo_id='tahadhiab/ara-reason-grpo-checkpoints',
            repo_type='model',
        )
log_p = Path('$LOG_FILE')
if log_p.exists():
    api.upload_file(
        path_or_fileobj=str(log_p),
        path_in_repo='eval_v2_test/kaggle_driver.log',
        repo_id='tahadhiab/ara-reason-grpo-checkpoints',
        repo_type='model',
    )
" || true
}
trap upload_all EXIT

echo "=== Installing dependencies ===" | tee -a "$LOG_FILE"
python -m pip install --no-cache-dir -q transformers peft bitsandbytes accelerate datasets huggingface_hub scipy pyyaml 2>&1 | tee -a "$LOG_FILE"
nvidia-smi 2>&1 | tee -a "$LOG_FILE"

mkdir -p outputs/eval_v2_test outputs/adapters
python -c "
from huggingface_hub import snapshot_download
repo = 'tahadhiab/ara-reason-grpo-checkpoints'
snapshot_download(repo, allow_patterns='runs/sft_v2_e03/adapter/*', local_dir='outputs/adapters')
snapshot_download(repo, allow_patterns='runs/dr_grpo_v2_e05_batch_2/latest_checkpoint/*', local_dir='outputs/adapters')
" 2>&1 | tee -a "$LOG_FILE"

E03_ADAPTER="outputs/adapters/runs/sft_v2_e03/adapter"
E05_ADAPTER="outputs/adapters/runs/dr_grpo_v2_e05_batch_2/latest_checkpoint"
NUM_GPUS=$(python -c "import torch; print(torch.cuda.device_count())")
echo "Detected GPUs: $NUM_GPUS" | tee -a "$LOG_FILE"

echo "=== Evaluating E03 on main_test (N=1,306) ===" | tee -a "$LOG_FILE"
if [ "$NUM_GPUS" -ge 2 ]; then
  CUDA_VISIBLE_DEVICES=0 python -u -m scripts.eval_v2_main_test --mode greedy --run-label sft_v2_e03 --adapter-path "$E03_ADAPTER" --shard-id 0 --num-shards 2 &
  P0=$!
  CUDA_VISIBLE_DEVICES=1 python -u -m scripts.eval_v2_main_test --mode greedy --run-label sft_v2_e03 --adapter-path "$E03_ADAPTER" --shard-id 1 --num-shards 2 &
  P1=$!
  wait "$P0" "$P1"
else
  python -u -m scripts.eval_v2_main_test --mode greedy --run-label sft_v2_e03 --adapter-path "$E03_ADAPTER" --shard-id 0 --num-shards 1
fi
python -u -m scripts.eval_v2_main_test --mode merge --run-label sft_v2_e03 2>&1 | tee -a "$LOG_FILE"
upload_all

echo "=== Evaluating E05 on main_test (N=1,306) ===" | tee -a "$LOG_FILE"
if [ "$NUM_GPUS" -ge 2 ]; then
  CUDA_VISIBLE_DEVICES=0 python -u -m scripts.eval_v2_main_test --mode greedy --run-label dr_grpo_v2_e05 --adapter-path "$E05_ADAPTER" --shard-id 0 --num-shards 2 &
  Q0=$!
  CUDA_VISIBLE_DEVICES=1 python -u -m scripts.eval_v2_main_test --mode greedy --run-label dr_grpo_v2_e05 --adapter-path "$E05_ADAPTER" --shard-id 1 --num-shards 2 &
  Q1=$!
  wait "$Q0" "$Q1"
else
  python -u -m scripts.eval_v2_main_test --mode greedy --run-label dr_grpo_v2_e05 --adapter-path "$E05_ADAPTER" --shard-id 0 --num-shards 1
fi
python -u -m scripts.eval_v2_main_test --mode merge --run-label dr_grpo_v2_e05 2>&1 | tee -a "$LOG_FILE"
upload_all

echo "=== Running E05 Maj@8 (N=200 stratified main_test, k=8) ===" | tee -a "$LOG_FILE"
python -u -m scripts.eval_v2_main_test --mode maj8 --run-label e05_maj8 --adapter-path "$E05_ADAPTER" --maj8-n 200 --maj8-k 8 2>&1 | tee -a "$LOG_FILE"
upload_all

echo "=== Step 2 Complete ===" | tee -a "$LOG_FILE"
