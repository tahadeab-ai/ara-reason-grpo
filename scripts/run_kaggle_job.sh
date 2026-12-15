#!/usr/bin/env bash
set -euo pipefail

LOG_FILE="/tmp/grpo_v1_1.log"
upload_log() {
  python -c "
from pathlib import Path
from huggingface_hub import HfApi
p = Path('$LOG_FILE')
if p.exists():
    HfApi().upload_file(
        path_or_fileobj=str(p),
        path_in_repo='runs/grpo_v1_1_batch_1/launcher_stdout_stderr.log',
        repo_id='tahadhiab/ara-reason-grpo-checkpoints',
        repo_type='model',
    )
" || true
}
trap upload_log EXIT

{
  echo "=== Installing Kaggle dependencies ==="
  python -m pip install --no-cache-dir -r requirements-kaggle.txt
  python -c "import torch, unsloth, trl, transformers, bitsandbytes, peft; print('OK:', torch.__version__, trl.__version__)"

  echo "=== Step 3A: Arabic CoT SFT Cold-Start (400 examples, 2 epochs) ==="
  CUDA_VISIBLE_DEVICES=0 python -m src.sft_coldstart \
    --model-name unsloth/Qwen3-1.7B \
    --dataset-name IFM/Arabic-gsm8k_verified \
    --dataset-revision 7004c5c0783fb16da73e62f5a47cab1c0820fae2 \
    --eval-manifest-path docs/eval_manifest.json \
    --hf-checkpoint-repo tahadhiab/ara-reason-grpo-checkpoints \
    --hf-run-prefix runs/sft_coldstart_v1_1 \
    --num-examples 400 \
    --min-arabic-ratio 0.60 \
    --num-epochs 2 \
    --learning-rate 2e-4 \
    --seed 42

  echo "=== Step 3B: Language-Gated GRPO v1.1.0 (800 steps) ==="
  CUDA_VISIBLE_DEVICES=0 python -m src.train_grpo \
    --config configs/grpo_t4_v1_1.yaml \
    --run-id grpo_v1_1_batch_1

  echo "=== SFT Cold-Start + GRPO v1.1.0 Complete ==="
} 2>&1 | tee "$LOG_FILE"
