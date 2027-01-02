#!/usr/bin/env bash
set -euo pipefail

export PYTHONUNBUFFERED=1
LOG_FILE="/tmp/step3_export_v2.log"
: > "$LOG_FILE"

upload_log() {
  python -c "
from pathlib import Path
from huggingface_hub import HfApi
p = Path('$LOG_FILE')
if p.exists():
    HfApi().upload_file(
        path_or_fileobj=str(p),
        path_in_repo='eval_quant_v2/kaggle_driver.log',
        repo_id='tahadhiab/ara-reason-grpo-checkpoints',
        repo_type='model',
    )
" || true
}
trap upload_log EXIT

echo "=== Installing dependencies ===" | tee -a "$LOG_FILE"
python -m pip install --no-cache-dir -q unsloth transformers peft bitsandbytes accelerate datasets huggingface_hub scipy pyyaml 2>&1 | tee -a "$LOG_FILE"
nvidia-smi 2>&1 | tee -a "$LOG_FILE"

mkdir -p outputs/e05_adapter outputs/eval_quant_v2 outputs/export_v2
echo "=== Verifying HF tag v1.1.0 and downloading E05 adapter ===" | tee -a "$LOG_FILE"
python -u -c "
from huggingface_hub import HfApi, snapshot_download
api = HfApi()
refs = api.list_repo_refs('tahadhiab/ara-reason-qwen3-1.7b-grpo', repo_type='model')
tags = [t.name for t in refs.tags]
print('Existing HF tags:', tags)
assert 'v1.1.0' in tags, 'Missing v1.1.0 protection tag!'
snapshot_download(
    'tahadhiab/ara-reason-grpo-checkpoints',
    allow_patterns='runs/dr_grpo_v2_e05_batch_2/latest_checkpoint/*',
    local_dir='outputs/e05_adapter',
)
" 2>&1 | tee -a "$LOG_FILE"

ADAPTER_DIR="outputs/e05_adapter/runs/dr_grpo_v2_e05_batch_2/latest_checkpoint"

echo "=== Merging E05 and exporting FP16 + Q4_K_M + Q8_0 GGUF ===" | tee -a "$LOG_FILE"
python -u -c "
import hashlib, json
from pathlib import Path
from unsloth import FastLanguageModel
from huggingface_hub import HfApi

max_seq_length = 1024
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name='unsloth/Qwen3-1.7B',
    max_seq_length=max_seq_length,
    load_in_4bit=False,
)
from peft import PeftModel
model = PeftModel.from_pretrained(model, '$ADAPTER_DIR')
model = model.merge_and_unload()

merged_dir = Path('outputs/export_v2/merged_fp16')
merged_dir.mkdir(parents=True, exist_ok=True)
model.save_pretrained(str(merged_dir), safe_serialization=True)
tokenizer.save_pretrained(str(merged_dir))

gguf_dir = Path('outputs/export_v2/gguf')
gguf_dir.mkdir(parents=True, exist_ok=True)
model.save_pretrained_gguf(str(gguf_dir / 'ara-reason-qwen3-1.7b-grpo'), tokenizer, quantization_method='q4_k_m')
model.save_pretrained_gguf(str(gguf_dir / 'ara-reason-qwen3-1.7b-grpo'), tokenizer, quantization_method='q8_0')

manifest = {}
for p in sorted(gguf_dir.rglob('*.gguf')):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    manifest[p.name] = {'bytes': p.stat().st_size, 'sha256': h.hexdigest()}
    print(p.name, manifest[p.name])

Path('outputs/eval_quant_v2/gguf_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')

api = HfApi()
api.upload_file(
    path_or_fileobj='outputs/eval_quant_v2/gguf_manifest.json',
    path_in_repo='eval_quant_v2/gguf_manifest.json',
    repo_id='tahadhiab/ara-reason-grpo-checkpoints',
    repo_type='model',
)
api.upload_folder(
    folder_path=str(merged_dir),
    repo_id='tahadhiab/ara-reason-qwen3-1.7b-grpo',
    repo_type='model',
    commit_message='release(v2.0.0): upload merged E05 Dr. GRPO weights',
)
for p in sorted(gguf_dir.rglob('*.gguf')):
    api.upload_file(
        path_or_fileobj=str(p),
        path_in_repo=p.name,
        repo_id='tahadhiab/ara-reason-qwen3-1.7b-grpo',
        repo_type='model',
        commit_message=f'release(v2.0.0): upload {p.name}',
    )
" 2>&1 | tee -a "$LOG_FILE"

echo "=== Step 3 Export Complete ===" | tee -a "$LOG_FILE"
