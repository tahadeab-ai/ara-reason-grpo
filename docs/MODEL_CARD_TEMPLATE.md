---
base_model: unsloth/Qwen3-1.7B
datasets:
  - IFM/Arabic-gsm8k_verified
license: apache-2.0
language:
  - ar
tags:
  - grpo
  - reasoning
  - arabic
  - gguf
  - qwen3
library_name: peft
model-index:
  - name: ara-reason-qwen3-1.7b-grpo
    results:
      - task:
          type: text-generation
          name: Arabic Mathematical Reasoning
        dataset:
          type: IFM/Arabic-gsm8k_verified
          name: Arabic GSM8K Verified (main_test)
          split: test
        metrics:
          - type: accuracy
            value: {{GRPO_ACCURACY_PCT}}
            name: Accuracy (%)
---

# ara-reason-qwen3-1.7b-grpo

[![Hugging Face Space](https://img.shields.io/badge/🤗%20Hugging%20Face-Live%20Demo%20Space-blue)](https://huggingface.co/spaces/tahadhiab/ara-reason-qwen3-1.7b-demo)

Arabic mathematical reasoning model fine-tuned from `unsloth/Qwen3-1.7B` using **Group Relative Policy Optimization (GRPO)** on `IFM/Arabic-gsm8k_verified` (`7,473` train / `1,306` test, 0% train/test leakage verified via SHA-256).

## Evaluation Summary (`main_test`, N = {{TOTAL_TEST}})

{{ABLATION_3WAY_TABLE}}

### Paired Comparison (`Baseline v0.2.0` vs `SFT+Arabic-GRPO v1.1.0`)

| Metric | Baseline (`Qwen3-1.7B`) | `v1.1.0` (`SFT + Arabic-GRPO`) | Delta |
| --- | --- | --- | --- |
| **Accuracy (95% Bootstrap CI)** | {{BASE_ACC}} ({{BASE_CI}}) | {{GRPO_ACC}} ({{GRPO_CI}}) | {{DELTA_ACC}} |
| **Format Compliance (`<think>...</think><answer>...</answer>`)** | {{BASE_FMT}} | {{GRPO_FMT}} | {{DELTA_FMT}} |
| **Mean Arabic Consistency Score** | {{BASE_ARA}} | {{GRPO_ARA}} | {{DELTA_ARA}} |
| **English Leakage Rate (`<think>` only, `[A-Za-z]{3,}`)** | {{BASE_ENG}} | {{GRPO_ENG}} | {{DELTA_ENG}} |
| **CJK Leakage Rate (`<think>` only)** | {{BASE_CJK}} | {{GRPO_CJK}} | {{DELTA_CJK}} |
| **Mean `<think>` Length (chars)** | {{BASE_THINK}} | {{GRPO_THINK}} | {{DELTA_THINK}} |

## Training & Evaluation Charts

![v1.1.0 GRPO Training Reward Curves](https://huggingface.co/tahadhiab/ara-reason-qwen3-1.7b-grpo/resolve/main/docs/assets/reward_curves_v1_1.png)

![3-Way Ablation](https://huggingface.co/tahadhiab/ara-reason-qwen3-1.7b-grpo/resolve/main/docs/assets/ablation_3way.png)

## Available Artifacts

- **Live Interactive Showcase Space**: [tahadhiab/ara-reason-qwen3-1.7b-demo](https://huggingface.co/spaces/tahadhiab/ara-reason-qwen3-1.7b-demo)
- **LoRA Adapter & Merged Weights**: `tahadhiab/ara-reason-qwen3-1.7b-grpo`
- **GGUF Quantizations**:
  - `ara-reason-qwen3-1.7b-grpo-Q4_K_M.gguf` (recommended for CPU/edge/Android)
  - `ara-reason-qwen3-1.7b-grpo-Q8_0.gguf` (high-precision 8-bit quantization)
- **Ollama Modelfile**: `Modelfile`
- **Evaluation Provenance**: `eval_results/eval_baseline.jsonl`, `eval_results/eval_grpo_v1_0.jsonl`, `eval_results/eval_grpo_v1_1.jsonl`, `eval_results/eval_manifest.json`

## Why It Matters & When to Use Which Version

- **Offline Edge & Android Readiness**: `ara-reason-qwen3-1.7b-grpo-Q4_K_M.gguf` runs fully offline on consumer CPUs and Android devices in **~1.11 GB RAM**.
- **1.7B Language–Reasoning Trade-off**: Use **`v1.0.0`** for maximum answer accuracy (`53.06%`, long English `<think>`), or **`v1.1.0`** for pure Modern Standard Arabic `<think>` (`98.61%` Arabic purity, `98.85%` format compliance, `0.92%` English leakage).

## Quickstart (Ollama / llama.cpp / Local Gradio)

```bash
# 1. One-line Ollama setup (using included Modelfile + Q4_K_M GGUF)
ollama create ara-reason -f Modelfile && ollama run ara-reason "اشترى أحمد 3 دفاتر بسعر 4 ريالات للدفتر الواحد. كم دفع؟"

# 2. One-line llama.cpp (Desktop or Android Termux)
llama-cli -hf tahadhiab/ara-reason-qwen3-1.7b-grpo:Q4_K_M -p "<|im_start|>system\nأنت مساعد ذكي متخصص في حل المسائل الرياضية. فكّر خطوة بخطوة باللغة العربية الفصحى الواضحة داخل الوسمين <think>...</think>، ثم اكتب الإجابة الرقمية النهائية فقط داخل الوسمين <answer>...</answer> دون أي نص إضافي بعدهما.<|im_end|>\n<|im_start|>user\nاشترى أحمد 3 دفاتر بسعر 4 ريالات للدفتر الواحد. كم دفع؟<|im_end|>\n<|im_start|>assistant\n"

# 3. Local Gradio UI & Test Suite Reproduction
pip install -r space/requirements.txt && python space/app.py
pytest -v
```

### Native Android App Integration (`SilentExec`)

`ara-reason-qwen3-1.7b-grpo-Q4_K_M.gguf` (`1.11 GB`) integrates directly into **[SilentExec](https://github.com/tahadeab-ai/silent-exec)**'s on-device `llama.cpp` catalog with collapsible Arabic `<think>` cards via `ThinkStreamParser` for **100% offline Android inference**.

## Qualitative Examples (8 Improvements + 2 Failure Cases)

{{QUALITATIVE_EXAMPLES}}

## Training Configuration (`v1.1.0`)

- **Stage 1 (Arabic CoT SFT Cold-Start)**: 400 clean Arabic examples (`>= 60%` Arabic letters, strictly disjoint from `eval_manifest.json`), 2 epochs, `lora_rank=16`, `lr=2e-4`, `optim=paged_adamw_8bit`.
- **Stage 2 (Language-Gated GRPO)**: 800 steps, `arabic_gated_correctness=true` (`2.0` if Arabic ratio `>= 0.70`, else `0.8`), `arabic_consistency_reward` weight `1.0`, `num_generations=6`, `max_completion_length=640`, `lr=5e-6`, `max_grad_norm=0.5`.
- **Hardware**: Kaggle `NVIDIA Tesla T4` (16 GB VRAM), `fp16=true`, `bf16=false`, `use_vllm=false`.
- **License**: Apache License 2.0 (see `LICENSE` and `NOTICE`).
- **Repository**: [tahadeab-ai/ara-reason-grpo](https://github.com/tahadeab-ai/ara-reason-grpo)
