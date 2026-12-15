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

Arabic mathematical reasoning model fine-tuned from `unsloth/Qwen3-1.7B` using **Group Relative Policy Optimization (GRPO)** on `IFM/Arabic-gsm8k_verified` (`7,473` train / `1,306` test, 0% train/test leakage verified via SHA-256).

## Evaluation Summary (`main_test`, N = {{TOTAL_TEST}})

| Metric | Baseline (`Qwen3-1.7B`) | GRPO (`step 1000`) | Delta |
| --- | --- | --- | --- |
| **Accuracy (95% Bootstrap CI)** | {{BASE_ACC}} ({{BASE_CI}}) | {{GRPO_ACC}} ({{GRPO_CI}}) | {{DELTA_ACC}} |
| **Format Compliance (`<think>...</think><answer>...</answer>`)** | {{BASE_FMT}} | {{GRPO_FMT}} | {{DELTA_FMT}} |
| **Mean Arabic Consistency Score** | {{BASE_ARA}} | {{GRPO_ARA}} | {{DELTA_ARA}} |
| **English Leakage Rate (`[A-Za-z]{3,}`)** | {{BASE_ENG}} | {{GRPO_ENG}} | {{DELTA_ENG}} |
| **CJK Leakage Rate** | {{BASE_CJK}} | {{GRPO_CJK}} | {{DELTA_CJK}} |
| **Mean `<think>` Length (chars)** | {{BASE_THINK}} | {{GRPO_THINK}} | {{DELTA_THINK}} |

## Training & Evaluation Charts

![GRPO Training Reward Curves](docs/assets/reward_curves.png)

![Baseline vs GRPO Evaluation](docs/assets/baseline_vs_grpo.png)

## Available Artifacts

- **LoRA Adapter & Merged Weights**: `tahadhiab/ara-reason-qwen3-1.7b-grpo`
- **GGUF Quantizations**:
  - `ara-reason-qwen3-1.7b-grpo-Q4_K_M.gguf` (~1.0 GB, recommended for CPU/edge)
  - `ara-reason-qwen3-1.7b-grpo-Q8_0.gguf` (high-precision 8-bit quantization)
- **Evaluation Provenance**: `eval_results/eval_baseline.jsonl`, `eval_results/eval_grpo.jsonl`, `docs/eval_manifest.json`

## Quickstart (llama.cpp / Ollama / Transformers)

```bash
# Run with llama.cpp
llama-cli -hf tahadhiab/ara-reason-qwen3-1.7b-grpo:Q4_K_M \
  -p "<|im_start|>system\nأنت مساعد ذكي متخصص في حل المسائل الرياضية. فكّر خطوة بخطوة باللغة العربية الفصحى الواضحة داخل الوسمين <think>...</think>، ثم اكتب الإجابة الرقمية النهائية فقط داخل الوسمين <answer>...</answer> دون أي نص إضافي بعدهما.<|im_end|>\n<|im_start|>user\nاشترى أحمد 3 دفاتر بسعر 4 ريالات للدفتر الواحد. كم دفع؟<|im_end|>\n<|im_start|>assistant\n"
```

## Qualitative Examples (8 Improvements + 2 Failure Cases)

{{QUALITATIVE_EXAMPLES}}

## Training Configuration

- **Method**: 4-bit QLoRA GRPO (`lora_rank=16`, `lora_alpha=16`, `optim=paged_adamw_8bit`, `learning_rate=5e-6`, `max_grad_norm=0.5`, `num_generations=6`, `max_completion_length=640`, `max_steps=1000`)
- **Hardware**: Kaggle `NVIDIA Tesla T4` (16 GB VRAM), `fp16=true`, `bf16=false`, `use_vllm=false`
- **Repository**: [tahadeab-ai/ara-reason-grpo](https://github.com/tahadeab-ai/ara-reason-grpo)
