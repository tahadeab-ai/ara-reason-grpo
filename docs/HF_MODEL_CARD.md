---
base_model: unsloth/Qwen3-1.7B
datasets:
  - IFM/Arabic-gsm8k_verified
license: apache-2.0
language:
  - ar
tags:
  - grpo
  - dr-grpo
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
            value: 58.50
            name: Greedy Accuracy (%)
          - type: joint_arabic_correct
            value: 58.12
            name: Joint Arabic-Correct (%)
---

# ara-reason-qwen3-1.7b-grpo (`v2.0.0`)

[![Hugging Face Space](https://img.shields.io/badge/🤗%20Hugging%20Face-Live%20Demo%20Space-blue)](https://huggingface.co/spaces/tahadhiab/ara-reason-qwen3-1.7b-demo)
[![GitHub Release v2.0.0](https://img.shields.io/badge/GitHub-Release%20v2.0.0-059669)](https://github.com/tahadeab-ai/ara-reason-grpo/releases/tag/v2.0.0)

Arabic mathematical reasoning model fine-tuned from `unsloth/Qwen3-1.7B` using verified Arabic CoT SFT (`E03`) + **Dr. GRPO (`E05`)** with **Reward System v2** on `IFM/Arabic-gsm8k_verified` (`train_v2 = 7,173`, `dev = 300`, `main_test = 1,306`, 3-way SHA-256 disjoint).

> Legacy **`v1.1.0`** weights and GGUFs remain permanently preserved under Hugging Face tag [`v1.1.0`](https://huggingface.co/tahadhiab/ara-reason-qwen3-1.7b-grpo/tree/v1.1.0).

## 5-Way Ablation on Unseen `main_test` (`N = 1,306`)

| Model | Greedy Accuracy | Joint Arabic-Correct | Format Compliance | Arabic Purity | English Leakage* | CJK Leakage | Truncation Rate | Mean Think Words |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v0.2.0` Baseline | `37.83%` | `0.00%` | `19.91%` | `0.96%` | `19.91%` | `0.23%` | `55.59%` | `280.9` |
| `v1.0.0` GRPO-Only | `53.06%` | `0.00%` | `70.29%` | `1.35%` | `70.29%` | `0.08%` | `29.25%` | `228.5` |
| `v1.1.0` Short-SFT+GRPO | `38.97%` | `38.82%` | `98.85%` | **`99.85%`** | **`0.92%`** | **`0.08%`** | `1.15%` | `45.5` |
| `v2.0-E03` Long-CoT SFT | `52.83%` | `52.37%` | `98.09%` | `99.64%` | `4.82%` | `0.38%` | `1.91%` | `80.7` |
| **`v2.0-E05` Dr. GRPO** | **`58.50%`** | **`58.12%`** | **`99.31%`** | `99.66%` | `4.52%` | `0.23%` | **`0.69%`** | `93.3` |

*\*`<think>`-only English leakage is bounded by Format Compliance for `v0.2.0` (`19.91%`) and `v1.0.0` (`70.29%`). **Token-budget note:** `v0.2.0`/`v1.0.0`/`v1.1.0` `main_test` runs used `max_new_tokens=512`, whereas `v2.0-E03`/`E05` used `max_new_tokens=768`. Because `v1.1.0` truncated only `1.15%` (`45.5` mean think words), `E05` vs `v1.1.0` is practically unaffected; on the matched `768`-token `Dev Set` (`N=300`), `E05` beats Baseline by `+15.00 pp` Greedy (`p = 2.522e-6`) and `+62.67 pp` Joint Arabic-Correct (`p = 5.098e-57`).*

### Paired Statistical Significance (`main_test`, `N = 1,306`, 2,000 bootstrap samples, `seed = 42`)

| Comparison | Metric | Delta | 95% Bootstrap CI | McNemar `b / c` | Exact `p-value` |
| --- | --- | ---: | :---: | :---: | ---: |
| `E05 vs E03` | Greedy Accuracy | `+5.67 pp` | `[+3.37, +7.96]` | `84 / 158` | `2.27e-06` |
| `E05 vs E03` | Joint Arabic-Correct | `+5.74 pp` | `[+3.37, +8.12]` | `86 / 161` | `2.103e-06` |
| `E05 vs v1.1.0` | Greedy Accuracy | `+19.53 pp` | `[+16.69, +22.21]` | `75 / 330` | `3.036e-39` |
| `E05 vs v1.1.0` | Joint Arabic-Correct | `+19.30 pp` | `[+16.46, +22.05]` | `75 / 327` | `1.315e-38` |
| `E05 vs v1.0.0` | Greedy Accuracy | `+5.44 pp` | `[+2.60, +8.35]` | `143 / 214` | `0.0002024` |
| `E05 vs v1.0.0` | Joint Arabic-Correct | `+58.12 pp` | `[+55.28, +60.80]` | `0 / 759` | `6.596e-229` |
| `E05 vs v0.2.0` | Greedy Accuracy | `+20.67 pp` | `[+17.69, +23.58]` | `80 / 350` | `2.421e-41` |
| `E05 vs v0.2.0` | Joint Arabic-Correct | `+58.12 pp` | `[+55.28, +60.80]` | `0 / 759` | `6.596e-229` |

### Test-Time Scaling (`E05 Maj@8`, `N = 200` stratified `main_test`, `k = 8`, `T = 0.7`, `top_p = 0.95`)

- **Greedy (`k = 1`):** `58.50%` (full `main_test`)
- **`Maj@8`:** **`69.50%`** (`+11.00 pp`)
- **`Pass@8`:** **`86.50%`** (`joint_pass@8 = 86.50%`)

## GGUF Artifacts (`v2.0.0`)

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `Qwen3-1.7B.Q4_K_M.gguf` | `1,107,415,360` | `36f871c22bee5e7ad8d5bf9ef2baae8c3ad8414166a5b9f4db41faf77cb6cd89` |
| `Qwen3-1.7B.Q8_0.gguf` | `1,834,426,976` | `7845c0096a3dbf07d6d94b4e614a693d2ef61105a1b6bbef34193bdee2814241` |

*Dedicated `FP16` vs `Q8_0` vs `Q4_K_M` quantization regression benchmarking on the Dev Set is pending a `v2.0.1` follow-up evaluation.*

## Quickstart (Ollama & `llama.cpp`)

```bash
ollama create ara-reason -f Modelfile && ollama run ara-reason "اشترى أحمد 3 دفاتر بسعر 4 ريالات للدفتر الواحد. كم دفع؟"
```

```bash
llama-cli -m Qwen3-1.7B.Q4_K_M.gguf -p "<|im_start|>system\nأنت مساعد ذكي متخصص في حل المسائل الرياضية. فكّر خطوة بخطوة باللغة العربية الفصحى الواضحة داخل الوسمين <think>...</think>، ثم اكتب الإجابة الرقمية النهائية فقط داخل الوسمين <answer>...</answer> دون أي نص إضافي بعدهما.<|im_end|>\n<|im_start|>user\nاشترى أحمد 3 دفاتر بسعر 4 ريالات للدفتر الواحد. كم دفع؟<|im_end|>\n<|im_start|>assistant\n"
```

## License & Attribution

Licensed under the **Apache License 2.0** (see `LICENSE` and `NOTICE`).  
Base model: `unsloth/Qwen3-1.7B` (Apache-2.0). Dataset: `IFM/Arabic-gsm8k_verified` (MIT).  
Repository: [tahadeab-ai/ara-reason-grpo](https://github.com/tahadeab-ai/ara-reason-grpo).
