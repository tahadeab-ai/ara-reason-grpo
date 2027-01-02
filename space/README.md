---
title: Ara-Reason Qwen3 1.7B GRPO
emoji: 🧮
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 5.23.0
app_file: app.py
suggested_hardware: zero-a10g
pinned: false
license: apache-2.0
short_description: Live ZeroGPU Arabic math demo (Qwen3-1.7B Dr. GRPO v2.0.0)
models:
- tahadhiab/ara-reason-qwen3-1.7b-grpo
tags:
- arabic-nlp
- math-reasoning
- grpo
- dr-grpo
- qwen3
- gradio
- zerogpu
---

# Ara-Reason Qwen3-1.7B (`v2.0.0`) — Live ZeroGPU Demo

Live interactive Gradio ZeroGPU demo for [`tahadhiab/ara-reason-qwen3-1.7b-grpo`](https://huggingface.co/tahadhiab/ara-reason-qwen3-1.7b-grpo) — an Arabic mathematical reasoning model trained with verified Arabic CoT SFT (`E03`) + **Dr. GRPO (`E05`)** and **Reward System v2** on top of `unsloth/Qwen3-1.7B`, separating step-by-step Arabic reasoning (`<think>...</think>`) from the final answer (`<answer>...</answer>`).

## 5-Way Ablation on Unseen `main_test` (`N = 1,306`)

| Model | Greedy Accuracy | Joint Arabic-Correct | Format Compliance | Arabic Purity | English Leakage* | Truncation | Mean Words |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline `v0.2.0` | 37.83% | 0.00% | 19.91% | 0.96% | 19.91% | 55.59% | 280.9 |
| GRPO-Only `v1.0.0` | 53.06% | 0.00% | 70.29% | 1.35% | 70.29% | 29.25% | 228.5 |
| Short-SFT+GRPO `v1.1.0` | 38.97% | 38.82% | 98.85% | **99.85%** | **0.92%** | 1.15% | 45.5 |
| Long-CoT SFT `v2.0-E03` | 52.83% | 52.37% | 98.09% | 99.64% | 4.82% | 1.91% | 80.7 |
| **Dr. GRPO `v2.0-E05`** | **58.50%** | **58.12%** | **99.31%** | 99.66% | 4.52% | **0.69%** | 93.3 |

*\*`<think>`-only English leakage is bounded by Format Compliance for `v0.2.0` (`19.91%`) and `v1.0.0` (`70.29%`). Historical `v0.2.0`/`v1.0.0`/`v1.1.0` `main_test` runs used `max_new_tokens=512`; `v2.0-E03`/`E05` used `768`. On the matched `768`-token Dev Set (`N=300`), `E05` beats Baseline by `+15.00 pp` Greedy (`p=2.522e-6`) and `+62.67 pp` Joint Arabic-Correct (`p=5.098e-57`).*

- **Test-Time Scaling (`N = 200` stratified `main_test`, `k = 8`, `T = 0.7`, `top_p = 0.95`):** **`Maj@8 = 69.50%`** (`+11.00 pp` over greedy), **`Pass@8 = 86.50%`**.

## Local Inference (GGUF / Ollama / `llama.cpp`)

- **[`Qwen3-1.7B.Q4_K_M.gguf`](https://huggingface.co/tahadhiab/ara-reason-qwen3-1.7b-grpo/resolve/v2.0.0/Qwen3-1.7B.Q4_K_M.gguf)** (`1.11 GB`, SHA-256 `36f871c22bee5e7ad8d5bf9ef2baae8c3ad8414166a5b9f4db41faf77cb6cd89`)
- **[`Qwen3-1.7B.Q8_0.gguf`](https://huggingface.co/tahadhiab/ara-reason-qwen3-1.7b-grpo/resolve/v2.0.0/Qwen3-1.7B.Q8_0.gguf)** (`1.83 GB`, SHA-256 `7845c0096a3dbf07d6d94b4e614a693d2ef61105a1b6bbef34193bdee2814241`)
- Legacy `v1.1.0` weights remain preserved under HF tag [`v1.1.0`](https://huggingface.co/tahadhiab/ara-reason-qwen3-1.7b-grpo/tree/v1.1.0).

## Links & Author

- **Author:** Taha Mohammed Mohammed Saleh Dhiab (`tahadeab60@gmail.com`)
- **GitHub Release `v2.0.0`:** https://github.com/tahadeab-ai/ara-reason-grpo/releases/tag/v2.0.0
- **Repository:** https://github.com/tahadeab-ai/ara-reason-grpo
- **License:** Apache 2.0
