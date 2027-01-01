# ara-reason-grpo

[![Source license: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-315D91?style=flat-square)](LICENSE)
[![Latest stable release](https://img.shields.io/github/v/release/tahadeab-ai/ara-reason-grpo?style=flat-square)](https://github.com/tahadeab-ai/ara-reason-grpo/releases/latest)
[![CPU checks and evaluation smoke tests](https://github.com/tahadeab-ai/ara-reason-grpo/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/tahadeab-ai/ara-reason-grpo/actions/workflows/ci.yml)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white&style=flat-square)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white&style=flat-square)](requirements-kaggle.txt)
[![Unsloth](https://img.shields.io/badge/Unsloth-Fast%20QLoRA-00A67E?style=flat-square)](requirements-kaggle.txt)
[![TRL](https://img.shields.io/badge/TRL-GRPO%20%2F%20SFT-FF6F00?style=flat-square)](requirements-kaggle.txt)
[![4-bit QLoRA](https://img.shields.io/badge/4--bit-QLoRA-6B46C1?style=flat-square)](configs/grpo_t4_v1_1.yaml)
[![llama.cpp](https://img.shields.io/badge/llama.cpp-GGUF%20Q4__K__M%20%2F%20Q8__0-2C5282?style=flat-square)](src/export_gguf.py)
[![Ollama](https://img.shields.io/badge/Ollama-Modelfile-000000?style=flat-square)](Modelfile)
[![Kaggle T4](https://img.shields.io/badge/Kaggle-T4%20%2F%20T4x2-20BEFF?logo=kaggle&logoColor=white&style=flat-square)](scripts/run_kaggle_job.sh)

[![Transformers dependency](https://img.shields.io/badge/Transformers-374D76?style=flat-square&logo=huggingface)](https://huggingface.co/docs/transformers/)
[![Hugging Face model](https://img.shields.io/badge/Hugging%20Face-Model-FFCA28?style=flat-square&logo=huggingface&logoColor=212529)](https://huggingface.co/tahadhiab/ara-reason-qwen3-1.7b-grpo)

Arabic mathematical reasoning with **SFT Cold-Start + Language-Gated GRPO** on `unsloth/Qwen3-1.7B`, engineered for Kaggle T4 (16GB VRAM) GPUs and licensed under **Apache 2.0**.

## Overview

`ara-reason-grpo` trains and evaluates an Arabic math reasoning model on `IFM/Arabic-gsm8k_verified` (`7,473` train / `1,306` test, 0% train/test leakage verified via SHA-256).

- **`v1.0.0` (GRPO-Only)**: Raised accuracy from `37.83%` to `53.06%` (`+15.24 pp`), but `Qwen3-1.7B` kept its English `<think>` prior (`0.94%` Arabic purity, `70.29%` English leakage inside `<think>`).
- **`v1.1.0` (SFT Cold-Start + Language-Gated GRPO)**: Added a 400-example Arabic CoT SFT warmup (`src/sft_coldstart.py`) plus Arabic-gated correctness (`2.0` if Arabic ratio `>= 0.70`, else `0.8`) and `arabic_consistency_reward` weight `1.0`. This achieved **98.61% Arabic Purity** inside `<think>` and **98.85% Format Compliance** (`0.92%` English leakage).

### Training Pipeline Comparison (`v1.0.0` vs `v1.1.0`)

```mermaid
flowchart LR
    Base["Qwen3-1.7B Base (4-bit QLoRA)"] --> V10["v1.0.0: GRPO-Only (53.06% Acc / 0.94% AR)"]
    Base --> SFT["400-Example Arabic CoT SFT Cold-Start"]
    SFT --> V11["v1.1.0: Language-Gated GRPO (38.97% Acc / 98.61% AR)"]
    V10 --> GGUF["GGUF Export (Q4_K_M / Q8_0)"]
    V11 --> GGUF
```

## Which Release Should I Use?

| Release | Math accuracy | Arabic purity | Choose this for | Checkpoint and GGUF downloads |
| --- | ---: | ---: | --- | --- |
| v1.0.0 (GRPO-Only) | **53.06%** | 0.94% | Highest math accuracy of the two, with mostly English reasoning. | [Weights](https://huggingface.co/tahadhiab/ara-reason-qwen3-1.7b-grpo/tree/b72672247691018ebf8be8e9a6460687ff4f8952) · [Q4_K_M](https://huggingface.co/tahadhiab/ara-reason-qwen3-1.7b-grpo/resolve/b72672247691018ebf8be8e9a6460687ff4f8952/ara-reason-qwen3-1.7b-grpo-Q4_K_M.gguf) · [Q8_0](https://huggingface.co/tahadhiab/ara-reason-qwen3-1.7b-grpo/resolve/b72672247691018ebf8be8e9a6460687ff4f8952/ara-reason-qwen3-1.7b-grpo-Q8_0.gguf) |
| v1.1.0 (SFT + Language-Gated GRPO) | 38.97% | **98.61%** | Clean Arabic chain-of-thought and **98.85%** format adherence, at a cost of **14.09 percentage points** in math accuracy. | [Weights](https://huggingface.co/tahadhiab/ara-reason-qwen3-1.7b-grpo/tree/d315a2b774c4cda23f0d8c0568464d4c8fc48a43) · [Q4_K_M](https://huggingface.co/tahadhiab/ara-reason-qwen3-1.7b-grpo/resolve/d315a2b774c4cda23f0d8c0568464d4c8fc48a43/ara-reason-qwen3-1.7b-grpo-Q4_K_M.gguf) · [Q8_0](https://huggingface.co/tahadhiab/ara-reason-qwen3-1.7b-grpo/resolve/d315a2b774c4cda23f0d8c0568464d4c8fc48a43/ara-reason-qwen3-1.7b-grpo-Q8_0.gguf) |

Both releases use the same filenames. The links pin each checkpoint by commit. The adapter on `main` belongs to v1.1.0.

## Architecture & Configs

- **Base Model**: `unsloth/Qwen3-1.7B` (Apache 2.0, 4-bit QLoRA, `fp16=true`, `bf16=false`, `lora_rank=16`, `paged_adamw_8bit`).
- **Dataset Snapshot**: `IFM/Arabic-gsm8k_verified` (MIT, pinned revision `7004c5c0783fb16da73e62f5a47cab1c0820fae2`).
- **Compute Target**: Single-GPU T4 processes (`CUDA_VISIBLE_DEVICES=0/1` on T4x2 for parallel 2-shard evaluation). See [docs/DECISIONS.md](docs/DECISIONS.md).
- **Configs**:
  - [configs/grpo_t4_smoke.yaml](configs/grpo_t4_smoke.yaml) — 20-step smoke test & `use_vllm` gate benchmark.
  - [configs/grpo_t4_full.yaml](configs/grpo_t4_full.yaml) — `v1.0.0` 1000-step GRPO-only run.
  - [configs/grpo_t4_v1_1.yaml](configs/grpo_t4_v1_1.yaml) — `v1.1.0` 800-step language-gated GRPO initialized from `runs/sft_coldstart_v1_1/adapter/`.

## Tech Stack & Engineering Highlights

| Component | Stack / Mechanism | Purpose |
| --- | --- | --- |
| **RLVR Policy Optimization** | `TRL` (`GRPOTrainer`), Language-Gated Rewards | Deterministic math correctness + Arabic `<think>` purity |
| **Arabic CoT Warmup** | `src/sft_coldstart.py` (`SFTTrainer`, 400 examples) | Shifts `<think>` prior from English to Modern Standard Arabic |
| **Memory-Efficient Training** | `Unsloth` + 4-bit QLoRA + `paged_adamw_8bit` | Fits 6-generation GRPO rollouts within 16 GB Kaggle T4 VRAM |
| **Edge Quantization** | `llama.cpp` (`Q4_K_M` 1.11 GB, `Q8_0` 1.83 GB) + `Modelfile` | Offline CPU, Ollama, and Android inference |
| **Evaluation Rigor** | SHA-256 leakage checks + 1,000-sample Bootstrap CI | Zero train/test overlap across all 1,306 `main_test` problems |
| **Reliability & CI** | `WallClockGuard`, 3-layer HF/Kaggle sync, GitHub Actions CI | Zero-loss resume across 12h sessions + `ruff` & `pytest` gates |

## 3-Way Ablation Results (`IFM/Arabic-gsm8k_verified`, N = 1,306)

*(English and CJK leakage rates are computed strictly inside extracted `<think>` text, excluding XML tags.)*

| Metric | Baseline (`v0.2.0`) | GRPO-Only (`v1.0.0`) | SFT+Arabic-GRPO (`v1.1.0`) | Delta (`v1.1` vs `v0.2`) |
| --- | --- | --- | --- | --- |
| **Accuracy (95% CI)** | 37.83% `[35.07%, 40.51%]` | 53.06% `[50.54%, 55.59%]` | **38.97%** `[36.22%, 41.65%]` | **+1.15 pp** |
| **Format Compliance** | 19.91% | 70.29% | **98.85%** | **+78.94 pp** |
| **Arabic Purity (`<think>`)** | 0.19% | 0.94% | **98.61%** | **+98.42 pp** |
| **English Leakage (`<think>`)** | 19.91% | 70.29% | **0.92%** | **-18.99 pp** |
| **CJK Leakage (`<think>`)** | 0.00% | 0.00% | **0.08%** | **+0.08 pp** |
| **Mean `<think>` Length** | 231.5 chars | 637.0 chars | **199.4 chars** | **-32.1 chars** |

![v1.1.0 GRPO Reward Curves](./docs/assets/reward_curves_v1_1.png)

![3-Way Ablation](./docs/assets/ablation_3way.png)

## Public Release Links

- **Hugging Face Live ZeroGPU Gradio Space**: [tahadhiab/ara-reason-qwen3-1.7b-demo](https://huggingface.co/spaces/tahadhiab/ara-reason-qwen3-1.7b-demo) (interactive live ZeroGPU Gradio demo)
- **Hugging Face Model**: [tahadhiab/ara-reason-qwen3-1.7b-grpo](https://huggingface.co/tahadhiab/ara-reason-qwen3-1.7b-grpo)
- **GGUF (`Q4_K_M`)**: `ara-reason-qwen3-1.7b-grpo-Q4_K_M.gguf`
- **GGUF (`Q8_0`)**: `ara-reason-qwen3-1.7b-grpo-Q8_0.gguf`
- **Ollama Modelfile**: [Modelfile](Modelfile)

## Why It Matters & When to Use Which Version

- **Offline Edge & Android Readiness**: `ara-reason-qwen3-1.7b-grpo-Q4_K_M.gguf` runs fully offline on consumer CPUs and Android devices (Termux + `llama.cpp` or Ollama) in **~1.11 GB RAM**.
- **1.7B Language–Reasoning Trade-off**:
  - **Choose `v1.1.0`** (`SFT+Arabic-GRPO`, current default) when you need **pure Modern Standard Arabic `<think>` reasoning** (`98.61%` Arabic purity, `98.85%` format compliance, `0.92%` English leakage).
  - **Choose `v1.0.0`** (`GRPO-Only`, archived on HF tag/JSONLs) when you prioritize **maximum answer accuracy** (`53.06%`) and don't mind English `<think>` chains.

## Local & Android Usage (One-Line Quickstart)

```bash
# Ollama (using included Modelfile + Q4_K_M GGUF)
ollama create ara-reason -f Modelfile && ollama run ara-reason "اشترى أحمد 3 دفاتر بسعر 4 ريالات للدفتر الواحد. كم دفع؟"

# llama.cpp (Desktop or Android Termux)
llama-cli -hf tahadhiab/ara-reason-qwen3-1.7b-grpo:Q4_K_M -p "<|im_start|>system\nأنت مساعد ذكي متخصص في حل المسائل الرياضية. فكّر خطوة بخطوة باللغة العربية الفصحى الواضحة داخل الوسمين <think>...</think>، ثم اكتب الإجابة الرقمية النهائية فقط داخل الوسمين <answer>...</answer> دون أي نص إضافي بعدهما.<|im_end|>\n<|im_start|>user\nاشترى أحمد 3 دفاتر بسعر 4 ريالات للدفتر الواحد. كم دفع؟<|im_end|>\n<|im_start|>assistant\n"

# Local Gradio Interactive Demo (CPU)
pip install -r space/requirements.txt && python space/app.py

# Reproduce Unit Tests & Linting
ruff check . && pytest -v
```

### Native Android App Integration (`SilentExec`)

[SilentExec Android](https://github.com/tahadeab-ai/silent-exec) is adding the Apache-2.0 `Q4_K_M` GGUF (1.11 GB download) to its on-device llama.cpp catalog for Arabic math in **Chat only**, not Agent mode. The app separates tagged reasoning from the final answer. Track availability in [SilentExec PR #12](https://github.com/tahadeab-ai/silent-exec/pull/12); this is not an APK release.

## License

Licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for third-party model and dataset attributions.

---

**Author:** Taha Dhiab (`tahadeab60@gmail.com`) · [GitHub](https://github.com/tahadeab-ai) · [Hugging Face](https://huggingface.co/tahadhiab) · [LinkedIn](https://www.linkedin.com/in/taha-dhiab)
