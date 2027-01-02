# ara-reason-grpo

[![Source license: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-315D91?style=flat-square)](LICENSE)
[![Latest stable release](https://img.shields.io/github/v/release/tahadeab-ai/ara-reason-grpo?style=flat-square)](https://github.com/tahadeab-ai/ara-reason-grpo/releases/latest)
[![CPU checks and evaluation smoke tests](https://github.com/tahadeab-ai/ara-reason-grpo/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/tahadeab-ai/ara-reason-grpo/actions/workflows/ci.yml)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white&style=flat-square)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white&style=flat-square)](requirements-kaggle.txt)
[![Unsloth](https://img.shields.io/badge/Unsloth-Fast%20QLoRA-00A67E?style=flat-square)](requirements-kaggle.txt)
[![TRL](https://img.shields.io/badge/TRL-Dr.%20GRPO%20%2F%20SFT-FF6F00?style=flat-square)](requirements-kaggle.txt)
[![4-bit QLoRA](https://img.shields.io/badge/4--bit-QLoRA-6B46C1?style=flat-square)](configs/dr_grpo/dr_grpo_v2_e05.yaml)
[![llama.cpp](https://img.shields.io/badge/llama.cpp-GGUF%20Q4__K__M%20%2F%20Q8__0-2C5282?style=flat-square)](https://huggingface.co/tahadhiab/ara-reason-qwen3-1.7b-grpo)
[![Ollama](https://img.shields.io/badge/Ollama-Modelfile-000000?style=flat-square)](Modelfile)
[![Kaggle T4](https://img.shields.io/badge/Kaggle-T4%20%2F%20T4x2-20BEFF?logo=kaggle&logoColor=white&style=flat-square)](scripts/run_kaggle_job.sh)

[![Hugging Face model](https://img.shields.io/badge/Hugging%20Face-Model%20v2.0.0-FFCA28?style=flat-square&logo=huggingface&logoColor=212529)](https://huggingface.co/tahadhiab/ara-reason-qwen3-1.7b-grpo)
[![Hugging Face Space](https://img.shields.io/badge/Hugging%20Face-Live%20Space-38bdf8?style=flat-square&logo=huggingface&logoColor=212529)](https://huggingface.co/spaces/tahadhiab/ara-reason-qwen3-1.7b-demo)

Arabic mathematical reasoning mitigating the **Observed Language–Reasoning Trade-off** in `unsloth/Qwen3-1.7B` through verified Arabic CoT SFT (`E03`) + **Dr. GRPO (`E05`)** with **Reward System v2**, engineered for Kaggle T4 (16 GB VRAM) GPUs and licensed under **Apache 2.0**.

## Highlights (`v2.0.0`)

- **58.50% Greedy Accuracy** and **58.12% Joint Arabic-Correct** on unseen `main_test` (`N = 1,306`) — **`+20.67 pp`** over Baseline (`p = 2.421e-41`), **`+19.53 pp`** over `v1.1.0` (`p = 3.036e-39`), and **`+5.67 pp`** over `E03` SFT (`p = 2.27e-06`).
- **99.66% Arabic Purity** inside `<think>`, **99.31% Format Compliance**, and **0.69% Truncation Rate** (`4.52%` residual English prose leakage, `0.23%` CJK leakage).
- **Test-Time Scaling (`N = 200` stratified `main_test`, `k = 8`, `T = 0.7`, `top_p = 0.95`):** **`Maj@8 = 69.50%`** (`+11.00 pp` over greedy) and **`Pass@8 = 86.50%`** (`joint_pass@8 = 86.50%`).
- **Offline Edge GGUFs:** `Qwen3-1.7B.Q4_K_M.gguf` (`1.11 GB`) and `Qwen3-1.7B.Q8_0.gguf` (`1.83 GB`) published on Hugging Face (`v1.1.0` remains permanently preserved under HF tag `v1.1.0`).

## 5-Way Ablation on Unseen `main_test` (`N = 1,306`)

| Model | Greedy Accuracy | Joint Arabic-Correct | Format Compliance | Arabic Purity | English Leakage* | CJK Leakage | Truncation Rate | Mean Think Words |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v0.2.0` Baseline | `37.83%` | `0.00%` | `19.91%` | `0.96%` | `19.91%` | `0.23%` | `55.59%` | `280.9` |
| `v1.0.0` GRPO-Only | `53.06%` | `0.00%` | `70.29%` | `1.35%` | `70.29%` | `0.08%` | `29.25%` | `228.5` |
| `v1.1.0` Short-SFT+GRPO | `38.97%` | `38.82%` | `98.85%` | **`99.85%`** | **`0.92%`** | **`0.08%`** | `1.15%` | `45.5` |
| `v2.0-E03` Long-CoT SFT | `52.83%` | `52.37%` | `98.09%` | `99.64%` | `4.82%` | `0.38%` | `1.91%` | `80.7` |
| **`v2.0-E05` Dr. GRPO** | **`58.50%`** | **`58.12%`** | **`99.31%`** | `99.66%` | `4.52%` | `0.23%` | **`0.69%`** | `93.3` |

*\*`<think>`-only English leakage is bounded by Format Compliance for `v0.2.0` (`19.91%`) and `v1.0.0` (`70.29%`). **Token-budget disclosure:** `v0.2.0`/`v1.0.0`/`v1.1.0` `main_test` runs used `max_new_tokens=512`, whereas `v2.0-E03`/`E05` used `max_new_tokens=768`. Because `v1.1.0` truncated only `1.15%` (`45.5` mean words), `E05` vs `v1.1.0` is practically unaffected; on the matched `768`-token `Dev Set` (`N=300`), `E05` beats Baseline by `+15.00 pp` Greedy (`p = 2.522e-6`) and `+62.67 pp` Joint Arabic-Correct (`p = 5.098e-57`).*

### Paired Statistical Significance (`main_test`, `N = 1,306`, 2,000 bootstrap samples, `seed = 42`)

| Comparison | Metric | Delta | 95% Bootstrap CI | McNemar `b / c` | Exact `p-value` |
| --- | --- | ---: | :---: | :---: | ---: |
| **`E05 vs E03`** | Greedy Accuracy | **`+5.67 pp`** | `[+3.37, +7.96]` | `84 / 158` | **`2.27e-06`** |
| **`E05 vs E03`** | Joint Arabic-Correct | **`+5.74 pp`** | `[+3.37, +8.12]` | `86 / 161` | **`2.103e-06`** |
| **`E05 vs v1.1.0`** | Greedy Accuracy | **`+19.53 pp`** | `[+16.69, +22.21]` | `75 / 330` | **`3.036e-39`** |
| **`E05 vs v1.1.0`** | Joint Arabic-Correct | **`+19.30 pp`** | `[+16.46, +22.05]` | `75 / 327` | **`1.315e-38`** |
| **`E05 vs v1.0.0`** | Greedy Accuracy | **`+5.44 pp`** | `[+2.60, +8.35]` | `143 / 214` | **`0.0002024`** |
| **`E05 vs v1.0.0`** | Joint Arabic-Correct | **`+58.12 pp`** | `[+55.28, +60.80]` | `0 / 759` | **`6.596e-229`** |
| **`E05 vs v0.2.0`** | Greedy Accuracy | **`+20.67 pp`** | `[+17.69, +23.58]` | `80 / 350` | **`2.421e-41`** |
| **`E05 vs v0.2.0`** | Joint Arabic-Correct | **`+58.12 pp`** | `[+55.28, +60.80]` | `0 / 759` | **`6.596e-229`** |

## Release Charts (`v2.0.0`)

![5-Way Ablation](https://github.com/tahadeab-ai/ara-reason-grpo/releases/download/v2.0.0/ablation_5way_v2.png)

![Dr. GRPO v2 Curves](https://github.com/tahadeab-ai/ara-reason-grpo/releases/download/v2.0.0/dr_grpo_v2_curves.png)

![Maj@8 Test-Time Scaling](https://github.com/tahadeab-ai/ara-reason-grpo/releases/download/v2.0.0/maj8_scaling_v2.png)

## Artifacts & Downloads

| Artifact | Link | Size | SHA-256 |
| --- | --- | ---: | --- |
| **Merged `FP16` (`v2.0.0`)** | [Hugging Face `main`](https://huggingface.co/tahadhiab/ara-reason-qwen3-1.7b-grpo) | — | — |
| **GGUF `Q4_K_M` (`v2.0.0`)** | [`Qwen3-1.7B.Q4_K_M.gguf`](https://huggingface.co/tahadhiab/ara-reason-qwen3-1.7b-grpo/resolve/v2.0.0/Qwen3-1.7B.Q4_K_M.gguf) | `1,107,415,360` B | `36f871c22bee5e7ad8d5bf9ef2baae8c3ad8414166a5b9f4db41faf77cb6cd89` |
| **GGUF `Q8_0` (`v2.0.0`)** | [`Qwen3-1.7B.Q8_0.gguf`](https://huggingface.co/tahadhiab/ara-reason-qwen3-1.7b-grpo/resolve/v2.0.0/Qwen3-1.7B.Q8_0.gguf) | `1,834,426,976` B | `7845c0096a3dbf07d6d94b4e614a693d2ef61105a1b6bbef34193bdee2814241` |
| **Archived `v1.1.0` Weights** | [HF Tag `v1.1.0`](https://huggingface.co/tahadhiab/ara-reason-qwen3-1.7b-grpo/tree/v1.1.0) | — | Preserved |
| **Live Showcase Space** | [tahadhiab/ara-reason-qwen3-1.7b-demo](https://huggingface.co/spaces/tahadhiab/ara-reason-qwen3-1.7b-demo) | — | Static Space |

*Note: Dedicated `FP16` vs `Q8_0` vs `Q4_K_M` quantization regression benchmarking is planned as a `v2.0.1` follow-up evaluation (see [research/LIMITATIONS.md](research/LIMITATIONS.md)).*

## Quickstart (Ollama / `llama.cpp` / Reproduction)

```bash
# Ollama (using included Modelfile + Qwen3-1.7B.Q4_K_M.gguf)
ollama create ara-reason -f Modelfile && ollama run ara-reason "اشترى أحمد 3 دفاتر بسعر 4 ريالات للدفتر الواحد. كم دفع؟"

# llama.cpp (Desktop or Android Termux)
llama-cli -m Qwen3-1.7B.Q4_K_M.gguf -p "<|im_start|>system\nأنت مساعد ذكي متخصص في حل المسائل الرياضية. فكّر خطوة بخطوة باللغة العربية الفصحى الواضحة داخل الوسمين <think>...</think>، ثم اكتب الإجابة الرقمية النهائية فقط داخل الوسمين <answer>...</answer> دون أي نص إضافي بعدهما.<|im_end|>\n<|im_start|>user\nاشترى أحمد 3 دفاتر بسعر 4 ريالات للدفتر الواحد. كم دفع؟<|im_end|>\n<|im_start|>assistant\n"

# Verify linting and tests
ruff check . && pytest -v
```

## Research Paper & Documentation

- [research/PAPER.md](research/PAPER.md) — Full `v2.0.0` technical report
- [research/LIMITATIONS.md](research/LIMITATIONS.md) — Token-budget disclosure, scope, and pending `v2.0.1` quantization check
- [docs/EXPERIMENT_LOG.md](docs/EXPERIMENT_LOG.md) — Complete experimental audit trail (`Phase 0` through `M10`)
- [CITATION.cff](CITATION.cff) — Citation metadata (`v2.0.0`)

## License

Licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for third-party model and dataset attributions.

---

**Author:** Taha Dhiab (`tahadeab60@gmail.com`) · [GitHub](https://github.com/tahadeab-ai) · [Hugging Face](https://huggingface.co/tahadhiab)
