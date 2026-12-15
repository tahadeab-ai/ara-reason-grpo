# ara-reason-grpo

Arabic mathematical reasoning with Group Relative Policy Optimization (GRPO) on `unsloth/Qwen3-1.7B`, engineered for Kaggle T4 (16GB VRAM) GPUs.

## Overview

This repository trains and evaluates an Arabic math reasoning model using 4-bit QLoRA and GRPO on `IFM/Arabic-gsm8k_verified` (fallback: `Omartificial-Intelligence-Space/Arabic-gsm8k`). All configurations, memory budgets, and logging workflows are tailored for Kaggle's T4 / T4x2 environment and 12-hour session limits.

## Architecture

- **Base Model**: `unsloth/Qwen3-1.7B` (4-bit QLoRA, `fp16=true`, `bf16=false`, `lora_rank=16`, `paged_adamw_8bit`).
- **Compute Target**: Single-GPU T4 processes (`CUDA_VISIBLE_DEVICES=0/1` on T4x2 for parallel ablations or 2-shard evaluation). TPU v3-8 is excluded (see [docs/DECISIONS.md](docs/DECISIONS.md)).
- **Configs**:
  - [configs/grpo_t4_smoke.yaml](configs/grpo_t4_smoke.yaml) — 20-step smoke test & `use_vllm` gate benchmark.
  - [configs/grpo_t4_full.yaml](configs/grpo_t4_full.yaml) — 1000-step full run with 10h 40m wall-clock safety cutoff.
- **Provenance**: Immutable `runs/<run_id>/` logs and checkpoints pushed to Hugging Face Hub (`tahadhiab/ara-reason-grpo-checkpoints`).

## Phase Status

| Phase | Description | Status |
| --- | --- | --- |
| Phase 0 | Repo scaffolding, configs, decisions, CI, dataset revision pinning | Done |
| Phase 1 | Reward functions, prompt formatting, `smoke_fix_verify`, and full Baseline (`37.83%` acc, `19.91%` format) | Done (`v0.2.0-baseline`) |
| Phase 2 | Full GRPO training & checkpointing on Kaggle T4 (`configs/grpo_t4_full.yaml`) | Done (`1,000` steps) |
| Phase 3 | Final evaluation, automated reporting, and model card | Done (`53.06%` acc, `70.29%` format) |
| Phase 4 | GGUF export (`Q4_K_M` & `Q8_0`), public HF publishing, and `v1.0.0` release | Done (`v1.0.0`) |

## Public Release Links

- **Hugging Face Model**: [tahadhiab/ara-reason-qwen3-1.7b-grpo](https://huggingface.co/tahadhiab/ara-reason-qwen3-1.7b-grpo)
- **GGUF (`Q4_K_M`, 1.11 GB)**: [ara-reason-qwen3-1.7b-grpo-Q4_K_M.gguf](https://huggingface.co/tahadhiab/ara-reason-qwen3-1.7b-grpo/blob/main/ara-reason-qwen3-1.7b-grpo-Q4_K_M.gguf)
- **GGUF (`Q8_0`, 1.83 GB)**: [ara-reason-qwen3-1.7b-grpo-Q8_0.gguf](https://huggingface.co/tahadhiab/ara-reason-qwen3-1.7b-grpo/blob/main/ara-reason-qwen3-1.7b-grpo-Q8_0.gguf)
- **Dataset Snapshot**: [IFM/Arabic-gsm8k_verified](https://huggingface.co/datasets/IFM/Arabic-gsm8k_verified/tree/7004c5c0783fb16da73e62f5a47cab1c0820fae2) (`tahadhiab/ara-reason-grpo-checkpoints/dataset_snapshot/`)

## Results (`IFM/Arabic-gsm8k_verified`, N = 1,306)

| Metric | Baseline (`Qwen3-1.7B`) | GRPO (`step 1000`) | Delta |
| --- | --- | --- | --- |
| **Accuracy (95% Bootstrap CI)** | 37.83% `[35.07%, 40.51%]` | **53.06%** `[50.54%, 55.59%]` | **+15.24 pp** |
| **Format Compliance** | 19.91% | **70.29%** | **+50.38 pp** |
| **Mean Arabic Consistency** | 0.0007 | **0.0037** | **+0.0030** |
| **CJK Leakage Rate** | 0.23% | **0.08%** | **-0.15 pp** |
| **Mean `<think>` Length** | 231.5 chars | **637.0 chars** | **+405.5 chars** |

![GRPO Reward Curves](docs/assets/reward_curves.png)
![Baseline vs GRPO](docs/assets/baseline_vs_grpo.png)

## License

Licensed under the [Apache License 2.0](LICENSE) (see [NOTICE](NOTICE) for third-party attributions).
