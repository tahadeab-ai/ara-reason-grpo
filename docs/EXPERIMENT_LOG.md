# Experiment Log

## Phase 0 — Infrastructure & 5 Verification Gates (Kaggle T4x2)

Environment: Kaggle Python `3.13.16`, `torch 2.11.0+cu130`, `CUDA 13.0`, `unsloth 2026.12.3`, `trl 1.15.0`, `2 × Tesla T4 (15,360 MiB)`.

| Gate | Run ID | Config / Condition | Result | Key Metrics |
| --- | --- | --- | --- | --- |
| Gate 1 | `smoke_gate_1` | 20 steps, 32 samples, `use_vllm=false` | **PASS** (`completed`, 0 OOM) | Peak VRAM: `1,820.82 MB`; `7.45 sec/step` (logged step 1–20), `9.38 s/it` wall; ~`152 tokens/sec` (`28,490` tokens); `nan_steps=0`; `frac_reward_zero_std=1.0` |
| Gate 2 | `smoke_gate_2_vllm` | 5 steps, `use_vllm=true` | **MEASURED FAIL** -> locked `use_vllm: false` | Failed at model load (`ImportError: Please install vLLM before enabling fast_inference`). Locked `use_vllm: false` in `configs/grpo_t4_full.yaml` |
| Gate 3 | `smoke_gate_3_resume` | `--resume --max-steps 25` from step-20 checkpoint | **PASS** (`completed`, 0 OOM) | Resumed at **step 21**, finished **step 25**; Peak VRAM: `1,810.46 MB`; `9.76 sec/step`; `nan_steps=0` |
| Gate 4 | `smoke_gate_4_crash` | `--simulate-failure-at-step 2` | **PASS** | `run_manifest.json` (`step: 2`, `stop_reason: exception: RuntimeError: Simulated failure gate test`), `stdout_stderr.log`, `env_snapshot.txt`, `metrics_history.jsonl` uploaded to `runs/smoke_gate_4_crash/` |
| Gate 5 | N/A | Pin `IFM/Arabic-gsm8k_verified` commit SHA | **PASS** | Pinned `7004c5c0783fb16da73e62f5a47cab1c0820fae2` (`main_train`: 7,473, `main_test`: 1,306, `socratic_test`: 1,319) in both YAML configs |

## Phase 1 — `smoke_fix_verify` & Full Baseline (`v0.2.0-baseline`)

### Step A: `smoke_fix_verify` (5 steps, `configs/grpo_t4_smoke.yaml`)
- **Run ID**: `smoke_fix_verify` (`completed`, `nan_steps=0`, Peak VRAM: `1,774.97 MB`)
- **Step 2 signal**: `reward=0.6` (`correctness=0.5`, `numeric_format=0.1`), `grad_norm=0.2677`, `frac_reward_zero_std=0.0`, `clipped_ratio=0.75`
- **Diagnosis on steps 1, 3, 4, 5**: `frac_reward_zero_std=1.0` (4/5 mean `0.80`) with `completions/clipped_ratio=1.0` at `max_completion_length=384` because base `Qwen3-1.7B` thinks in English (`<think>Okay, let's try...`) and hits the 384-token cap before `</think><answer>`.
- **Fix**: Updated `configs/grpo_t4_smoke.yaml` to match `configs/grpo_t4_full.yaml` (`max_completion_length: 640`, `num_generations: 6`).

### Step B: Full Baseline Evaluation (`unsloth/Qwen3-1.7B`, 2-shard T4x2, `max_new_tokens=512`)
- **Dataset Snapshot**: Archived `dataset_snapshot/` (`train.parquet`, `test.parquet`, `sample_problems.parquet`, `eval_manifest.json`) on `tahadhiab/ara-reason-grpo-checkpoints`.
- **Test Coverage**: `1,306 / 1,306` unique `problem_id`s matching `docs/eval_manifest.json` (`0` duplicates).

| Metric | Baseline (`unsloth/Qwen3-1.7B`) |
| --- | --- |
| Accuracy | **37.83%** (95% Bootstrap CI: `[35.07%, 40.51%]`) |
| Format Compliance (`<think>...</think><answer>...</answer>`) | **19.91%** |
| Mean Arabic Consistency Score | **0.0007** |
| English Leakage Rate (`[A-Za-z]{3,}`) | **100.00%** (1,306 / 1,306) |
| CJK Leakage Rate | **0.23%** (3 / 1,306) |
| Mean `<think>` Length (all rows) | **231.5 chars** |

## Phase 2 — Full GRPO Training (`configs/grpo_t4_full.yaml`, 1,000 Steps)

| Batch | Run ID | Steps | Stop Reason | Key Metrics |
| --- | --- | --- | --- | --- |
| Batch 1 | `grpo_full_batch_1` | `1 -> 822` | `wall_clock_limit` (10h 40m) | `nan_steps=0`; `mean_dead_group_ratio=0.1490`; step 822: `format=0.479`, `numeric=0.383`, `correctness=1.083`, `clipped_ratio=0.042` |
| Batch 2 | `grpo_full_batch_2` | `823 -> 1000` | `completed` | `nan_steps=0`; `mean_dead_group_ratio=0.0674`; step 1000: `format=0.229`, `numeric=0.183`, `correctness=0.917` (step 999: `format=0.479`, `correctness=1.417`) |

## Phase 3 — Final GRPO Evaluation & Automated Reporting (`main_test`, N = 1,306)

- **Test Coverage**: `1,306 / 1,306` unique `problem_id`s matching `docs/eval_manifest.json` (`0` duplicates).
- **Charts**: [docs/assets/reward_curves.png](docs/assets/reward_curves.png), [docs/assets/baseline_vs_grpo.png](docs/assets/baseline_vs_grpo.png)

| Metric | Baseline (`Qwen3-1.7B`) | GRPO (`step 1000`) | Delta |
| --- | --- | --- | --- |
| Accuracy (95% Bootstrap CI) | 37.83% `[35.07%, 40.51%]` | **53.06%** `[50.54%, 55.59%]` | **+15.24 pp** |
| Format Compliance (`<think>...</think><answer>...</answer>`) | 19.91% | **70.29%** | **+50.38 pp** |
| Mean Arabic Consistency Score | 0.0007 | **0.0037** | **+0.0030** |
| English Leakage Rate (`[A-Za-z]{3,}`) | 100.00% | 100.00% | 0.00 pp |
| CJK Leakage Rate | 0.23% | **0.08%** | **-0.15 pp** |
| Mean `<think>` Length | 231.5 chars | **637.0 chars** | **+405.5 chars** |

## Phase 4 — GGUF Export & Public Release (`v1.0.0`)

- **Public HF Repo**: [tahadhiab/ara-reason-qwen3-1.7b-grpo](https://huggingface.co/tahadhiab/ara-reason-qwen3-1.7b-grpo)
- **Merged 16-bit Weights**: `model.safetensors` (`3,441,185,608` bytes)
- **GGUF (`Q4_K_M`)**: `ara-reason-qwen3-1.7b-grpo-Q4_K_M.gguf` (`1,107,409,120` bytes)
- **GGUF (`Q8_0`)**: `ara-reason-qwen3-1.7b-grpo-Q8_0.gguf` (`1,834,426,592` bytes)
- **Provenance**: `eval_results/eval_baseline.jsonl`, `eval_results/eval_grpo.jsonl`, `docs/eval_manifest.json`, `README.md`, `docs/assets/*.png`

## `v1.1.0` — Arabic CoT SFT Cold-Start + Language-Gated GRPO

- **SFT Cold-Start (`runs/sft_coldstart_v1_1/`)**: 400 clean Arabic examples (`>= 60%` Arabic letters, strictly disjoint from `docs/eval_manifest.json`), 2 epochs, `lora_rank=16`, `lr=2e-4`, `optim=paged_adamw_8bit`.
- **Language-Gated GRPO (`grpo_v1_1_batch_1`, 800 steps)**: `configs/grpo_t4_v1_1.yaml`, `nan_steps=0`, `dead_group_ratio=0.0` at step 800, `rewards/format_reward/mean=0.5000`, `rewards/arabic_consistency_reward/mean=0.9864`, `rewards/numeric_format_reward/mean=0.4000`.
- **3-Way Evaluation (`eval_grpo_v1_1`, N = 1,306, `think_text`-only leakage)**:
  - **Baseline (`v0.2.0`)**: `37.83%` acc `[35.07%, 40.51%]`, `19.91%` format, `0.19%` Arabic purity, `19.91%` English leakage, `231.5` chars.
  - **GRPO-Only (`v1.0.0`)**: `53.06%` acc `[50.54%, 55.59%]`, `70.29%` format, `0.94%` Arabic purity, `70.29%` English leakage, `637.0` chars.
  - **SFT+Arabic-GRPO (`v1.1.0`)**: `38.97%` acc `[36.22%, 41.65%]`, `98.85%` format, `98.61%` Arabic purity, `0.92%` English leakage, `0.08%` CJK leakage, `199.4` chars.
- **Charts**: [docs/assets/reward_curves_v1_1.png](docs/assets/reward_curves_v1_1.png), [docs/assets/ablation_3way.png](docs/assets/ablation_3way.png)

## M0/M1 Retroactive v2 Metric Audit (`v0.2.0` / `v1.0.0` / `v1.1.0`)

Re-evaluated archived `n=1306` greedy JSONLs from `tahadhiab/ara-reason-qwen3-1.7b-grpo` using Evaluation Framework v2 (with mathematical notation exemption). Full report: [`experiments/reports/v1_audit_v2_metrics.md`](../experiments/reports/v1_audit_v2_metrics.md).

- **`v0.2.0`**: Greedy Acc `37.83%`, Joint Arabic-Correct **`0.00%`**, Format `19.91%`, Arabic Purity `0.96%`, Truncation `55.59%`, Mean Think Words `280.9`, Spearman `rho = -0.7123` (`p = 9.982e-203`).
- **`v1.0.0`**: Greedy Acc `53.06%`, Joint Arabic-Correct **`0.00%`**, Format `70.29%`, Arabic Purity `1.35%`, Truncation `29.25%`, Mean Think Words `228.5`, Spearman `rho = -0.6020` (`p = 1.395e-129`).
- **`v1.1.0`**: Greedy Acc `38.97%`, Joint Arabic-Correct **`38.82%`**, Format `98.85%`, Arabic Purity `99.85%`, Truncation `1.15%`, Mean Think Words `45.5`, Spearman `rho = -0.2296` (`p = 4.35e-17`).
- **McNemar / Paired Bootstrap (Greedy Accuracy)**:
  - `v1.0.0 vs v0.2.0`: `+15.24 pp` `[+12.71, +17.76]`, `b=63 / c=262`, `p = 5.502e-30`.
  - `v1.1.0 vs v0.2.0`: `+1.15 pp` `[-1.84, +4.21]`, `b=198 / c=213`, `p = 0.4899`.
  - `v1.1.0 vs v1.0.0`: `-14.09 pp` `[-17.08, -11.10]`, `b=301 / c=117`, `p = 8.801e-20`.
- **Held-out Dev Split**: `docs/dev_manifest.json` (`dev=300`, `train_v2=7173`, `test=1306`, `seed=42`, verified 3-way disjoint by SHA-256 and normalized text).
