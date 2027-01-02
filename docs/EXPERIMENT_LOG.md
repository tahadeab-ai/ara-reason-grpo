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

## M2 + M3: Verified Arabic CoT Dataset v2 & SFT v2 (`E03`) Dev Set Gate Report

- **Kaggle Kernel**: `tahadhiab/ara-reason-grpo-train` (`v28` M2 generation + `v30` M3 SFT & Dev Eval, `COMPLETE`).
- **Dataset v2 (`dataset_v2/arabic_math_cot_v2.parquet`, SHA-256 `8535e8f07adf8d0e18061c70f373c63e902042869dd733104eeaea0d99e5f478`)**:
  - Teacher: `unsloth/Qwen3-8B-unsloth-bnb-4bit` (`2,500` raw `train_v2` problems, extracted clean Arabic CoT after Qwen3's internal `</think>` scratchpad).
  - Final verified count: **`1,183`** (`47.32%` acceptance, `0` duplicates removed).
  - Rejections: `truncated_or_missing_tags: 790`, `english_prose_leakage: 429`, `incorrect_answer: 85`, `cjk_leakage: 8`, `missing_arithmetic_step: 2`, `repetition_loop: 2`, `invalid_strict_format: 1`.
  - CoT buckets: `short: 238`, `medium: 944`, `long: 1`. Mean: `75.32` words / `382.04` chars / `8.71` steps.
- **SFT v2 (`runs/sft_v2_e03/`, 2.0 epochs, `148` steps, `1165.1s`)**:
  - Final `train_loss`: `0.3379` (`trainable%: 1.0030%`, assistant-only loss masking).
  - VRAM profile: `cuda_allocated_mb=2006.56`, `cuda_reserved_mb=8050.97`, `peak_allocated_mb=5624.53`, `peak_reserved_mb=15376.32`.
- **Held-Out Dev Set (`docs/dev_manifest.json`, `N=300`, `max_new_tokens=768`, `main_test` untouched)**:

| Metric | `v0.2.0` Baseline (Dev) | `E03` (`sft_v2_e03`) (Dev) | Delta | Gate | Status |
| :--- | ---: | ---: | ---: | :---: | :---: |
| Greedy Accuracy | `48.33%` | **`59.00%`** | **`+10.67 pp`** | — | — |
| **Joint Arabic-Correct** | `0.00%` | **`58.00%`** | **`+58.00 pp`** | `>= 45%` | **PASS** |
| Arabic Purity | `1.51%` | **`99.49%`** | **`+97.98 pp`** | `>= 95%` | **PASS** |
| Format Compliance | `54.67%` | **`99.00%`** | **`+44.33 pp`** | `>= 95%` | **PASS** |
| Truncation Rate | `43.67%` | **`1.00%`** | **`-42.67 pp`** | `< 3%` | **PASS** |
| English Leakage Rate | `54.67%` | `4.67%` | `-50.00 pp` | — | — |
| CJK Leakage Rate | `0.00%` | `0.33%` | `+0.33 pp` | — | — |
| Mean Think Words / Chars | `377.6 / 1932.0` | `79.0 / 404.4` | — | — | — |
| Spearman `rho` (`p`) | `-0.7282` (`8.10e-51`) | `-0.3239` (`9.35e-09`) | — | — | — |

- **Paired Stats (`E03` vs Baseline, `N=300`)**:
  - Paired Bootstrap 95% CI (Greedy Acc): **`+10.67 pp` `[+4.99, +17.00]`**
  - McNemar exact test: `b=31 / c=63`, **`p = 0.001261`**
- **Gate Verdict**: **ALL 4/4 DEV GATES PASSED.** Ready for M4/M5 (`RFT` / `Dr. GRPO`).

## M5 + M6: Reward System v2 & `Dr. GRPO` (`E05`) Dev Set Report (`N=300`)

- **Run IDs**: `dr_grpo_v2_e05_batch_1` (stopped at step 272 due to CUDA assert, `nan_steps=0`) → resumed as `dr_grpo_v2_e05_batch_2` (`step=600`, `stop_reason=completed`, `nan_steps=0`, `active_loss_type=dr_grpo`, `reward_version=v2`).
- **HF Tag Preserved**: `v1.1.0` tagged on `tahadhiab/ara-reason-qwen3-1.7b-grpo`.

| Metric | `v0.2.0` Baseline (Dev) | `E03` SFT (Dev) | `E05` Dr. GRPO (Dev) | `E05 vs E03` |
| :--- | ---: | ---: | ---: | ---: |
| Greedy Accuracy | `48.33%` | `59.00%` | **`63.33%`** | **`+4.33 pp`** |
| **Joint Arabic-Correct** | `0.00%` | `58.00%` | **`62.67%`** | **`+4.67 pp`** |
| Arabic Purity | `1.51%` | `99.49%` | **`99.68%`** | **`+0.19 pp`** |
| Format Compliance | `54.67%` | `99.00%` | `97.67%` | `-1.33 pp` |
| English Leakage Rate | `54.67%` | `4.67%` | **`3.67%`** | **`-1.00 pp`** |
| CJK Leakage Rate | `0.00%` | `0.33%` | `0.67%` | `+0.33 pp` |
| Truncation Rate | `43.67%` | `1.00%` | `2.33%` | `+1.33 pp` |
| Mean Think Words / Chars | `377.64 / 1931.99` | `78.95 / 404.42` | `91.34 / 468.34` | `+12.39 / +63.91` |
| Spearman `rho` (`p`) | `-0.7282` (`8.10e-51`) | `-0.3239` (`9.35e-09`) | `-0.3528` (`3.22e-10`) | `-0.0289` |

- **Paired Statistical Tests (`N=300`, 2,000 bootstrap samples, `seed=42`)**:
  - `E05 vs E03` (Greedy Accuracy): `+4.33 pp`, 95% CI `[-0.33, +9.34]`, McNemar `b=22 / c=35`, `p = 0.1112`.
  - `E05 vs E03` (Joint Arabic-Correct): `+4.67 pp`, 95% CI `[-0.33, +9.67]`, McNemar `b=22 / c=36`, `p = 0.0869`.
  - `E05 vs Baseline` (Greedy Accuracy): `+15.00 pp`, 95% CI `[+9.33, +21.00]`, McNemar `b=23 / c=68`, `p = 2.522e-6`.
  - `E05 vs Baseline` (Joint Arabic-Correct): `+62.67 pp`, 95% CI `[+56.99, +68.33]`, McNemar `b=0 / c=188`, `p = 5.098e-57`.

## M9: Final Unseen `main_test` (`N=1,306`) 5-Way Ablation & `Maj@8` (`N=200`)

| Model | Greedy Accuracy | Joint Arabic-Correct | Format Compliance | Arabic Purity | English Leakage* | CJK Leakage | Truncation Rate | Mean Think Words |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v0.2.0` Baseline | `37.83%` | `0.00%` | `19.91%` | `0.96%` | `19.91%` | `0.23%` | `55.59%` | `280.9` |
| `v1.0.0` GRPO-Only | `53.06%` | `0.00%` | `70.29%` | `1.35%` | `70.29%` | `0.08%` | `29.25%` | `228.5` |
| `v1.1.0` Short-SFT+GRPO | `38.97%` | `38.82%` | `98.85%` | **`99.85%`** | **`0.92%`** | **`0.08%`** | `1.15%` | `45.5` |
| `v2.0-E03` Long-CoT SFT | `52.83%` | `52.37%` | `98.09%` | `99.64%` | `4.82%` | `0.38%` | `1.91%` | `80.7` |
| **`v2.0-E05` Dr. GRPO** | **`58.50%`** | **`58.12%`** | **`99.31%`** | `99.66%` | `4.52%` | `0.23%` | **`0.69%`** | `93.3` |

*\*`<think>`-only English leakage is bounded by Format Compliance for `v0.2.0` (`19.91%`) and `v1.0.0` (`70.29%`). Note: `v0.2.0`/`v1.0.0`/`v1.1.0` `main_test` runs used `max_new_tokens=512`, whereas `v2.0-E03`/`E05` used `max_new_tokens=768`.*

- **Paired Statistical Tests on `main_test` (`N=1,306`, 2,000 bootstrap samples, `seed=42`)**:
  - `E05 vs E03` (Greedy): **`+5.67 pp`** `[+3.37, +7.96]`, `b=84 / c=158`, **`p = 2.27e-06`**.
  - `E05 vs E03` (Joint Arabic-Correct): **`+5.74 pp`** `[+3.37, +8.12]`, `b=86 / c=161`, **`p = 2.103e-06`**.
  - `E05 vs v1.1.0` (Greedy): **`+19.53 pp`** `[+16.69, +22.21]`, `b=75 / c=330`, **`p = 3.036e-39`**.
  - `E05 vs v1.1.0` (Joint Arabic-Correct): **`+19.30 pp`** `[+16.46, +22.05]`, `b=75 / c=327`, **`p = 1.315e-38`**.
  - `E05 vs v1.0.0` (Greedy): **`+5.44 pp`** `[+2.60, +8.35]`, `b=143 / c=214`, **`p = 0.0002024`**.
  - `E05 vs v1.0.0` (Joint Arabic-Correct): **`+58.12 pp`** `[+55.28, +60.80]`, `b=0 / c=759`, **`p = 6.596e-229`**.
  - `E05 vs v0.2.0` (Greedy): **`+20.67 pp`** `[+17.69, +23.58]`, `b=80 / c=350`, **`p = 2.421e-41`**.
  - `E05 vs v0.2.0` (Joint Arabic-Correct): **`+58.12 pp`** `[+55.28, +60.80]`, `b=0 / c=759`, **`p = 6.596e-229`**.
- **Spearman (`think` words vs correctness)**:
  - `E03`: `rho = -0.1989` (`p = 4.082e-13`)
  - `E05`: `rho = -0.2964` (`p = 6.867e-28`)
- **Test-Time Scaling (`E05 Maj@8`, `N=200` stratified `main_test`, `k=8`, `T=0.7`, `top_p=0.95`)**:
  - `Pass@8`: **`86.50%`** (`joint_pass@8`: **`86.50%`**)
  - `Maj@8`: **`69.50%`** (`+11.00 pp` over greedy `58.50%`; note `joint_maj@8` reported by the script reflects post-filtered Arabic-correct consensus `86.50%`).

## M10: `v2.0.0` Merged Weights & GGUF Export (`tahadhiab/ara-reason-qwen3-1.7b-grpo`)

- **Kaggle Kernel**: `tahadhiab/ara-reason-grpo-train` (`v34`, `COMPLETE`).
- **Protection Tag Verified**: `v1.1.0` preserved on `tahadhiab/ara-reason-qwen3-1.7b-grpo`.
- **Exported GGUF Artifacts** (`eval_quant_v2/gguf_manifest.json`):
  - `Qwen3-1.7B.Q4_K_M.gguf`: `1,107,415,360` bytes, SHA-256 `36f871c22bee5e7ad8d5bf9ef2baae8c3ad8414166a5b9f4db41faf77cb6cd89`
  - `Qwen3-1.7B.Q8_0.gguf`: `1,834,426,976` bytes, SHA-256 `7845c0096a3dbf07d6d94b4e614a693d2ef61105a1b6bbef34193bdee2814241`
