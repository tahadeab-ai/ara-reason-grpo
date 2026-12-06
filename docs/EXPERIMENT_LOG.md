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
