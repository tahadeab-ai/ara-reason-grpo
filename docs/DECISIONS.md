# Architecture Decisions

## 1. Exclusion of TPU v3-8
- **Decision**: TPU v3-8 is explicitly excluded; all training and evaluation target NVIDIA T4 GPUs.
- **Rationale**:
  - `unsloth` and `bitsandbytes` (4-bit QLoRA / `paged_adamw_8bit`) rely on CUDA kernels and have no XLA/TPU backend.
  - GRPO generates variable-length rollouts (`num_generations=4`) followed by dynamic reward scoring, which causes frequent XLA graph recompilations and severe padding overhead on TPU v3-8.

## 2. Kaggle T4x2 Execution Strategy (Design C)
- **Decision**: On Kaggle `T4x2` instances, run two independent single-GPU processes pinned via `CUDA_VISIBLE_DEVICES=0` and `CUDA_VISIBLE_DEVICES=1` (Design C) rather than multi-GPU DDP or `vllm_mode="server"`.
- **Rationale**:
  - Kaggle T4x2 GPUs communicate over PCIe without NVLink, making NCCL synchronization and `vllm_mode="server"` fragile and prone to deadlocks or IPC timeouts.
  - Independent processes allow parallel hyperparameter/reward ablations or 2-shard evaluation with zero cross-GPU coordination overhead.

## 3. Precision (`fp16=True, bf16=False`) and `use_vllm` Gate on Turing SM 7.5
- **Decision**: Lock precision to `fp16=True, bf16=False` and lock `use_vllm: false` in `configs/grpo_t4_full.yaml` (measured in Phase 0 Gate 2).
- **Rationale**:
  - NVIDIA T4 uses the Turing architecture (SM 7.5), which lacks native hardware `bfloat16` Tensor Core support; `bf16` falls back to slow emulation or fails in `bitsandbytes`/FlashAttention paths.
  - In Phase 0 Gate 2 (`smoke_gate_2_vllm`), `use_vllm=true` failed immediately (`ImportError: Unsloth: Please install vLLM before enabling fast_inference!`) because `vllm` is not installed on Kaggle's Python 3.13 + CUDA 13.0 runtime. Meanwhile, `use_vllm=false` (Gate 1) ran 20 steps with **0 OOM**, **1,820.82 MB** peak VRAM, and **7.45–9.38 sec/step**.

## 4. Immutable `runs/<run_id>/` Logging on Hugging Face Hub
- **Decision**: Persist training logs, metrics, and sample completions under immutable `runs/<run_id>/` directories in the HF checkpoint repository rather than updating a shared mutable index file.
- **Rationale**:
  - Concurrent T4x2 processes (Design C) or resumed Kaggle sessions writing to a single shared index file risk race conditions, partial overwrites, and lost history.
  - Append-only `runs/<run_id>/` folders guarantee atomic, conflict-free provenance for every run.

## 5. Dataset Revision & Split Selection (`IFM/Arabic-gsm8k_verified`)
- **Decision**: Pin `dataset_revision: "7004c5c0783fb16da73e62f5a47cab1c0820fae2"` and use the `main_train` (7,473 rows) and `main_test` (1,306 rows) splits (`socratic_test` has 1,319 rows).
- **Rationale**:
  - `IFM/Arabic-gsm8k_verified` publishes `main_train`, `main_test`, `socratic_train`, and `socratic_test` rather than generic `train`/`test` names. Using `main_train`/`main_test` avoids Socratic sub-question annotations while preserving an exact, reproducible commit hash.

## 6. SFT Cold-Start + Language-Gated GRPO (`v1.1.0`)
- **Decision**: Precede GRPO with a 2-epoch, 400-example Arabic CoT SFT cold-start (`src/sft_coldstart.py`) and enable `arabic_gated_correctness: true` with `arabic_consistency_weight: 1.0` (`configs/grpo_t4_v1_1.yaml`).
- **Rationale**:
  - In `v1.0.0`, `correctness_reward=2.0` vs `arabic_consistency_reward=0.4` allowed `Qwen3-1.7B` to keep its English `<think>` prior (`0.94%` Arabic purity, `70.29%` English leakage inside `<think>`).
  - SFT cold-start + language-gated correctness (`2.0` if Arabic ratio `>= 0.70`, else `0.8`) flipped `<think>` reasoning to **98.61% Arabic Purity** and **98.85% Format Compliance** (`0.92%` English leakage).
  - Trade-off: `v1.1.0` achieved `38.97%` accuracy vs `53.06%` in `v1.0.0`, because concise Arabic SFT targets anchored `<think>` length to `199.4 chars` (vs `637.0 chars` in `v1.0.0`) and Qwen3-1.7B's base math prior is stronger in English.

## 7. `think_text`-Only Leakage Metric & Apache-2.0 Migration (`v1.1.0`)
- **Decision**: Migrate project license from MIT to Apache-2.0 (with `NOTICE`) and compute English/CJK leakage strictly inside extracted `<think>` text (excluding `<think>`/`<answer>` XML tags).
- **Rationale**:
  - Scanning full completions caused `<think>` and `<answer>` tags to trigger `[A-Za-z]{3,}`, falsely reporting 100% English leakage even on pure Arabic outputs.
  - Apache-2.0 aligns with the `unsloth/Qwen3-1.7B` base model license and provides explicit patent grant protection.

