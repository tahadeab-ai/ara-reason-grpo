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
- **Decision**: Lock precision to `fp16=True, bf16=False` and treat `use_vllm` as a measured gate (defaulting to `false` until benchmarked in the smoke test).
- **Rationale**:
  - NVIDIA T4 uses the Turing architecture (SM 7.5), which lacks native hardware `bfloat16` Tensor Core support; `bf16` falls back to slow emulation or fails in `bitsandbytes`/FlashAttention paths.
  - `vllm` on 16GB Turing GPUs can introduce memory contention with 4-bit LoRA weights and Triton/FlashAttention compatibility issues, so `use_vllm: true` vs `false` is gated on empirical smoke-test throughput and VRAM stability.

## 4. Immutable `runs/<run_id>/` Logging on Hugging Face Hub
- **Decision**: Persist training logs, metrics, and sample completions under immutable `runs/<run_id>/` directories in the HF checkpoint repository rather than updating a shared mutable index file.
- **Rationale**:
  - Concurrent T4x2 processes (Design C) or resumed Kaggle sessions writing to a single shared index file risk race conditions, partial overwrites, and lost history.
  - Append-only `runs/<run_id>/` folders guarantee atomic, conflict-free provenance for every run.
