"""Zero-loss resumable GRPO training script for Kaggle T4 and Colab T4."""

from __future__ import annotations

import argparse
import dataclasses
import inspect
import json
import logging
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO

from src.hf_config import get_hf_revision

try:
    import unsloth  # noqa: F401
except ImportError:
    pass

from src.callbacks import (
    GRPOMetricsAndSampleCallback,
    HFSyncCallback,
    TrainerCallback,
    WallClockGuard,
    backup_to_kaggle_dir,
    capture_env_snapshot,
)
from src.data_loader import format_prompt_for_qwen3, load_arabic_gsm8k
from src.rewards import build_reward_funcs

logger = logging.getLogger(__name__)


class _TeeStream:
    """Mirror writes to both the original console stream and a log file."""

    def __init__(self, primary: TextIO, mirror: TextIO) -> None:
        self.primary = primary
        self.mirror = mirror

    def write(self, data: str) -> int:
        self.primary.write(data)
        if not self.mirror.closed:
            self.mirror.write(data)
        return len(data)

    def flush(self) -> None:
        self.primary.flush()
        if not self.mirror.closed:
            self.mirror.flush()

    def isatty(self) -> bool:
        return bool(getattr(self.primary, "isatty", lambda: False)())


class SimulateFailureCallback(TrainerCallback):
    """Raise a simulated RuntimeError at a target step for failure-upload gate tests."""

    def __init__(self, fail_at_step: int) -> None:
        self.fail_at_step = fail_at_step

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        """Raise RuntimeError once `global_step` reaches `fail_at_step`."""
        if int(getattr(state, "global_step", 0)) >= self.fail_at_step:
            raise RuntimeError("Simulated failure gate test")
        return control


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for GRPO training."""
    parser = argparse.ArgumentParser(description="Resumable GRPO trainer for Arabic math")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument("--run-id", default=None, help="Unique run ID (default: UTC + git sha)")
    parser.add_argument("--resume", action="store_true", help="Resume from HF latest_checkpoint")
    parser.add_argument(
        "--simulate-failure-at-step",
        type=int,
        default=None,
        help="Optional step at which to raise RuntimeError for failure-upload testing",
    )
    parser.add_argument(
        "--use-vllm",
        choices=("true", "false"),
        default=None,
        help="Optional override for config use_vllm boolean",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional override for config max_steps",
    )
    return parser.parse_args(argv)


def filter_supported_kwargs(
    target_cls: Any,
    kwargs: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    """Filter `kwargs` to parameters accepted by `target_cls` (dataclass or __init__)."""
    if dataclasses.is_dataclass(target_cls):
        supported = {f.name for f in dataclasses.fields(target_cls)}
    else:
        params = inspect.signature(target_cls.__init__).parameters
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return dict(kwargs), []
        supported = set(params.keys()) - {"self"}

    filtered = {k: v for k, v in kwargs.items() if k in supported}
    skipped = [k for k in kwargs if k not in supported]
    if skipped:
        logger.info("Skipping unsupported %s kwargs: %s", target_cls.__name__, skipped)
    return filtered, skipped


def generate_run_id() -> str:
    """Generate a unique run_id combining UTC timestamp and short git SHA."""
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    try:
        sha = (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True)
            .strip()
        )
    except Exception:
        sha = "nogit"
    return f"{ts}_{sha}"


def create_run_manifest(
    manifest_path: str | Path,
    run_id: str,
    config_path: str,
    cfg: dict[str, Any],
) -> Path:
    """Write initial `run_manifest.json` before training starts."""
    path = Path(manifest_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_id": run_id,
        "config_path": config_path,
        "model_name": cfg.get("model_name"),
        "dataset_name": cfg.get("dataset_name"),
        "dataset_split": cfg.get("dataset_split"),
        "dataset_revision": cfg.get("dataset_revision"),
        "init_adapter_hf_path": cfg.get("init_adapter_hf_path"),
        "loss_type": cfg.get("loss_type", "grpo"),
        "reward_version": cfg.get("reward_version", "v1"),
        "use_vllm": bool(cfg.get("use_vllm", False)),
        "start_time": datetime.now(timezone.utc).isoformat(),
        "end_time": None,
        "step": 0,
        "stop_reason": "running",
        "nan_steps": 0,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def finalize_run_manifest(
    manifest_path: str | Path,
    step: int,
    stop_reason: str,
    nan_steps: int = 0,
) -> Path:
    """Update `run_manifest.json` with final step, stop_reason, nan_steps, and end_time."""
    path = Path(manifest_path)
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
    else:
        payload = {}
    payload["step"] = int(step)
    payload["stop_reason"] = stop_reason
    payload["nan_steps"] = int(nan_steps)
    payload["end_time"] = datetime.now(timezone.utc).isoformat()
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _download_resume_checkpoint(
    hf_checkpoint_repo: str,
    local_dir: Path,
    subdir: str = "latest_checkpoint",
    revision: str | None = None,
) -> str | None:
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=hf_checkpoint_repo,
            repo_type="model",
            revision=get_hf_revision(revision),
            allow_patterns=f"{subdir}/*",
            local_dir=str(local_dir),
        )
        ckpt_dir = local_dir / subdir
        if ckpt_dir.exists() and any(ckpt_dir.iterdir()):
            logger.info("Downloaded resume checkpoint to %s", ckpt_dir)
            return str(ckpt_dir)
    except Exception as exc:
        logger.warning("Could not download %s from %s: %s", subdir, hf_checkpoint_repo, exc)
    return None


def _download_init_adapter(
    hf_checkpoint_repo: str,
    hf_subpath: str,
    local_dir: Path,
    revision: str | None = None,
) -> Path:
    from huggingface_hub import snapshot_download

    clean_subpath = hf_subpath.strip("/")
    snapshot_download(
        repo_id=hf_checkpoint_repo,
        repo_type="model",
        revision=get_hf_revision(revision),
        allow_patterns=f"{clean_subpath}/*",
        local_dir=str(local_dir),
    )
    adapter_dir = local_dir / clean_subpath
    if not (adapter_dir / "adapter_config.json").exists():
        raise FileNotFoundError(
            f"Expected adapter_config.json at {adapter_dir} from "
            f"{hf_checkpoint_repo}/{clean_subpath}"
        )
    logger.info("Downloaded initial SFT adapter to %s", adapter_dir)
    return adapter_dir


def _upload_final_artifacts(
    hf_checkpoint_repo: str,
    run_id: str,
    file_paths: list[Path],
) -> None:
    try:
        from huggingface_hub import HfApi

        api = HfApi()
        for path in file_paths:
            if path.exists():
                api.upload_file(
                    path_or_fileobj=str(path),
                    path_in_repo=f"runs/{run_id}/{path.name}",
                    repo_id=hf_checkpoint_repo,
                    repo_type="model",
                )
    except Exception as exc:
        logger.warning("Final HF upload failed for run %s: %s", run_id, exc)


def run_training(args: argparse.Namespace) -> None:
    """Execute full resumable GRPO training with tee logging and finally HF upload."""
    import yaml

    cfg: dict[str, Any] = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.use_vllm is not None:
        cfg["use_vllm"] = args.use_vllm == "true"
    if args.max_steps is not None:
        cfg["max_steps"] = args.max_steps

    run_id = args.run_id or generate_run_id()
    run_dir = Path("outputs") / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    output_dir = run_dir / "checkpoints"
    manifest_path = run_dir / "run_manifest.json"
    env_snapshot_path = run_dir / "env_snapshot.txt"
    log_path = run_dir / "stdout_stderr.log"

    orig_stdout, orig_stderr = sys.stdout, sys.stderr
    log_file = log_path.open("a", encoding="utf-8")
    sys.stdout = _TeeStream(orig_stdout, log_file)  # type: ignore[assignment]
    sys.stderr = _TeeStream(orig_stderr, log_file)  # type: ignore[assignment]

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")

    nan_tracker: dict[str, int] = {"nan_steps": 0}
    wall_clock_guard: WallClockGuard | None = None
    trainer: Any = None
    stop_reason = "unknown"

    try:
        capture_env_snapshot(str(env_snapshot_path))
        create_run_manifest(manifest_path, run_id, args.config, cfg)

        latest_ckpt_subdir = str(cfg.get("latest_checkpoint_subdir", "latest_checkpoint"))
        resume_path: str | None = None
        if args.resume:
            resume_path = _download_resume_checkpoint(
                cfg["hf_checkpoint_repo"],
                Path("/kaggle/working/resume_ckpt"),
                subdir=latest_ckpt_subdir,
            )

        init_adapter_dir: Path | None = None
        if resume_path is None and cfg.get("init_adapter_hf_path"):
            init_adapter_dir = _download_init_adapter(
                cfg["hf_checkpoint_repo"],
                str(cfg["init_adapter_hf_path"]),
                Path("/kaggle/working/init_adapter"),
            )

        splits = load_arabic_gsm8k(
            dataset_name=cfg["dataset_name"],
            revision=cfg.get("dataset_revision"),
            max_train_samples=cfg.get("max_train_samples"),
            seed=int(cfg.get("seed", 42)),
        )

        from trl import GRPOConfig, GRPOTrainer
        from unsloth import FastLanguageModel

        max_seq_len = int(cfg["max_prompt_length"]) + int(cfg["max_completion_length"])
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=cfg["model_name"],
            revision=get_hf_revision(cfg.get("hf_revision")),
            max_seq_length=max_seq_len,
            load_in_4bit=bool(cfg.get("load_in_4bit", True)),
            fast_inference=bool(cfg.get("use_vllm", False)),
            max_lora_rank=int(cfg["lora_rank"]),
            gpu_memory_utilization=float(cfg.get("vllm_gpu_memory_utilization", 0.6)),
        )
        if init_adapter_dir is not None:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(init_adapter_dir), is_trainable=True)
            FastLanguageModel.for_training(model)
        else:
            model = FastLanguageModel.get_peft_model(
                model,
                r=int(cfg["lora_rank"]),
                lora_alpha=int(cfg["lora_alpha"]),
                target_modules=[
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "gate_proj",
                    "up_proj",
                    "down_proj",
                ],
                use_gradient_checkpointing="unsloth",
                random_state=int(cfg.get("seed", 42)),
            )

        from datasets import Dataset

        train_records = [
            {
                "prompt": format_prompt_for_qwen3(tokenizer, row["question"]),
                "ground_truth": row["ground_truth"],
            }
            for row in splits["train"]
        ]
        train_dataset = Dataset.from_list(train_records)

        grpo_kwargs = {
            "output_dir": str(output_dir),
            "learning_rate": float(cfg["learning_rate"]),
            "per_device_train_batch_size": int(cfg["per_device_train_batch_size"]),
            "gradient_accumulation_steps": int(cfg["gradient_accumulation_steps"]),
            "num_generations": int(cfg["num_generations"]),
            "max_prompt_length": int(cfg["max_prompt_length"]),
            "max_completion_length": int(cfg["max_completion_length"]),
            "max_steps": int(cfg["max_steps"]),
            "max_grad_norm": float(cfg["max_grad_norm"]),
            "beta": float(cfg["beta"]),
            "optim": str(cfg["optim"]),
            "fp16": bool(cfg.get("fp16", True)),
            "bf16": bool(cfg.get("bf16", False)),
            "save_total_limit": int(cfg.get("save_total_limit", 1)),
            "use_vllm": bool(cfg.get("use_vllm", False)),
            "logging_steps": 1,
            "seed": int(cfg.get("seed", 42)),
            "report_to": "none",
        }
        if cfg.get("loss_type"):
            grpo_kwargs["loss_type"] = str(cfg["loss_type"])
        filtered_grpo_kwargs, skipped_grpo = filter_supported_kwargs(GRPOConfig, grpo_kwargs)
        grpo_args = GRPOConfig(**filtered_grpo_kwargs)
        active_loss_type = str(
            getattr(grpo_args, "loss_type", filtered_grpo_kwargs.get("loss_type", "grpo"))
        )
        logger.info("Active GRPOConfig loss_type: %s (skipped=%s)", active_loss_type, skipped_grpo)
        if manifest_path.exists():
            m = json.loads(manifest_path.read_text(encoding="utf-8"))
            m["active_loss_type"] = active_loss_type
            m["reward_version"] = str(cfg.get("reward_version", "v1"))
            manifest_path.write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")

        wall_clock_guard = WallClockGuard(
            max_wall_clock_minutes=float(cfg["max_wall_clock_minutes"]),
            save_interval_minutes=float(cfg["save_interval_minutes"]),
        )
        metrics_cb = GRPOMetricsAndSampleCallback(
            run_dir=run_dir,
            sample_problems=splits["sample_problems"],
            tokenizer=tokenizer,
            sample_log_steps=int(cfg.get("sample_log_steps", 50)),
            max_new_tokens=int(cfg["max_completion_length"]),
            nan_tracker=nan_tracker,
        )
        hf_sync_cb = HFSyncCallback(
            run_dir=run_dir,
            output_dir=output_dir,
            hf_checkpoint_repo=cfg["hf_checkpoint_repo"],
            run_id=run_id,
            manifest_path=manifest_path,
            latest_checkpoint_name=latest_ckpt_subdir,
        )
        callbacks: list[TrainerCallback] = [wall_clock_guard, metrics_cb, hf_sync_cb]
        if args.simulate_failure_at_step is not None:
            callbacks.append(SimulateFailureCallback(args.simulate_failure_at_step))

        reward_funcs = build_reward_funcs(
            arabic_gated_correctness=bool(cfg.get("arabic_gated_correctness", False)),
            arabic_consistency_weight=float(cfg.get("arabic_consistency_weight", 0.4)),
            reward_version=str(cfg.get("reward_version", "v1")),
        )
        trainer_kwargs: dict[str, Any] = {
            "model": model,
            "reward_funcs": reward_funcs,
            "args": grpo_args,
            "train_dataset": train_dataset,
            "callbacks": callbacks,
        }
        trainer_params = inspect.signature(GRPOTrainer.__init__).parameters
        if "processing_class" in trainer_params:
            trainer_kwargs["processing_class"] = tokenizer
        else:
            trainer_kwargs["tokenizer"] = tokenizer
        filtered_trainer_kwargs, _ = filter_supported_kwargs(GRPOTrainer, trainer_kwargs)
        trainer = GRPOTrainer(**filtered_trainer_kwargs)

        trainer.train(resume_from_checkpoint=resume_path)
        stop_reason = (
            wall_clock_guard.stop_reason
            if wall_clock_guard and wall_clock_guard.stop_reason
            else "completed"
        )
    except Exception as exc:
        stop_reason = f"exception: {type(exc).__name__}: {exc}"
        traceback.print_exc()
        raise
    finally:
        final_step = int(getattr(getattr(trainer, "state", None), "global_step", 0))
        finalize_run_manifest(
            manifest_path=manifest_path,
            step=final_step,
            stop_reason=stop_reason,
            nan_steps=nan_tracker.get("nan_steps", 0),
        )
        sys.stdout.flush()
        sys.stderr.flush()
        sys.stdout, sys.stderr = orig_stdout, orig_stderr
        if not log_file.closed:
            log_file.close()

        artifact_files = [
            manifest_path,
            env_snapshot_path,
            log_path,
            run_dir / "metrics_history.jsonl",
            run_dir / "sample_completions.jsonl",
        ]
        backup_to_kaggle_dir(
            run_id=run_id,
            files=artifact_files,
            checkpoint_dir=HFSyncCallback.find_latest_checkpoint(output_dir),
        )
        _upload_final_artifacts(
            hf_checkpoint_repo=cfg["hf_checkpoint_repo"],
            run_id=run_id,
            file_paths=artifact_files,
        )


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint."""
    args = parse_args(argv)
    run_training(args)


if __name__ == "__main__":
    main()
