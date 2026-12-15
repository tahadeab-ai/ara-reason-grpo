"""Training callbacks, environment snapshot, and immutable HF Hub sync."""

from __future__ import annotations

import json
import logging
import math
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.data_loader import format_prompt_for_qwen3
from src.rewards import compute_all_rewards

try:
    from transformers import TrainerCallback
except ImportError:

    class TrainerCallback:  # type: ignore[no-redef]
        """Fallback base class when transformers is not installed locally."""


logger = logging.getLogger(__name__)


def _run_cmd_capture(cmd: list[str]) -> str:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
        output = (proc.stdout or proc.stderr or "").strip()
        return output if output else f"(exit {proc.returncode}, no output)"
    except Exception as exc:
        return f"(unavailable: {exc})"


def backup_to_kaggle_dir(
    run_id: str,
    files: list[Path],
    checkpoint_dir: Path | None = None,
    backup_root: Path = Path("/kaggle/working/kaggle_backup"),
) -> Path | None:
    """Copy telemetry files and latest checkpoint into Kaggle backup directory."""
    try:
        dest_dir = backup_root / run_id
        dest_dir.mkdir(parents=True, exist_ok=True)
        for src_path in files:
            if src_path.exists() and src_path.is_file():
                shutil.copy2(src_path, dest_dir / src_path.name)
        if checkpoint_dir is not None and checkpoint_dir.exists() and checkpoint_dir.is_dir():
            ckpt_dest = dest_dir / "latest_checkpoint"
            if ckpt_dest.exists():
                shutil.rmtree(ckpt_dest)
            shutil.copytree(checkpoint_dir, ckpt_dest)
        return dest_dir
    except OSError as exc:
        logger.warning("Kaggle backup copy skipped (%s): %s", backup_root, exc)
        return None


def capture_env_snapshot(output_path: str) -> Path:
    """Save Python, PyTorch, CUDA, git HEAD, nvidia-smi, and pip freeze to a text file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    try:
        import torch

        torch_ver = torch.__version__
        cuda_ver = str(torch.version.cuda)
        cuda_avail = str(torch.cuda.is_available())
    except Exception as exc:
        torch_ver = f"unavailable ({exc})"
        cuda_ver = "unavailable"
        cuda_avail = "False"

    lines = [
        f"timestamp_utc: {datetime.now(timezone.utc).isoformat()}",
        f"python_version: {sys.version.replace(chr(10), ' ')}",
        f"torch_version: {torch_ver}",
        f"cuda_version: {cuda_ver}",
        f"cuda_available: {cuda_avail}",
        f"git_head: {_run_cmd_capture(['git', 'rev-parse', 'HEAD'])}",
        "",
        "=== nvidia-smi ===",
        _run_cmd_capture(["nvidia-smi"]),
        "",
        "=== pip freeze ===",
        _run_cmd_capture([sys.executable, "-m", "pip", "freeze"]),
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


class WallClockGuard(TrainerCallback):
    """Trigger periodic saves and graceful stop before Kaggle/Colab session limits."""

    def __init__(
        self,
        max_wall_clock_minutes: float,
        save_interval_minutes: float,
        time_fn: Callable[[], float] | None = None,
    ) -> None:
        self.max_wall_clock_seconds = float(max_wall_clock_minutes) * 60.0
        self.save_interval_seconds = float(save_interval_minutes) * 60.0
        self._time_fn = time_fn or time.monotonic
        now = self._time_fn()
        self.start_time = now
        self.last_save_time = now
        self.stop_reason: str | None = None

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        """Request checkpoint save on interval and stop when wall-clock limit is reached."""
        now = self._time_fn()
        if now - self.last_save_time >= self.save_interval_seconds:
            control.should_save = True
            self.last_save_time = now

        if now - self.start_time >= self.max_wall_clock_seconds:
            control.should_save = True
            control.should_training_stop = True
            self.stop_reason = "wall_clock_limit"
            logger.warning(
                "WallClockGuard triggered stop at step %s (elapsed=%.1fs).",
                getattr(state, "global_step", "?"),
                now - self.start_time,
            )
        return control


class GRPOMetricsAndSampleCallback(TrainerCallback):
    """Log GRPO telemetry to metrics_history.jsonl and fixed Arabic sample completions."""

    def __init__(
        self,
        run_dir: str | Path,
        sample_problems: list[dict[str, str]],
        tokenizer: Any,
        sample_log_steps: int = 50,
        max_new_tokens: int = 512,
        nan_tracker: dict[str, int] | None = None,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.run_dir / "metrics_history.jsonl"
        self.samples_path = self.run_dir / "sample_completions.jsonl"
        self.sample_problems = sample_problems
        self.tokenizer = tokenizer
        self.sample_log_steps = max(1, int(sample_log_steps))
        self.max_new_tokens = max_new_tokens
        self.nan_tracker = nan_tracker if nan_tracker is not None else {"nan_steps": 0}
        self._last_sample_step = -1

    def _peak_vram_mb(self) -> float:
        try:
            import torch

            if torch.cuda.is_available():
                return round(torch.cuda.max_memory_allocated() / 1e6, 2)
        except Exception:
            pass
        return 0.0

    def on_log(
        self,
        args: Any,
        state: Any,
        control: Any,
        logs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        """Append structured step metrics to metrics_history.jsonl."""
        if not logs:
            return control

        loss = logs.get("loss")
        if isinstance(loss, float) and math.isnan(loss):
            self.nan_tracker["nan_steps"] = self.nan_tracker.get("nan_steps", 0) + 1
            logger.warning("NaN loss detected at step %s.", getattr(state, "global_step", "?"))

        reward_means = {
            key: val
            for key, val in logs.items()
            if isinstance(key, str) and key.startswith("rewards/")
        }
        tokens_per_sec = logs.get("tokens_per_sec")
        if tokens_per_sec is None:
            num_tokens = logs.get("num_tokens")
            step_time = logs.get("step_time")
            if (
                isinstance(num_tokens, (int, float))
                and isinstance(step_time, (int, float))
                and step_time > 0
            ):
                tokens_per_sec = round(float(num_tokens) / float(step_time), 2)

        record = {
            "step": int(getattr(state, "global_step", 0)),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "loss": loss,
            "reward_means": reward_means,
            "reward_std": logs.get("reward_std", logs.get("rewards/std")),
            "dead_group_ratio": logs.get(
                "dead_group_ratio", logs.get("frac_reward_zero_std")
            ),
            "clipped_ratio": logs.get("clipped_ratio", logs.get("completions/clipped_ratio")),
            "kl": logs.get("kl"),
            "nan_steps": self.nan_tracker.get("nan_steps", 0),
            "tokens_per_sec": tokens_per_sec,
            "peak_vram_mb": self._peak_vram_mb(),
        }
        with self.metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        return control

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        """Generate and score 5 fixed Arabic validation prompts every `sample_log_steps`."""
        step = int(getattr(state, "global_step", 0))
        if (
            step <= 0
            or step % self.sample_log_steps != 0
            or step == self._last_sample_step
            or not self.sample_problems
        ):
            return control

        model = kwargs.get("model")
        if model is None or self.tokenizer is None:
            return control

        self._last_sample_step = step
        try:
            import torch

            was_training = model.training
            model.eval()
            with self.samples_path.open("a", encoding="utf-8") as handle:
                for prob in self.sample_problems:
                    prompt = format_prompt_for_qwen3(self.tokenizer, prob["question"])
                    inputs = self.tokenizer(prompt, return_tensors="pt").to(model.device)
                    prompt_len = inputs["input_ids"].shape[1]
                    with torch.no_grad():
                        out = model.generate(
                            **inputs,
                            max_new_tokens=self.max_new_tokens,
                            do_sample=False,
                            pad_token_id=self.tokenizer.pad_token_id
                            or self.tokenizer.eos_token_id,
                        )
                    completion = self.tokenizer.decode(
                        out[0, prompt_len:],
                        skip_special_tokens=True,
                    )
                    rewards = compute_all_rewards(completion, prob["ground_truth"])
                    entry = {
                        "step": step,
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "problem_id": prob["problem_id"],
                        "ground_truth": prob["ground_truth"],
                        "completion": completion,
                        "rewards": rewards,
                    }
                    handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
            if was_training:
                model.train()
        except Exception as exc:
            logger.warning("Sample completion logging failed at step %d: %s", step, exc)
        return control


class HFSyncCallback(TrainerCallback):
    """Upload newest checkpoint and run telemetry to immutable HF `runs/<run_id>/`."""

    def __init__(
        self,
        run_dir: str | Path,
        output_dir: str | Path,
        hf_checkpoint_repo: str,
        run_id: str,
        manifest_path: str | Path,
        latest_checkpoint_name: str = "latest_checkpoint",
    ) -> None:
        self.run_dir = Path(run_dir)
        self.output_dir = Path(output_dir)
        self.hf_checkpoint_repo = hf_checkpoint_repo
        self.run_id = run_id
        self.manifest_path = Path(manifest_path)
        self.latest_checkpoint_name = latest_checkpoint_name

    @staticmethod
    def find_latest_checkpoint(output_dir: Path) -> Path | None:
        """Return the highest-step `checkpoint-*` directory under `output_dir`."""
        if not output_dir.exists():
            return None
        ckpts = [p for p in output_dir.glob("checkpoint-*") if p.is_dir()]
        if not ckpts:
            return None

        def _step_num(path: Path) -> int:
            try:
                return int(path.name.split("-")[-1])
            except ValueError:
                return -1

        return max(ckpts, key=_step_num)

    def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        """Back up locally and sync newest checkpoint and telemetry files to Hugging Face Hub."""
        latest_ckpt = self.find_latest_checkpoint(self.output_dir)
        telemetry_files = [
            self.run_dir / "metrics_history.jsonl",
            self.run_dir / "sample_completions.jsonl",
            self.manifest_path,
        ]
        backup_to_kaggle_dir(self.run_id, telemetry_files, checkpoint_dir=latest_ckpt)

        try:
            from huggingface_hub import HfApi

            api = HfApi()
            if latest_ckpt is not None:
                for target in (
                    f"runs/{self.run_id}/latest_checkpoint",
                    self.latest_checkpoint_name,
                ):
                    api.upload_folder(
                        folder_path=str(latest_ckpt),
                        path_in_repo=target,
                        repo_id=self.hf_checkpoint_repo,
                        repo_type="model",
                    )

            for file_path in telemetry_files:
                if file_path.exists():
                    api.upload_file(
                        path_or_fileobj=str(file_path),
                        path_in_repo=f"runs/{self.run_id}/{file_path.name}",
                        repo_id=self.hf_checkpoint_repo,
                        repo_type="model",
                    )
        except Exception as exc:
            logger.warning("HFSyncCallback upload failed: %s", exc)
        return control
