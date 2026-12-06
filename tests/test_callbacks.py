"""Unit tests for WallClockGuard, GRPO metrics logging, and run_manifest lifecycle."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.callbacks import GRPOMetricsAndSampleCallback, WallClockGuard, backup_to_kaggle_dir
from src.train_grpo import (
    SimulateFailureCallback,
    _TeeStream,
    create_run_manifest,
    filter_supported_kwargs,
    finalize_run_manifest,
)


def test_wall_clock_guard_triggers_save_and_stop() -> None:
    clock = {"t": 1000.0}
    guard = WallClockGuard(
        max_wall_clock_minutes=50.0,
        save_interval_minutes=15.0,
        time_fn=lambda: clock["t"],
    )

    state = SimpleNamespace(global_step=1)
    control = SimpleNamespace(should_save=False, should_training_stop=False)

    # At +5 min: neither save nor stop
    clock["t"] = 1000.0 + 5 * 60.0
    guard.on_step_end(None, state, control)
    assert control.should_save is False
    assert control.should_training_stop is False
    assert guard.stop_reason is None

    # At +16 min: should_save=True, should_training_stop=False
    clock["t"] = 1000.0 + 16 * 60.0
    guard.on_step_end(None, state, control)
    assert control.should_save is True
    assert control.should_training_stop is False

    # Reset control and advance to +50 min: should_save=True and should_training_stop=True
    control = SimpleNamespace(should_save=False, should_training_stop=False)
    clock["t"] = 1000.0 + 50 * 60.0
    guard.on_step_end(None, state, control)
    assert control.should_save is True
    assert control.should_training_stop is True
    assert guard.stop_reason == "wall_clock_limit"


def test_run_manifest_creation_and_finalization(tmp_path: Path) -> None:
    manifest_path = tmp_path / "run_manifest.json"
    cfg = {
        "model_name": "unsloth/Qwen3-1.7B",
        "dataset_name": "IFM/Arabic-gsm8k_verified",
        "dataset_revision": "abc123",
        "use_vllm": False,
    }
    create_run_manifest(
        manifest_path,
        "20261206T090000Z_deadbeef",
        "configs/grpo_t4_smoke.yaml",
        cfg,
    )

    initial = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert initial["run_id"] == "20261206T090000Z_deadbeef"
    assert initial["step"] == 0
    assert initial["stop_reason"] == "running"
    assert initial["end_time"] is None

    finalize_run_manifest(manifest_path, step=20, stop_reason="wall_clock_limit", nan_steps=1)
    final = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert final["step"] == 20
    assert final["stop_reason"] == "wall_clock_limit"
    assert final["nan_steps"] == 1
    assert final["end_time"] is not None


def test_metrics_callback_logs_jsonl_and_counts_nan(tmp_path: Path) -> None:
    nan_tracker = {"nan_steps": 0}
    cb = GRPOMetricsAndSampleCallback(
        run_dir=tmp_path,
        sample_problems=[],
        tokenizer=None,
        nan_tracker=nan_tracker,
    )
    control = SimpleNamespace(should_save=False, should_training_stop=False)

    cb.on_log(
        None,
        SimpleNamespace(global_step=1),
        control,
        logs={"loss": 0.42, "rewards/correctness_reward": 1.0, "reward_std": 0.5, "kl": 0.0},
    )
    cb.on_log(
        None,
        SimpleNamespace(global_step=2),
        control,
        logs={"loss": float("nan")},
    )

    lines = (tmp_path / "metrics_history.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    rec1 = json.loads(lines[0])
    rec2 = json.loads(lines[1])
    assert rec1["step"] == 1
    assert rec1["loss"] == pytest.approx(0.42)
    assert rec2["nan_steps"] == 1


def test_simulate_failure_callback_raises_at_target_step() -> None:
    cb = SimulateFailureCallback(fail_at_step=3)
    control = SimpleNamespace()
    cb.on_step_end(None, SimpleNamespace(global_step=2), control)
    with pytest.raises(RuntimeError, match="Simulated failure gate test"):
        cb.on_step_end(None, SimpleNamespace(global_step=3), control)


def test_tee_stream_handles_closed_mirror_safely(tmp_path: Path) -> None:
    import io

    primary = io.StringIO()
    log_path = tmp_path / "tee.log"
    mirror = log_path.open("w", encoding="utf-8")
    tee = _TeeStream(primary, mirror)
    tee.write("before close\n")
    tee.flush()
    mirror.close()
    # Must not raise ValueError: I/O operation on closed file
    tee.write("after close\n")
    tee.flush()
    assert "before close" in primary.getvalue()
    assert "after close" in primary.getvalue()
    assert log_path.read_text(encoding="utf-8") == "before close\n"


def test_backup_to_kaggle_dir_copies_files_and_checkpoint(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    ckpt_dir = src_dir / "checkpoint-20"
    ckpt_dir.mkdir(parents=True)
    (ckpt_dir / "trainer_state.json").write_text('{"step": 20}', encoding="utf-8")

    manifest = src_dir / "run_manifest.json"
    manifest.write_text('{"run_id": "r1"}', encoding="utf-8")

    backup_root = tmp_path / "kaggle_backup"
    dest = backup_to_kaggle_dir(
        "r1",
        [manifest, src_dir / "nonexistent.log"],
        checkpoint_dir=ckpt_dir,
        backup_root=backup_root,
    )
    assert dest == backup_root / "r1"
    assert (dest / "run_manifest.json").exists()
    assert (dest / "latest_checkpoint" / "trainer_state.json").exists()


def test_filter_supported_kwargs_drops_unknown_dataclass_and_init_keys() -> None:
    import dataclasses

    @dataclasses.dataclass
    class MockGRPOConfig:
        output_dir: str
        max_completion_length: int = 512
        beta: float = 0.0

    filtered, skipped = filter_supported_kwargs(
        MockGRPOConfig,
        {
            "output_dir": "out",
            "max_prompt_length": 256,
            "max_completion_length": 384,
            "beta": 0.0,
        },
    )
    assert filtered == {"output_dir": "out", "max_completion_length": 384, "beta": 0.0}
    assert skipped == ["max_prompt_length"]
    cfg = MockGRPOConfig(**filtered)
    assert cfg.max_completion_length == 384

    class MockTrainer:
        def __init__(self, model: str, tokenizer: str) -> None:
            self.model = model
            self.tokenizer = tokenizer

    t_filtered, t_skipped = filter_supported_kwargs(
        MockTrainer,
        {"model": "qwen", "tokenizer": "tok", "processing_class": "tok"},
    )
    assert t_filtered == {"model": "qwen", "tokenizer": "tok"}
    assert t_skipped == ["processing_class"]
