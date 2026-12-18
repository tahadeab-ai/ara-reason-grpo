"""Security wave 3b tests: temp dir handling and HF revision pinning."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from src.export_gguf import parse_args
from src.hf_config import DEFAULT_HF_REVISION, get_hf_revision
from src.train_grpo import _download_init_adapter, _download_resume_checkpoint


def test_export_gguf_no_hardcoded_tmp_default() -> None:
    args = parse_args(["--checkpoint-repo", "org/ckpt", "--public-repo", "org/pub"])
    assert args.work_dir is None
    assert args.revision == DEFAULT_HF_REVISION


def test_get_hf_revision_fallback_and_override() -> None:
    assert get_hf_revision(None) == DEFAULT_HF_REVISION
    assert get_hf_revision("   ") == DEFAULT_HF_REVISION
    assert get_hf_revision("v1.0.0") == "v1.0.0"


def test_train_grpo_snapshot_download_passes_revision(tmp_path: Path) -> None:
    mock_snapshot = MagicMock()
    with patch.dict("sys.modules", {"huggingface_hub": MagicMock(snapshot_download=mock_snapshot)}):
        _download_resume_checkpoint("org/repo", tmp_path, subdir="ckpt", revision="rev-123")
        mock_snapshot.assert_called_once()
        assert mock_snapshot.call_args.kwargs["revision"] == "rev-123"

    adapter_dir = tmp_path / "sft"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")

    mock_snapshot_init = MagicMock()
    hf_mod = MagicMock(snapshot_download=mock_snapshot_init)
    with patch.dict("sys.modules", {"huggingface_hub": hf_mod}):
        _download_init_adapter("org/repo", "sft", tmp_path, revision="rev-456")
        mock_snapshot_init.assert_called_once()
        assert mock_snapshot_init.call_args.kwargs["revision"] == "rev-456"
