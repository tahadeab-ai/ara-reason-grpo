"""Unit tests for src/export_gguf.py CLI and config validation."""

from __future__ import annotations

import pytest

from src.export_gguf import parse_args, validate_export_config


def test_parse_args_defaults_and_validate() -> None:
    args = parse_args([])
    validate_export_config(args)
    assert args.quants == ["q4_k_m", "q8_0"]
    assert args.public_repo == "tahadhiab/ara-reason-qwen3-1.7b-grpo"


def test_validate_export_config_rejects_invalid_quant() -> None:
    args = parse_args(["--quants", "q4_k_m", "bad_quant"])
    with pytest.raises(ValueError, match="Unsupported GGUF quantizations"):
        validate_export_config(args)


def test_validate_export_config_rejects_bad_repo_and_seq_len() -> None:
    bad_repo = parse_args(["--public-repo", "noslash"])
    with pytest.raises(ValueError, match="Invalid --public-repo"):
        validate_export_config(bad_repo)

    bad_seq = parse_args(["--max-seq-length", "64"])
    with pytest.raises(ValueError, match="--max-seq-length"):
        validate_export_config(bad_seq)
