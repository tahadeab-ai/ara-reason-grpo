"""Centralized Hugging Face revision pinning configuration."""

from __future__ import annotations

import os

DEFAULT_HF_REVISION: str = os.environ.get("HF_REVISION", "main")
DEFAULT_HF_DATASET_REVISION: str = os.environ.get("HF_DATASET_REVISION", DEFAULT_HF_REVISION)


def get_hf_revision(revision: str | None = None) -> str:
    """Return an explicit Hugging Face revision, falling back to DEFAULT_HF_REVISION."""
    if revision is not None and revision.strip():
        return revision.strip()
    return DEFAULT_HF_REVISION
