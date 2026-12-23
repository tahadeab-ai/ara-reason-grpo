"""Dataset v2 generation and verification utilities."""

from src.data.build_dataset_v2 import (
    QRT_ARABIC_SYSTEM_PROMPT,
    classify_cot_bucket,
    deduplicate_examples,
    verify_teacher_trace,
)

__all__ = [
    "QRT_ARABIC_SYSTEM_PROMPT",
    "classify_cot_bucket",
    "deduplicate_examples",
    "verify_teacher_trace",
]
