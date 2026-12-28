"""Deterministic, pure-Python reward functions for Arabic math GRPO training."""

from __future__ import annotations

import functools
import math
import re
from collections.abc import Callable, Sequence
from typing import Any

_EASTERN_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
_PERSIAN_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789")

_ARABIC_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_THOUSANDS_SEP_RE = re.compile(r"(?<=\d)[,٬](?=\d)")
_MATH_VAR_RE = re.compile(r"(?:(?<=\d)[A-Za-z](?![A-Za-z])|(?<![A-Za-z])[A-Za-z](?![A-Za-z]))")
_ENGLISH_PROSE_WORD_RE = re.compile(r"[A-Za-z]{3,}")
_ARITH_EQ_RE = re.compile(
    r"(?P<a>[-+]?\d+(?:\.\d+)?)\s*(?P<op>[+\-*/×÷xX])\s*(?P<b>[-+]?\d+(?:\.\d+)?)\s*=\s*(?P<c>[-+]?\d+(?:\.\d+)?)"
)
_ARITH_OP_RE = re.compile(r"\d\s*[+\-*/×÷]\s*\d")
_CJK_CHAR_RE = re.compile(r"[\u4E00-\u9FFF\u3400-\u4DBF\u3040-\u30FF\uAC00-\uD7AF]")
_STRICT_TAGS_RE = re.compile(
    r"^\s*<think>(.*?)</think>\s*<answer>(.*?)</answer>\s*$",
    re.DOTALL,
)
_LOOSE_TAGS_RE = re.compile(
    r"<think>(.*?)</think>\s*<answer>(.*?)</answer>",
    re.DOTALL,
)
_ANSWER_TAG_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
_NUMBER_OR_FRACTION_RE = re.compile(
    r"[-+]?\d+(?:\.\d+)?(?:\s*/\s*[-+]?\d+(?:\.\d+)?)?"
)


def normalize_arabic_digits(text: str) -> str:
    """Convert Eastern Arabic/Persian digits and Arabic decimal/thousands separators."""
    normalized = text.translate(_EASTERN_ARABIC_DIGITS).translate(_PERSIAN_DIGITS)
    normalized = normalized.replace("٫", ".")
    return _THOUSANDS_SEP_RE.sub("", normalized)


def extract_tags(completion: str) -> tuple[str | None, str | None, bool]:
    """Extract `<think>` and `<answer>` blocks and validate strict single-pair formatting."""
    if not isinstance(completion, str):
        return None, None, False

    if (
        completion.count("<think>") != 1
        or completion.count("</think>") != 1
        or completion.count("<answer>") != 1
        or completion.count("</answer>") != 1
    ):
        return None, None, False

    strict_match = _STRICT_TAGS_RE.fullmatch(completion)
    if strict_match is not None:
        return strict_match.group(1).strip(), strict_match.group(2).strip(), True

    loose_match = _LOOSE_TAGS_RE.search(completion)
    if loose_match is not None:
        return loose_match.group(1).strip(), loose_match.group(2).strip(), False

    return None, None, False


def extract_answer_tag(completion: str) -> str | None:
    """Extract a single `<answer>...</answer>` block independently of `<think>`."""
    if not isinstance(completion, str):
        return None
    if completion.count("<answer>") != 1 or completion.count("</answer>") != 1:
        return None
    match = _ANSWER_TAG_RE.search(completion)
    return match.group(1).strip() if match is not None else None


def extract_final_number(answer_text: str) -> float | None:
    """Normalize digits and extract the final integer, decimal, or simple fraction as float."""
    if not answer_text or not isinstance(answer_text, str):
        return None

    normalized = normalize_arabic_digits(answer_text).strip()
    matches = _NUMBER_OR_FRACTION_RE.findall(normalized)
    if not matches:
        return None

    candidate = matches[-1]
    try:
        if "/" in candidate:
            num_str, den_str = candidate.split("/", maxsplit=1)
            numerator = float(num_str.strip())
            denominator = float(den_str.strip())
            if denominator == 0.0:
                return None
            value = numerator / denominator
        else:
            value = float(candidate)
    except ValueError:
        return None

    return value if math.isfinite(value) else None


def _completion_to_str(completion: Any) -> str:
    """Normalize plain-string or TRL chat-message completions to a single string."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list):
        parts = [
            str(msg.get("content", ""))
            for msg in completion
            if isinstance(msg, dict) and "content" in msg
        ]
        return "\n".join(parts)
    return str(completion)


def format_reward(completions: Sequence[Any], **kwargs: Any) -> list[float]:
    """Score `<think>...</think><answer>...</answer>` tag structure (max 0.5)."""
    scores: list[float] = []
    for comp in completions:
        text = _completion_to_str(comp)
        think_text, answer_text, is_strict = extract_tags(text)
        if is_strict:
            scores.append(0.5)
        elif think_text is not None and answer_text is not None:
            scores.append(0.1)
        else:
            scores.append(0.0)
    return scores


def arabic_letter_ratio(text: str | None) -> float:
    """Compute the fraction of alphabetic characters in `text` that are Arabic.

    Single-letter Latin math variables (standing alone or immediately after a digit,
    e.g., `x`, `y`, `2x = 10`) are exempted so algebraic notation is not penalized.
    Multi-letter English words and CJK characters are still counted as non-Arabic.
    """
    if not text:
        return 0.0
    cleaned = _ARABIC_DIACRITICS_RE.sub("", text)
    cleaned = _MATH_VAR_RE.sub("", cleaned)
    letters = [ch for ch in cleaned if ch.isalpha()]
    if not letters:
        return 0.0
    arabic_letters = sum(1 for ch in letters if "\u0600" <= ch <= "\u06FF")
    return arabic_letters / len(letters)


def find_english_prose_words(text: str | None) -> list[str]:
    """Return multi-letter English prose words (`[A-Za-z]{3,}`) found in `text`."""
    if not text:
        return []
    return _ENGLISH_PROSE_WORD_RE.findall(text)


def count_cjk_chars(text: str | None) -> int:
    """Count CJK characters (Han, Hiragana, Katakana, Hangul) in `text`."""
    if not text:
        return 0
    return len(_CJK_CHAR_RE.findall(text))


def is_truncated(completion: str) -> bool:
    """Return True if `<think>` is opened without closing `</think>` or `</answer>` is missing."""
    if not isinstance(completion, str):
        return True
    if "<think>" in completion and "</think>" not in completion:
        return True
    if "</answer>" not in completion:
        return True
    return False


def is_joint_arabic_correct(
    completion: str,
    ground_truth: str,
    min_arabic_purity: float = 0.90,
) -> bool:
    """Return True only if answer matches, strict tags are valid, and Arabic purity >= threshold."""
    if not isinstance(completion, str):
        return False
    think_text, answer_text, is_strict = extract_tags(completion)
    if not is_strict or think_text is None or answer_text is None:
        return False
    pred_val = extract_final_number(answer_text)
    gt_val = extract_final_number(str(ground_truth))
    if pred_val is None or gt_val is None or abs(pred_val - gt_val) > 1e-4:
        return False
    return arabic_letter_ratio(think_text) >= min_arabic_purity


def count_reasoning_stats(think_text: str | None) -> dict[str, int]:
    """Return character count, word count, and line/sentence-based step count for `think_text`."""
    if not think_text:
        return {"chars": 0, "words": 0, "steps": 0}
    chars = len(think_text)
    words = len(think_text.split())
    lines = [line.strip() for line in think_text.splitlines() if line.strip()]
    if len(lines) > 1:
        steps = len(lines)
    else:
        sentences = [s.strip() for s in re.split(r"[.؟!۔\n]+", think_text) if s.strip()]
        steps = len(sentences)
    return {"chars": chars, "words": words, "steps": steps}


def arabic_consistency_reward(
    completions: Sequence[Any],
    weight: float = 0.4,
    **kwargs: Any,
) -> list[float]:
    """Reward Arabic-only alphabetic reasoning inside `<think>` (max `weight`)."""
    scores: list[float] = []
    for comp in completions:
        text = _completion_to_str(comp)
        think_text, _, _ = extract_tags(text)
        if not think_text:
            scores.append(0.0)
            continue

        cleaned = _ARABIC_DIACRITICS_RE.sub("", think_text)
        letters = [ch for ch in cleaned if ch.isalpha()]
        total_letters = len(letters)
        if total_letters == 0:
            scores.append(0.0)
            continue

        arabic_letters = sum(1 for ch in letters if "\u0600" <= ch <= "\u06FF")
        ratio = arabic_letters / total_letters
        length_scale = min(1.0, arabic_letters / 20.0)
        scores.append(float(weight) * ratio * length_scale)
    return scores


def numeric_format_reward(completions: Sequence[Any], **kwargs: Any) -> list[float]:
    """Reward parseable numeric output inside `<answer>` (max 0.4)."""
    scores: list[float] = []
    for comp in completions:
        text = _completion_to_str(comp)
        answer_text = extract_answer_tag(text)
        if answer_text is not None and extract_final_number(answer_text) is not None:
            scores.append(0.4)
        else:
            scores.append(0.0)
    return scores


def correctness_reward(
    completions: Sequence[Any],
    ground_truth: Sequence[Any] | str,
    arabic_gated: bool = False,
    arabic_threshold: float = 0.70,
    **kwargs: Any,
) -> list[float]:
    """Reward exact numeric match against normalized ground truth (max 2.0).

    When `arabic_gated=True`, full 2.0 is awarded only if Arabic letter ratio
    inside `<think>` is >= `arabic_threshold`; otherwise a partial 0.8 is given.
    """
    if isinstance(ground_truth, str) or not isinstance(ground_truth, Sequence):
        gt_list = [ground_truth] * len(completions)
    else:
        gt_list = list(ground_truth)

    scores: list[float] = []
    for comp, gt in zip(completions, gt_list, strict=True):
        text = _completion_to_str(comp)
        answer_text = extract_answer_tag(text)
        pred_val = extract_final_number(answer_text) if answer_text is not None else None
        gt_val = extract_final_number(str(gt)) if gt is not None else None
        if pred_val is not None and gt_val is not None and abs(pred_val - gt_val) <= 1e-4:
            if arabic_gated:
                think_text, _, _ = extract_tags(text)
                ratio = arabic_letter_ratio(think_text)
                scores.append(2.0 if ratio >= arabic_threshold else 0.8)
            else:
                scores.append(2.0)
        else:
            scores.append(0.0)
    return scores


def repetition_penalty_reward(completions: Sequence[Any], **kwargs: Any) -> list[float]:
    """Penalize degenerate 4-gram repetition loops inside `<think>` (down to -0.5)."""
    scores: list[float] = []
    for comp in completions:
        text = _completion_to_str(comp)
        think_text, _, _ = extract_tags(text)
        if not think_text:
            scores.append(0.0)
            continue

        tokens = think_text.split()
        if len(tokens) < 4:
            scores.append(0.0)
            continue

        ngrams = [tuple(tokens[i : i + 4]) for i in range(len(tokens) - 3)]
        total_ngrams = len(ngrams)
        unique_ngrams = len(set(ngrams))
        repeated_ratio = (total_ngrams - unique_ngrams) / total_ngrams

        if repeated_ratio <= 0.25:
            scores.append(0.0)
        else:
            penalty = -0.5 * (repeated_ratio - 0.25) / 0.75
            scores.append(max(-0.5, penalty))
    return scores


def _eval_simple_op(a: float, op: str, b: float) -> float | None:
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op in ("*", "×", "x", "X"):
        return a * b
    if op in ("/", "÷"):
        if b == 0.0:
            return None
        return a / b
    return None


def correctness_v2(
    completions: Sequence[Any],
    ground_truth: Sequence[Any] | str,
    **kwargs: Any,
) -> list[float]:
    """Reward v2 exact numeric match against normalized ground truth (3.0 or 0.0)."""
    if isinstance(ground_truth, str) or not isinstance(ground_truth, Sequence):
        gt_list = [ground_truth] * len(completions)
    else:
        gt_list = list(ground_truth)

    scores: list[float] = []
    for comp, gt in zip(completions, gt_list, strict=True):
        text = _completion_to_str(comp)
        answer_text = extract_answer_tag(text)
        pred_val = extract_final_number(answer_text) if answer_text is not None else None
        gt_val = extract_final_number(str(gt)) if gt is not None else None
        if pred_val is not None and gt_val is not None and abs(pred_val - gt_val) <= 1e-4:
            scores.append(3.0)
        else:
            scores.append(0.0)
    return scores


def arabic_quality_v2(completions: Sequence[Any], **kwargs: Any) -> list[float]:
    """Reward v2 Arabic purity with math-variable exemption and English prose penalty (max 0.60)."""
    scores: list[float] = []
    for comp in completions:
        text = _completion_to_str(comp)
        think_text, _, _ = extract_tags(text)
        if not think_text:
            scores.append(0.0)
            continue
        if count_cjk_chars(think_text) > 0:
            scores.append(0.0)
            continue
        ratio = arabic_letter_ratio(think_text)
        eng_words = find_english_prose_words(think_text)
        base = 0.60 * ratio
        if eng_words:
            penalty = 0.30 * len(eng_words)
            scores.append(max(0.0, base - penalty))
        else:
            scores.append(base)
    return scores


def format_v2(completions: Sequence[Any], **kwargs: Any) -> list[float]:
    """Reward v2 strict `<think>...</think><answer>...</answer>` format (0.20 or 0.0)."""
    scores: list[float] = []
    for comp in completions:
        text = _completion_to_str(comp)
        _, _, is_strict = extract_tags(text)
        scores.append(0.20 if is_strict else 0.0)
    return scores


def verified_steps_v2(completions: Sequence[Any], **kwargs: Any) -> list[float]:
    """Reward v2 explicit verified arithmetic equations inside `<think>` (max 0.40)."""
    scores: list[float] = []
    for comp in completions:
        text = _completion_to_str(comp)
        think_text, _, _ = extract_tags(text)
        if not think_text:
            scores.append(0.0)
            continue
        normalized = normalize_arabic_digits(think_text)
        verified_count = 0
        for match in _ARITH_EQ_RE.finditer(normalized):
            try:
                a = float(match.group("a"))
                op = match.group("op")
                b = float(match.group("b"))
                c = float(match.group("c"))
            except ValueError:
                continue
            expected = _eval_simple_op(a, op, b)
            if expected is not None and abs(expected - c) <= 1e-4:
                verified_count += 1
        if verified_count >= 1:
            scores.append(0.40)
        elif _ARITH_OP_RE.search(normalized) and "=" not in normalized:
            scores.append(0.15)
        else:
            scores.append(0.0)
    return scores


def repetition_penalty_v2(completions: Sequence[Any], **kwargs: Any) -> list[float]:
    """Reward v2 penalty for degenerate 4-gram repetition loops inside `<think>` (down to -0.15)."""
    scores: list[float] = []
    for comp in completions:
        text = _completion_to_str(comp)
        think_text, _, _ = extract_tags(text)
        if not think_text:
            scores.append(0.0)
            continue
        tokens = think_text.split()
        if len(tokens) < 4:
            scores.append(0.0)
            continue
        ngrams = [tuple(tokens[i : i + 4]) for i in range(len(tokens) - 3)]
        total_ngrams = len(ngrams)
        unique_ngrams = len(set(ngrams))
        repeated_ratio = (total_ngrams - unique_ngrams) / total_ngrams
        if repeated_ratio <= 0.25:
            scores.append(0.0)
        else:
            penalty = -0.15 * (repeated_ratio - 0.25) / 0.75
            scores.append(max(-0.15, penalty))
    return scores


def truncation_penalty_v2(completions: Sequence[Any], **kwargs: Any) -> list[float]:
    """Reward v2 penalty if completion is truncated without closing `</answer>` (-0.25 or 0.0)."""
    return [-0.25 if is_truncated(_completion_to_str(comp)) else 0.0 for comp in completions]


def build_reward_funcs(
    arabic_gated_correctness: bool = False,
    arabic_consistency_weight: float = 0.4,
    arabic_threshold: float = 0.70,
    reward_version: str = "v1",
) -> list[Callable[..., list[float]]]:
    """Build the ordered list of reward callables for GRPOTrainer with preserved names."""
    if reward_version == "v2":
        return [
            correctness_v2,
            arabic_quality_v2,
            format_v2,
            verified_steps_v2,
            repetition_penalty_v2,
            truncation_penalty_v2,
        ]

    @functools.wraps(arabic_consistency_reward)
    def _arabic_consistency(completions: Sequence[Any], **kwargs: Any) -> list[float]:
        return arabic_consistency_reward(
            completions,
            weight=arabic_consistency_weight,
            **kwargs,
        )

    @functools.wraps(correctness_reward)
    def _correctness(
        completions: Sequence[Any],
        ground_truth: Sequence[Any] | str,
        **kwargs: Any,
    ) -> list[float]:
        return correctness_reward(
            completions,
            ground_truth=ground_truth,
            arabic_gated=arabic_gated_correctness,
            arabic_threshold=arabic_threshold,
            **kwargs,
        )

    return [
        format_reward,
        _arabic_consistency,
        numeric_format_reward,
        _correctness,
        repetition_penalty_reward,
    ]


def compute_all_rewards(
    completion: str,
    ground_truth: str,
    arabic_gated_correctness: bool = False,
    arabic_consistency_weight: float = 0.4,
    reward_version: str = "v1",
) -> dict[str, float]:
    """Compute all reward components and their sum for a single completion."""
    if reward_version == "v2":
        corr = correctness_v2([completion], [ground_truth])[0]
        ara = arabic_quality_v2([completion])[0]
        fmt = format_v2([completion])[0]
        ver = verified_steps_v2([completion])[0]
        rep = repetition_penalty_v2([completion])[0]
        trunc = truncation_penalty_v2([completion])[0]
        return {
            "correctness_v2": corr,
            "arabic_quality_v2": ara,
            "format_v2": fmt,
            "verified_steps_v2": ver,
            "repetition_penalty_v2": rep,
            "truncation_penalty_v2": trunc,
            "total": corr + ara + fmt + ver + rep + trunc,
        }

    fmt = format_reward([completion])[0]
    ara = arabic_consistency_reward([completion], weight=arabic_consistency_weight)[0]
    num = numeric_format_reward([completion])[0]
    corr = correctness_reward(
        [completion],
        [ground_truth],
        arabic_gated=arabic_gated_correctness,
    )[0]
    rep = repetition_penalty_reward([completion])[0]
    return {
        "format": fmt,
        "arabic_consistency": ara,
        "numeric_format": num,
        "correctness": corr,
        "repetition_penalty": rep,
        "total": fmt + ara + num + corr + rep,
    }
