"""Unit tests for data_loader (mocked datasets, no network calls)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.data_loader import (
    ARABIC_SYSTEM_PROMPT,
    compute_problem_hash,
    format_prompt_for_qwen3,
    load_arabic_gsm8k,
    save_eval_manifest,
)


def test_compute_problem_hash_is_deterministic_and_whitespace_normalized() -> None:
    q1 = "اشترى أحمد  3   أقلام\nبسعر 5 ريالات."
    q2 = "  اشترى أحمد 3 أقلام بسعر 5 ريالات.  "
    h1 = compute_problem_hash(q1)
    h2 = compute_problem_hash(q2)
    assert len(h1) == 16
    assert h1 == h2
    assert h1 != compute_problem_hash("مسألة مختلفة تماماً")


def test_load_arabic_gsm8k_detects_train_test_leakage(monkeypatch: pytest.MonkeyPatch) -> None:
    leaked_q = "كم عدد التفاحات في السلة إذا أضفنا 5 إلى 3؟"
    fake_dataset = {
        "train": [
            {"problem": leaked_q, "solution": "3 + 5 = 8 #### 8"},
            {"problem": "سؤال تدريب آخر", "solution": "#### 12"},
        ],
        "test": [
            {"problem": leaked_q, "solution": "#### 8"},
        ],
    }

    monkeypatch.setitem(
        sys.modules,
        "datasets",
        SimpleNamespace(load_dataset=lambda name, revision=None: fake_dataset),
    )

    with pytest.raises(ValueError, match="Train/test leakage detected"):
        load_arabic_gsm8k("mock/dataset", revision="abc123")


def test_load_arabic_gsm8k_disjoint_and_manifest(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    fake_dataset = {
        "train": [
            {"question": f"سؤال تدريب رقم {i}", "answer": f"الحل #### {i + 1}"}
            for i in range(10)
        ],
        "test": [
            {"question": f"سؤال اختبار رقم {i}", "answer": f"#### {i * 2}"}
            for i in range(7)
        ],
    }

    monkeypatch.setitem(
        sys.modules,
        "datasets",
        SimpleNamespace(load_dataset=lambda name, revision=None: fake_dataset),
    )

    splits = load_arabic_gsm8k(
        "mock/dataset",
        revision="rev-001",
        max_train_samples=4,
        seed=42,
    )
    assert len(splits["train"]) == 4
    assert len(splits["test"]) == 7
    assert len(splits["sample_problems"]) == 5

    train_ids = {r["problem_id"] for r in splits["train"]}
    test_ids = {r["problem_id"] for r in splits["test"]}
    assert train_ids.isdisjoint(test_ids)

    manifest_path = tmp_path / "manifest.json"
    save_eval_manifest(splits["test"], str(manifest_path), "mock/dataset", "rev-001")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["dataset_name"] == "mock/dataset"
    assert manifest["revision"] == "rev-001"
    assert manifest["count"] == 7
    assert manifest["problem_ids"] == [r["problem_id"] for r in splits["test"]]


def test_format_prompt_for_qwen3_handles_enable_thinking() -> None:
    class MockQwen3Tokenizer:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            tokenize: bool = False,
            add_generation_prompt: bool = True,
            enable_thinking: bool = True,
        ) -> str:
            self.calls.append(
                {
                    "messages": messages,
                    "tokenize": tokenize,
                    "add_generation_prompt": add_generation_prompt,
                    "enable_thinking": enable_thinking,
                }
            )
            suffix = "" if enable_thinking else "<think>\n\n</think>\n\n"
            return f"<|system|>{messages[0]['content']}<|user|>{messages[1]['content']}{suffix}"

    tok = MockQwen3Tokenizer()
    prompt = format_prompt_for_qwen3(tok, "ما ناتج 2 + 2؟")
    assert tok.calls[0]["enable_thinking"] is True
    assert tok.calls[0]["messages"][0]["content"] == ARABIC_SYSTEM_PROMPT
    assert "<think>\n\n</think>" not in prompt
    assert not prompt.rstrip().endswith("<think>")


def test_format_prompt_for_qwen3_fallback_without_enable_thinking_kwarg() -> None:
    class LegacyTokenizer:
        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            tokenize: bool = False,
            add_generation_prompt: bool = True,
        ) -> str:
            return f"SYS:{messages[0]['content']}|USR:{messages[1]['content']}|<think>"

    prompt = format_prompt_for_qwen3(LegacyTokenizer(), "سؤال")
    assert not prompt.rstrip().endswith("<think>")


def test_load_arabic_gsm8k_supports_main_train_and_main_test_splits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_dataset = {
        "main_train": [{"question": f"تدريب {i}", "answer": f"#### {i}"} for i in range(3)],
        "main_test": [{"question": f"اختبار {i}", "answer": f"#### {i + 10}"} for i in range(6)],
    }
    monkeypatch.setitem(
        sys.modules,
        "datasets",
        SimpleNamespace(load_dataset=lambda name, revision=None: fake_dataset),
    )
    splits = load_arabic_gsm8k("IFM/Arabic-gsm8k_verified", revision="rev-main")
    assert len(splits["train"]) == 3
    assert len(splits["test"]) == 6
    assert len(splits["sample_problems"]) == 5
