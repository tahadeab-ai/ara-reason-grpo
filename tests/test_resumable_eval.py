"""Unit tests for sharded resumable evaluation and Bootstrap CI summary."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.resumable_eval import (
    evaluate_row_record,
    filter_shard_and_pending,
    load_completed_ids,
    merge_shards_and_summarize,
)


def _make_rows(n: int) -> list[dict[str, str]]:
    return [
        {
            "problem_id": f"pid_{i:03d}",
            "question": f"سؤال رقم {i}",
            "ground_truth": str(i + 10),
        }
        for i in range(n)
    ]


def test_sharding_covers_100_percent_with_zero_overlap() -> None:
    rows = _make_rows(15)
    shard0 = filter_shard_and_pending(rows, shard_id=0, num_shards=2, completed_ids=set())
    shard1 = filter_shard_and_pending(rows, shard_id=1, num_shards=2, completed_ids=set())

    ids0 = {r["problem_id"] for r in shard0}
    ids1 = {r["problem_id"] for r in shard1}
    all_ids = {r["problem_id"] for r in rows}

    assert ids0.isdisjoint(ids1)
    assert ids0 | ids1 == all_ids
    assert len(shard0) + len(shard1) == len(rows)


def test_resume_from_partial_jsonl_skips_completed_without_duplicates(tmp_path: Path) -> None:
    rows = _make_rows(6)
    jsonl_path = tmp_path / "shard0.jsonl"

    # Simulate partial run with first 2 items of shard 0 + a corrupted trailing line
    already_done = [rows[0], rows[2]]
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for row in already_done:
            completion = (
                "<think>نحسب الناتج خطوة بخطوة باللغة العربية الفصحى حتى نصل للحل.</think>"
                f"<answer>{row['ground_truth']}</answer>"
            )
            record = evaluate_row_record(row, completion)
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.write("{corrupted partial line\n")

    completed_ids = load_completed_ids(jsonl_path)
    assert completed_ids == {"pid_000", "pid_002"}

    pending_shard0 = filter_shard_and_pending(
        rows,
        shard_id=0,
        num_shards=2,
        completed_ids=completed_ids,
    )
    assert [r["problem_id"] for r in pending_shard0] == ["pid_004"]


def test_merge_shards_and_summarize_dedupes_and_computes_bootstrap_ci(tmp_path: Path) -> None:
    rows = _make_rows(10)
    shard0_path = tmp_path / "shard_0.jsonl"
    shard1_path = tmp_path / "shard_1.jsonl"

    good_think = "<think>نحل المسألة الحسابية خطوة بخطوة باللغة العربية الفصحى الواضحة.</think>"

    def write_records(path: Path, subset: list[dict[str, str]], correct_fn) -> None:
        with path.open("w", encoding="utf-8") as handle:
            for row in subset:
                ans = row["ground_truth"] if correct_fn(row) else "999999"
                rec = evaluate_row_record(row, f"{good_think}<answer>{ans}</answer>")
                handle.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Even indices in shard 0, odd indices in shard 1, plus an intentional duplicate in shard 1
    write_records(shard0_path, rows[0::2], lambda r: int(r["ground_truth"]) % 2 == 0)
    write_records(shard1_path, rows[1::2] + [rows[0]], lambda r: int(r["ground_truth"]) % 2 == 0)

    summary = merge_shards_and_summarize(
        [str(shard0_path), str(shard1_path)],
        n_bootstrap=500,
        seed=42,
    )
    assert summary["total"] == 10
    assert summary["accuracy"] == pytest.approx(0.5)
    assert summary["format_compliance_rate"] == pytest.approx(1.0)
    assert summary["mean_arabic_score"] == pytest.approx(0.4)
    assert summary["mean_think_chars"] > 0

    ci_low, ci_high = summary["accuracy_ci_95"]
    assert 0.0 <= ci_low <= summary["accuracy"] <= ci_high <= 1.0


def test_is_peft_adapter_dir(tmp_path: Path) -> None:
    from src.resumable_eval import _is_peft_adapter_dir

    assert not _is_peft_adapter_dir(tmp_path)
    (tmp_path / "adapter_config.json").write_text("{}", encoding="utf-8")
    assert _is_peft_adapter_dir(tmp_path)


def test_pure_arabic_think_has_zero_english_leakage(tmp_path: Path) -> None:
    from src.resumable_eval import compute_think_leakage

    pure_arabic = "<think>نجمع العددين ١٢ و ٣٠ لنحصل على ٤٢.</think><answer>42</answer>"
    has_eng, has_cjk = compute_think_leakage(pure_arabic)
    assert has_eng is False
    assert has_cjk is False

    rec = evaluate_row_record(
        {"problem_id": "pid_pure", "question": "سؤال", "ground_truth": "42"},
        pure_arabic,
    )
    assert rec["english_leakage"] is False
    assert rec["cjk_leakage"] is False

    jsonl_path = tmp_path / "pure.jsonl"
    jsonl_path.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
    summary = merge_shards_and_summarize([str(jsonl_path)], n_bootstrap=100, seed=42)
    assert summary["english_leakage_rate"] == 0.0
    assert summary["cjk_leakage_rate"] == 0.0

    mixed_arabic = "<think>First calculate 12 + 30 = 42.</think><answer>42</answer>"
    has_eng_mix, has_cjk_mix = compute_think_leakage(mixed_arabic)
    assert has_eng_mix is True
    assert has_cjk_mix is False
