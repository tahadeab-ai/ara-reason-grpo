"""Unit tests for src/build_report.py."""

from __future__ import annotations

import json
from pathlib import Path

from src.build_report import build_report, parse_args
from src.resumable_eval import evaluate_row_record


def test_build_report_local_end_to_end(tmp_path: Path) -> None:
    local_dir = tmp_path / "inputs"
    local_dir.mkdir()

    # Write synthetic training metrics
    metrics_rows = [
        {
            "step": i,
            "dead_group_ratio": 0.25 if i < 5 else 0.0,
            "reward_means": {
                "rewards/format_reward/mean": 0.1 * min(i, 5),
                "rewards/arabic_consistency_reward/mean": 0.05 * min(i, 5),
                "rewards/correctness_reward/mean": 0.4 * min(i, 5),
            },
        }
        for i in range(1, 11)
    ]
    (local_dir / "metrics_history.jsonl").write_text(
        "\n".join(json.dumps(r) for r in metrics_rows) + "\n",
        encoding="utf-8",
    )

    # Write synthetic baseline and grpo eval JSONLs (12 rows: 10 improvements + 2 failures)
    base_records = []
    grpo_records = []
    for idx in range(12):
        row = {
            "problem_id": f"pid_{idx:03d}",
            "question": f"ما ناتج {idx} + 1؟",
            "ground_truth": str(idx + 1),
        }
        base_records.append(evaluate_row_record(row, f"Okay, {idx} + 1 = 999"))
        if idx < 10:
            comp = (
                "<think>نحسب الناتج باللغة العربية الفصحى خطوة بخطوة.</think>"
                f"<answer>{idx + 1}</answer>"
            )
        else:
            comp = "<think>نحسب الناتج باللغة العربية.</think><answer>999</answer>"
        grpo_records.append(evaluate_row_record(row, comp))

    (local_dir / "eval_baseline.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in base_records) + "\n",
        encoding="utf-8",
    )
    (local_dir / "eval_grpo.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in grpo_records) + "\n",
        encoding="utf-8",
    )

    assets_dir = tmp_path / "assets"
    card_out = tmp_path / "HF_MODEL_CARD.md"
    summary_out = tmp_path / "report_summary.json"
    args = parse_args(
        [
            "--local-dir",
            str(local_dir),
            "--template-path",
            "docs/MODEL_CARD_TEMPLATE.md",
            "--model-card-out",
            str(card_out),
            "--assets-dir",
            str(assets_dir),
            "--summary-out",
            str(summary_out),
        ]
    )
    report = build_report(args)

    assert (assets_dir / "reward_curves.png").exists()
    assert (assets_dir / "baseline_vs_grpo.png").exists()
    assert card_out.exists()
    assert summary_out.exists()
    assert report["num_training_steps"] == 10
    assert report["num_improvements_sampled"] == 8
    assert report["num_failures_sampled"] == 2
    assert report["deltas"]["accuracy_pp"] > 80.0
    assert report["grpo"]["english_leakage_rate"] == 0.0
    assert report["grpo"]["cjk_leakage_rate"] == 0.0
    card_text = card_out.read_text(encoding="utf-8")
    assert "base_model: unsloth/Qwen3-1.7B" in card_text
    assert "license: apache-2.0" in card_text
    assert "{{" not in card_text
