"""Retroactive v2 metric audit of archived v0.2.0, v1.0.0, and v1.1.0 eval JSONLs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

from src.evaluation.statistics import (
    mcnemar_test,
    paired_bootstrap_ci,
    spearman_length_accuracy,
)
from src.rewards import (
    arabic_letter_ratio,
    count_cjk_chars,
    count_reasoning_stats,
    extract_answer_tag,
    extract_final_number,
    extract_tags,
    find_english_prose_words,
    is_joint_arabic_correct,
    is_truncated,
)

HF_REPO = "tahadhiab/ara-reason-qwen3-1.7b-grpo"
ARCHIVED_FILES = {
    "v0.2.0": "eval_results/eval_baseline.jsonl",
    "v1.0.0": "eval_results/eval_grpo_v1_0.jsonl",
    "v1.1.0": "eval_results/eval_grpo_v1_1.jsonl",
}
REPORT_PATH = Path("experiments/reports/v1_audit_v2_metrics.md")


def _load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _is_correct(row: dict[str, Any]) -> int:
    completion = str(row.get("completion", row.get("response", row.get("output", ""))))
    gt = str(row.get("ground_truth", row.get("target", "")))
    answer_text = extract_answer_tag(completion)
    pred_val = extract_final_number(answer_text) if answer_text is not None else None
    gt_val = extract_final_number(gt)
    if pred_val is not None and gt_val is not None and abs(pred_val - gt_val) <= 1e-4:
        return 1
    return 0


def _evaluate_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        raise ValueError("Empty evaluation JSONL.")

    correct_vec: list[int] = []
    joint_vec: list[int] = []
    strict_fmt_count = 0
    purity_sum = 0.0
    purity_count = 0
    eng_leak_count = 0
    cjk_leak_count = 0
    trunc_count = 0
    word_counts: list[float] = []
    char_counts: list[float] = []
    by_id: dict[str, dict[str, Any]] = {}

    for i, row in enumerate(rows):
        pid = str(row.get("problem_id", i))
        completion = str(row.get("completion", row.get("response", row.get("output", ""))))
        gt = str(row.get("ground_truth", row.get("target", "")))

        corr = _is_correct(row)
        joint = int(is_joint_arabic_correct(completion, gt, min_arabic_purity=0.90))
        think_text, _, is_strict = extract_tags(completion)
        trunc = is_truncated(completion)

        correct_vec.append(corr)
        joint_vec.append(joint)
        strict_fmt_count += int(is_strict)
        trunc_count += int(trunc)

        # Fallback: extract raw text after <think> if unclosed so length stats still work
        stats_text = think_text
        if stats_text is None and "<think>" in completion:
            stats_text = completion.split("<think>", maxsplit=1)[1].split("</think>", maxsplit=1)[0]

        stats = count_reasoning_stats(stats_text)
        word_counts.append(float(stats["words"]))
        char_counts.append(float(stats["chars"]))

        if think_text is not None:
            purity_sum += arabic_letter_ratio(think_text)
            purity_count += 1
            if find_english_prose_words(think_text):
                eng_leak_count += 1
            if count_cjk_chars(think_text) > 0:
                cjk_leak_count += 1

        by_id[pid] = {
            "correct": corr,
            "joint": joint,
            "words": stats["words"],
            "chars": stats["chars"],
        }

    spearman = spearman_length_accuracy(word_counts, correct_vec)
    return {
        "n": n,
        "accuracy": sum(correct_vec) / n,
        "joint_accuracy": sum(joint_vec) / n,
        "format_compliance": strict_fmt_count / n,
        "arabic_purity": (purity_sum / purity_count) if purity_count else 0.0,
        "english_leakage_rate": eng_leak_count / n,
        "cjk_leakage_rate": cjk_leak_count / n,
        "truncation_rate": trunc_count / n,
        "mean_think_words": sum(word_counts) / n,
        "mean_think_chars": sum(char_counts) / n,
        "spearman": spearman,
        "by_id": by_id,
    }


def _pair_metrics(res_a: dict[str, Any], res_b: dict[str, Any]) -> dict[str, Any]:
    common_ids = sorted(set(res_a["by_id"].keys()) & set(res_b["by_id"].keys()))
    y_a = [res_a["by_id"][pid]["correct"] for pid in common_ids]
    y_b = [res_b["by_id"][pid]["correct"] for pid in common_ids]
    boot = paired_bootstrap_ci(y_a, y_b, n_bootstrap=2000, seed=42)
    mcn = mcnemar_test(y_a, y_b)
    return {
        "n_paired": len(common_ids),
        "bootstrap": boot,
        "mcnemar": mcn,
    }


def main() -> None:
    results: dict[str, dict[str, Any]] = {}
    for label, filename in ARCHIVED_FILES.items():
        local_path = hf_hub_download(repo_id=HF_REPO, filename=filename, repo_type="model")
        rows = _load_jsonl(local_path)
        results[label] = _evaluate_rows(rows)
        print(f"Audited {label}: n={results[label]['n']}")

    pairs = [
        ("v1.0.0 vs v0.2.0", "v0.2.0", "v1.0.0"),
        ("v1.1.0 vs v0.2.0", "v0.2.0", "v1.1.0"),
        ("v1.1.0 vs v1.0.0", "v1.0.0", "v1.1.0"),
    ]
    pair_results = {name: _pair_metrics(results[a], results[b]) for name, a, b in pairs}

    lines = [
        "# Retroactive v2 Metric Audit: v0.2.0 / v1.0.0 / v1.1.0",
        "",
        f"Source archive: `{HF_REPO}` (lightweight JSONLs only, 0 GPU hours).",
        "",
        "## 1. Per-Version Metrics (with Math Notation Exemption)",
        "",
        "| Version | N | Greedy Acc | **Joint Arabic-Correct** | Format Compliance "
        "| Arabic Purity | English Leakage | CJK Leakage | Truncation Rate "
        "| Mean Think Words | Mean Think Chars |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label in ("v0.2.0", "v1.0.0", "v1.1.0"):
        r = results[label]
        lines.append(
            f"| {label} | {r['n']} | {r['accuracy']*100:.2f}% | "
            f"**{r['joint_accuracy']*100:.2f}%** | {r['format_compliance']*100:.2f}% | "
            f"{r['arabic_purity']*100:.2f}% | {r['english_leakage_rate']*100:.2f}% | "
            f"{r['cjk_leakage_rate']*100:.2f}% | {r['truncation_rate']*100:.2f}% | "
            f"{r['mean_think_words']:.1f} | {r['mean_think_chars']:.1f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Paired Statistical Comparisons (Greedy Accuracy)",
            "",
            "| Comparison | N Paired | Delta (pp) | Bootstrap 95% CI (pp) | McNemar (b / c) "
            "| Exact p-value |",
            "| :--- | ---: | ---: | :---: | :---: | ---: |",
        ]
    )
    for name, pr in pair_results.items():
        b = pr["bootstrap"]
        m = pr["mcnemar"]
        lines.append(
            f"| {name} | {pr['n_paired']} | {b['delta']*100:+.2f} | "
            f"[{b['ci_low']*100:+.2f}, {b['ci_high']*100:+.2f}] | "
            f"{m['b']} / {m['c']} | {m['p_value']:.4g} |"
        )

    lines.extend(
        [
            "",
            "## 3. Spearman Correlation (`<think>` Word Count vs. Correctness)",
            "",
            "| Version | Spearman `rho` | p-value |",
            "| :--- | ---: | ---: |",
        ]
    )
    for label in ("v0.2.0", "v1.0.0", "v1.1.0"):
        sp = results[label]["spearman"]
        lines.append(f"| {label} | {sp['rho']:+.4f} | {sp['p_value']:.4g} |")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved report to {REPORT_PATH}")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
