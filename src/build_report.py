"""Automated evaluation reporting, chart generation, and HF Model Card builder."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.resumable_eval import merge_shards_and_summarize  # noqa: E402

_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
_ENG_RE = re.compile(r"[A-Za-z]{3,}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for report generation."""
    parser = argparse.ArgumentParser(description="Build GRPO evaluation report and charts")
    parser.add_argument(
        "--hf-repo",
        default="tahadhiab/ara-reason-grpo-checkpoints",
        help="HF checkpoint repo containing runs/ and eval_* folders",
    )
    parser.add_argument(
        "--local-dir",
        default=None,
        help="Local directory with metrics_history*.jsonl and eval_*.jsonl",
    )
    parser.add_argument(
        "--template-path",
        default="docs/MODEL_CARD_TEMPLATE.md",
        help="Path to Model Card template markdown",
    )
    parser.add_argument(
        "--model-card-out",
        default="outputs/HF_MODEL_CARD.md",
        help="Output path for rendered HF Model Card",
    )
    parser.add_argument(
        "--assets-dir",
        default="docs/assets",
        help="Output directory for PNG charts",
    )
    parser.add_argument(
        "--summary-out",
        default="outputs/report_summary.json",
        help="Output JSON path for paired evaluation summary",
    )
    parser.add_argument("--seed", type=int, default=42, help="Bootstrap random seed")
    return parser.parse_args(argv)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def load_training_metrics_from_hf(hf_repo: str) -> list[dict[str, Any]]:
    """Discover and load all immutable `runs/grpo_full_batch_*/metrics_history.jsonl` files."""
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    files = api.list_repo_files(hf_repo, repo_type="model")
    pattern = re.compile(r"^runs/grpo_full_batch_(\d+)/metrics_history\.jsonl$")
    matched: list[tuple[int, str]] = []
    for fname in files:
        m = pattern.match(fname)
        if m:
            matched.append((int(m.group(1)), fname))
    matched.sort(key=lambda x: x[0])

    by_step: dict[int, dict[str, Any]] = {}
    for _, fname in matched:
        local = Path(hf_hub_download(hf_repo, fname, repo_type="model", force_download=True))
        for row in _read_jsonl(local):
            if row.get("dead_group_ratio") is None:
                continue
            step = int(row["step"])
            by_step[step] = row
    return [by_step[s] for s in sorted(by_step)]


def load_eval_records_from_hf(hf_repo: str, run_dir: str) -> Path:
    """Download `eval_*/merged.jsonl` from HF Hub and return its local cached path."""
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            hf_repo,
            f"{run_dir}/merged.jsonl",
            repo_type="model",
            force_download=True,
        )
    )


def compute_extended_metrics(jsonl_path: Path, seed: int = 42) -> dict[str, Any]:
    """Compute core Bootstrap CI metrics plus English/CJK leakage rates."""
    base = merge_shards_and_summarize([str(jsonl_path)], n_bootstrap=1000, seed=seed)
    rows = _read_jsonl(jsonl_path)
    total = len(rows)
    if total == 0:
        base["english_leakage_rate"] = 0.0
        base["cjk_leakage_rate"] = 0.0
        return base

    eng_cnt = sum(1 for r in rows if _ENG_RE.search(str(r.get("completion", ""))))
    cjk_cnt = sum(1 for r in rows if _CJK_RE.search(str(r.get("completion", ""))))
    base["english_leakage_rate"] = eng_cnt / total
    base["cjk_leakage_rate"] = cjk_cnt / total
    return base


def compute_paired_deltas(
    baseline: dict[str, Any],
    grpo: dict[str, Any],
) -> dict[str, float]:
    """Compute signed before/after deltas (GRPO - Baseline) for all key metrics."""
    return {
        "accuracy_pp": (grpo["accuracy"] - baseline["accuracy"]) * 100.0,
        "format_compliance_pp": (
            grpo["format_compliance_rate"] - baseline["format_compliance_rate"]
        )
        * 100.0,
        "mean_arabic_score": grpo["mean_arabic_score"] - baseline["mean_arabic_score"],
        "english_leakage_pp": (
            grpo["english_leakage_rate"] - baseline["english_leakage_rate"]
        )
        * 100.0,
        "cjk_leakage_pp": (grpo["cjk_leakage_rate"] - baseline["cjk_leakage_rate"]) * 100.0,
        "mean_think_chars": grpo["mean_think_chars"] - baseline["mean_think_chars"],
    }


def _rolling_mean(values: list[float], window: int = 20) -> list[float]:
    out: list[float] = []
    for idx in range(len(values)):
        start = max(0, idx - window + 1)
        chunk = values[start : idx + 1]
        out.append(sum(chunk) / len(chunk))
    return out


def plot_reward_curves(metrics: list[dict[str, Any]], out_path: Path) -> None:
    """Generate `reward_curves.png` across all training steps."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    steps = [int(m["step"]) for m in metrics]
    fmt = [float(m["reward_means"].get("rewards/format_reward/mean", 0.0)) for m in metrics]
    ara = [
        float(m["reward_means"].get("rewards/arabic_consistency_reward/mean", 0.0))
        for m in metrics
    ]
    corr = [
        float(m["reward_means"].get("rewards/correctness_reward/mean", 0.0)) for m in metrics
    ]
    dead = [float(m.get("dead_group_ratio", 0.0)) for m in metrics]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=180)
    axes[0].plot(steps, _rolling_mean(corr), label="Correctness (rolling-20)", color="#1f77b4")
    axes[0].plot(steps, _rolling_mean(fmt), label="Format (rolling-20)", color="#2ca02c")
    axes[0].plot(
        steps, _rolling_mean(ara), label="Arabic Consistency (rolling-20)", color="#ff7f0e"
    )
    axes[0].set_title("GRPO Reward Components (Steps 1-1000)")
    axes[0].set_xlabel("Training Step")
    axes[0].set_ylabel("Mean Reward")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].plot(steps, _rolling_mean(dead), label="Dead Group Ratio (rolling-20)", color="#d62728")
    axes[1].axhline(0.70, linestyle="--", color="gray", linewidth=1, label="Gate Threshold (0.70)")
    axes[1].set_title("Zero-Std Group Ratio")
    axes[1].set_xlabel("Training Step")
    axes[1].set_ylabel("Fraction")
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_baseline_vs_grpo(
    baseline: dict[str, Any],
    grpo: dict[str, Any],
    out_path: Path,
) -> None:
    """Generate `baseline_vs_grpo.png` with 95% Bootstrap CI error bars on Accuracy."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    labels = ["Accuracy (%)", "Format Compliance (%)", "Arabic Score (x100)"]
    base_vals = [
        baseline["accuracy"] * 100.0,
        baseline["format_compliance_rate"] * 100.0,
        baseline["mean_arabic_score"] * 100.0,
    ]
    grpo_vals = [
        grpo["accuracy"] * 100.0,
        grpo["format_compliance_rate"] * 100.0,
        grpo["mean_arabic_score"] * 100.0,
    ]

    base_ci = baseline["accuracy_ci_95"]
    grpo_ci = grpo["accuracy_ci_95"]
    base_err = [
        [max(0.0, (baseline["accuracy"] - base_ci[0]) * 100.0), 0.0, 0.0],
        [max(0.0, (base_ci[1] - baseline["accuracy"]) * 100.0), 0.0, 0.0],
    ]
    grpo_err = [
        [max(0.0, (grpo["accuracy"] - grpo_ci[0]) * 100.0), 0.0, 0.0],
        [max(0.0, (grpo_ci[1] - grpo["accuracy"]) * 100.0), 0.0, 0.0],
    ]

    x = list(range(len(labels)))
    width = 0.34
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=180)
    b1 = ax.bar(
        [i - width / 2 for i in x],
        base_vals,
        width,
        yerr=base_err,
        capsize=4,
        label="Baseline (Qwen3-1.7B)",
        color="#7f8c8d",
    )
    b2 = ax.bar(
        [i + width / 2 for i in x],
        grpo_vals,
        width,
        yerr=grpo_err,
        capsize=4,
        label="GRPO (step 1000)",
        color="#1b7f5c",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Score (%)")
    ax.set_title("Baseline vs GRPO on Arabic-gsm8k_verified (95% Bootstrap CI)")
    ax.set_ylim(0, max(max(base_vals), max(grpo_vals), 10) * 1.2)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def extract_qualitative_examples(
    baseline_rows: list[dict[str, Any]],
    grpo_rows: list[dict[str, Any]],
    num_improvements: int = 8,
    num_failures: int = 2,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Select paired improvements (Baseline wrong -> GRPO right) and honest failure cases."""
    base_by_id = {r["problem_id"]: r for r in baseline_rows}
    improvements: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    for gr in grpo_rows:
        pid = gr["problem_id"]
        br = base_by_id.get(pid)
        if br is None:
            continue
        pair = {"problem_id": pid, "baseline": br, "grpo": gr}
        if not br.get("correct") and gr.get("correct"):
            improvements.append(pair)
        elif not gr.get("correct"):
            failures.append(pair)

    improvements.sort(
        key=lambda p: (
            bool(p["grpo"].get("format_valid")),
            float(p["grpo"].get("arabic_score", 0.0)),
        ),
        reverse=True,
    )
    failures.sort(
        key=lambda p: bool(p["baseline"].get("correct")),
        reverse=True,
    )
    return improvements[:num_improvements], failures[:num_failures]


def _format_examples_markdown(
    improvements: list[dict[str, Any]],
    failures: list[dict[str, Any]],
) -> str:
    blocks: list[str] = []
    for idx, pair in enumerate(improvements, start=1):
        br = pair["baseline"]
        gr = pair["grpo"]
        blocks.append(
            f"### Improvement {idx} (`{pair['problem_id']}`)\n"
            f"- **Question**: {gr['question']}\n"
            f"- **Ground Truth**: `{gr['ground_truth']}` | "
            f"**Baseline Answer**: `{br.get('extracted_answer')}` | "
            f"**GRPO Answer**: `{gr.get('extracted_answer')}`\n"
            f"- **GRPO Completion**:\n```text\n{gr['completion'][:500]}\n```\n"
        )
    for idx, pair in enumerate(failures, start=1):
        br = pair["baseline"]
        gr = pair["grpo"]
        blocks.append(
            f"### Failure Case {idx} (`{pair['problem_id']}`)\n"
            f"- **Question**: {gr['question']}\n"
            f"- **Ground Truth**: `{gr['ground_truth']}` | "
            f"**Baseline Answer**: `{br.get('extracted_answer')}` | "
            f"**GRPO Answer**: `{gr.get('extracted_answer')}`\n"
            f"- **GRPO Completion**:\n```text\n{gr['completion'][:500]}\n```\n"
        )
    return "\n".join(blocks)


def render_model_card(
    template_text: str,
    baseline: dict[str, Any],
    grpo: dict[str, Any],
    deltas: dict[str, float],
    examples_md: str,
) -> str:
    """Populate `MODEL_CARD_TEMPLATE.md` placeholders with verified metrics."""
    b_ci = baseline["accuracy_ci_95"]
    g_ci = grpo["accuracy_ci_95"]
    replacements = {
        "{{TOTAL_TEST}}": str(grpo["total"]),
        "{{GRPO_ACCURACY_PCT}}": f"{grpo['accuracy'] * 100.0:.2f}",
        "{{BASE_ACC}}": f"{baseline['accuracy'] * 100.0:.2f}%",
        "{{BASE_CI}}": f"[{b_ci[0] * 100.0:.2f}%, {b_ci[1] * 100.0:.2f}%]",
        "{{GRPO_ACC}}": f"{grpo['accuracy'] * 100.0:.2f}%",
        "{{GRPO_CI}}": f"[{g_ci[0] * 100.0:.2f}%, {g_ci[1] * 100.0:.2f}%]",
        "{{DELTA_ACC}}": f"{deltas['accuracy_pp']:+.2f} pp",
        "{{BASE_FMT}}": f"{baseline['format_compliance_rate'] * 100.0:.2f}%",
        "{{GRPO_FMT}}": f"{grpo['format_compliance_rate'] * 100.0:.2f}%",
        "{{DELTA_FMT}}": f"{deltas['format_compliance_pp']:+.2f} pp",
        "{{BASE_ARA}}": f"{baseline['mean_arabic_score']:.4f}",
        "{{GRPO_ARA}}": f"{grpo['mean_arabic_score']:.4f}",
        "{{DELTA_ARA}}": f"{deltas['mean_arabic_score']:+.4f}",
        "{{BASE_ENG}}": f"{baseline['english_leakage_rate'] * 100.0:.2f}%",
        "{{GRPO_ENG}}": f"{grpo['english_leakage_rate'] * 100.0:.2f}%",
        "{{DELTA_ENG}}": f"{deltas['english_leakage_pp']:+.2f} pp",
        "{{BASE_CJK}}": f"{baseline['cjk_leakage_rate'] * 100.0:.2f}%",
        "{{GRPO_CJK}}": f"{grpo['cjk_leakage_rate'] * 100.0:.2f}%",
        "{{DELTA_CJK}}": f"{deltas['cjk_leakage_pp']:+.2f} pp",
        "{{BASE_THINK}}": f"{baseline['mean_think_chars']:.1f}",
        "{{GRPO_THINK}}": f"{grpo['mean_think_chars']:.1f}",
        "{{DELTA_THINK}}": f"{deltas['mean_think_chars']:+.1f}",
        "{{QUALITATIVE_EXAMPLES}}": examples_md,
    }
    rendered = template_text
    for key, val in replacements.items():
        rendered = rendered.replace(key, val)
    return rendered


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    """Run full report generation and return structured summary dictionary."""
    if args.local_dir:
        local_root = Path(args.local_dir)
        metrics: list[dict[str, Any]] = []
        for p in sorted(local_root.glob("metrics_history*.jsonl")):
            metrics.extend(
                [r for r in _read_jsonl(p) if r.get("dead_group_ratio") is not None]
            )
        base_jsonl = local_root / "eval_baseline.jsonl"
        grpo_jsonl = local_root / "eval_grpo.jsonl"
    else:
        metrics = load_training_metrics_from_hf(args.hf_repo)
        base_jsonl = load_eval_records_from_hf(args.hf_repo, "eval_baseline")
        grpo_jsonl = load_eval_records_from_hf(args.hf_repo, "eval_grpo")

    baseline_summary = compute_extended_metrics(base_jsonl, seed=args.seed)
    grpo_summary = compute_extended_metrics(grpo_jsonl, seed=args.seed)
    deltas = compute_paired_deltas(baseline_summary, grpo_summary)

    assets_dir = Path(args.assets_dir)
    if metrics:
        plot_reward_curves(metrics, assets_dir / "reward_curves.png")
    plot_baseline_vs_grpo(baseline_summary, grpo_summary, assets_dir / "baseline_vs_grpo.png")

    improvements, failures = extract_qualitative_examples(
        _read_jsonl(base_jsonl),
        _read_jsonl(grpo_jsonl),
    )
    examples_md = _format_examples_markdown(improvements, failures)

    template_text = Path(args.template_path).read_text(encoding="utf-8")
    card_md = render_model_card(
        template_text,
        baseline_summary,
        grpo_summary,
        deltas,
        examples_md,
    )
    card_out = Path(args.model_card_out)
    card_out.parent.mkdir(parents=True, exist_ok=True)
    card_out.write_text(card_md, encoding="utf-8")

    report = {
        "baseline": baseline_summary,
        "grpo": grpo_summary,
        "deltas": deltas,
        "num_training_steps": len(metrics),
        "num_improvements_sampled": len(improvements),
        "num_failures_sampled": len(failures),
        "model_card_path": str(card_out),
    }
    summary_out = Path(args.summary_out)
    summary_out.parent.mkdir(parents=True, exist_ok=True)
    summary_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint."""
    args = parse_args(argv)
    report = build_report(args)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
