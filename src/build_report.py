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
from src.rewards import arabic_letter_ratio, extract_tags  # noqa: E402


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
    parser.add_argument(
        "--run-prefix",
        default="grpo_full_batch_",
        help="HF runs/ prefix for training metrics (e.g. grpo_v1_1_batch_)",
    )
    return parser.parse_args(argv)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def load_training_metrics_from_hf(
    hf_repo: str,
    run_prefix: str = "grpo_full_batch_",
) -> list[dict[str, Any]]:
    """Discover and load all immutable `runs/<run_prefix>*/metrics_history.jsonl` files."""
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    files = api.list_repo_files(hf_repo, repo_type="model")
    pattern = re.compile(rf"^runs/{re.escape(run_prefix)}(\d+)/metrics_history\.jsonl$")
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
    """Compute core Bootstrap CI metrics plus Arabic Purity % and leakage rates inside `<think>`."""
    summary = merge_shards_and_summarize([str(jsonl_path)], n_bootstrap=1000, seed=seed)
    rows = _read_jsonl(jsonl_path)
    if not rows:
        summary["arabic_purity_pct"] = 0.0
        return summary
    purities = [
        arabic_letter_ratio(extract_tags(str(r.get("completion", "")))[0]) * 100.0
        for r in rows
    ]
    summary["arabic_purity_pct"] = sum(purities) / len(purities)
    return summary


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


def plot_ablation_3way(
    baseline: dict[str, Any],
    v1_0: dict[str, Any],
    v1_1: dict[str, Any],
    out_path: Path,
) -> None:
    """Generate `ablation_3way.png` comparing Baseline v0.2.0, GRPO v1.0.0, and SFT+GRPO v1.1.0."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    labels = ["Accuracy (%)", "Format (%)", "Arabic Purity (%)", "English Leak (%)"]
    series = [
        (
            "Baseline v0.2.0",
            "#7f8c8d",
            [
                baseline["accuracy"] * 100.0,
                baseline["format_compliance_rate"] * 100.0,
                baseline.get("arabic_purity_pct", 0.0),
                baseline["english_leakage_rate"] * 100.0,
            ],
        ),
        (
            "GRPO-Only v1.0.0",
            "#2980b9",
            [
                v1_0["accuracy"] * 100.0,
                v1_0["format_compliance_rate"] * 100.0,
                v1_0.get("arabic_purity_pct", 0.0),
                v1_0["english_leakage_rate"] * 100.0,
            ],
        ),
        (
            "SFT+Arabic-GRPO v1.1.0",
            "#1b7f5c",
            [
                v1_1["accuracy"] * 100.0,
                v1_1["format_compliance_rate"] * 100.0,
                v1_1.get("arabic_purity_pct", 0.0),
                v1_1["english_leakage_rate"] * 100.0,
            ],
        ),
    ]

    x = list(range(len(labels)))
    width = 0.25
    fig, ax = plt.subplots(figsize=(9.5, 5.0), dpi=180)
    for idx, (name, color, vals) in enumerate(series):
        offset = (idx - 1) * width
        bars = ax.bar([i + offset for i in x], vals, width, label=name, color=color)
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("3-Way Ablation on Arabic-gsm8k_verified (N=1,306)")
    ax.set_ylim(0, 115)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def format_ablation_3way_table(
    baseline: dict[str, Any],
    v1_0: dict[str, Any],
    v1_1: dict[str, Any],
) -> str:
    """Format a 3-way Markdown comparison table with 95% Bootstrap CIs."""

    def _ci(m: dict[str, Any]) -> str:
        lo, hi = m["accuracy_ci_95"]
        return f"[{lo * 100.0:.2f}%, {hi * 100.0:.2f}%]"

    lines = [
        "| Metric | Baseline (`v0.2.0`) | GRPO-Only (`v1.0.0`) | "
        "SFT+Arabic-GRPO (`v1.1.0`) | Delta (`v1.1` vs `v0.2`) |",
        "| --- | --- | --- | --- | --- |",
        f"| **Accuracy (95% CI)** | {baseline['accuracy']*100:.2f}% {_ci(baseline)} | "
        f"{v1_0['accuracy']*100:.2f}% {_ci(v1_0)} | "
        f"**{v1_1['accuracy']*100:.2f}%** {_ci(v1_1)} | "
        f"**{(v1_1['accuracy']-baseline['accuracy'])*100:+.2f} pp** |",
        f"| **Format Compliance** | {baseline['format_compliance_rate']*100:.2f}% | "
        f"{v1_0['format_compliance_rate']*100:.2f}% | "
        f"**{v1_1['format_compliance_rate']*100:.2f}%** | "
        f"**{(v1_1['format_compliance_rate']-baseline['format_compliance_rate'])*100:+.2f} pp** |",
        f"| **Arabic Purity (`<think>`)** | {baseline.get('arabic_purity_pct', 0.0):.2f}% | "
        f"{v1_0.get('arabic_purity_pct', 0.0):.2f}% | "
        f"**{v1_1.get('arabic_purity_pct', 0.0):.2f}%** | "
        f"**{v1_1.get('arabic_purity_pct', 0.0)-baseline.get('arabic_purity_pct', 0.0):+.2f}"
        " pp** |",
        f"| **English Leakage (`<think>`)** | {baseline['english_leakage_rate']*100:.2f}% | "
        f"{v1_0['english_leakage_rate']*100:.2f}% | "
        f"**{v1_1['english_leakage_rate']*100:.2f}%** | "
        f"**{(v1_1['english_leakage_rate']-baseline['english_leakage_rate'])*100:+.2f} pp** |",
        f"| **CJK Leakage (`<think>`)** | {baseline['cjk_leakage_rate']*100:.2f}% | "
        f"{v1_0['cjk_leakage_rate']*100:.2f}% | "
        f"**{v1_1['cjk_leakage_rate']*100:.2f}%** | "
        f"**{(v1_1['cjk_leakage_rate']-baseline['cjk_leakage_rate'])*100:+.2f} pp** |",
        f"| **Mean `<think>` Length** | {baseline['mean_think_chars']:.1f} chars | "
        f"{v1_0['mean_think_chars']:.1f} chars | "
        f"**{v1_1['mean_think_chars']:.1f} chars** | "
        f"**{v1_1['mean_think_chars']-baseline['mean_think_chars']:+.1f} chars** |",
    ]
    return "\n".join(lines)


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
    v11_jsonl: Path | None = None
    if args.local_dir:
        local_root = Path(args.local_dir)
        metrics: list[dict[str, Any]] = []
        for p in sorted(local_root.glob("metrics_history*.jsonl")):
            metrics.extend(
                [r for r in _read_jsonl(p) if r.get("dead_group_ratio") is not None]
            )
        base_jsonl = local_root / "eval_baseline.jsonl"
        grpo_jsonl = local_root / "eval_grpo.jsonl"
        candidate_v11 = local_root / "eval_grpo_v1_1.jsonl"
        if candidate_v11.exists():
            v11_jsonl = candidate_v11
    else:
        metrics = load_training_metrics_from_hf(args.hf_repo, run_prefix=args.run_prefix)
        base_jsonl = load_eval_records_from_hf(args.hf_repo, "eval_baseline")
        grpo_jsonl = load_eval_records_from_hf(args.hf_repo, "eval_grpo")
        try:
            v11_jsonl = load_eval_records_from_hf(args.hf_repo, "eval_grpo_v1_1")
        except Exception:
            v11_jsonl = None

    baseline_summary = compute_extended_metrics(base_jsonl, seed=args.seed)
    grpo_summary = compute_extended_metrics(grpo_jsonl, seed=args.seed)
    target_jsonl = v11_jsonl if v11_jsonl is not None else grpo_jsonl
    target_summary = (
        compute_extended_metrics(v11_jsonl, seed=args.seed)
        if v11_jsonl is not None
        else grpo_summary
    )
    deltas = compute_paired_deltas(baseline_summary, target_summary)

    assets_dir = Path(args.assets_dir)
    if metrics:
        curve_name = (
            "reward_curves_v1_1.png"
            if v11_jsonl is not None or "v1_1" in args.run_prefix
            else "reward_curves.png"
        )
        plot_reward_curves(metrics, assets_dir / curve_name)
    plot_baseline_vs_grpo(baseline_summary, target_summary, assets_dir / "baseline_vs_grpo.png")
    if v11_jsonl is not None:
        plot_ablation_3way(
            baseline_summary,
            grpo_summary,
            target_summary,
            assets_dir / "ablation_3way.png",
        )

    improvements, failures = extract_qualitative_examples(
        _read_jsonl(base_jsonl),
        _read_jsonl(target_jsonl),
    )
    examples_md = _format_examples_markdown(improvements, failures)

    template_text = Path(args.template_path).read_text(encoding="utf-8")
    card_md = render_model_card(
        template_text,
        baseline_summary,
        target_summary,
        deltas,
        examples_md,
    )
    if v11_jsonl is not None:
        ablation_md = format_ablation_3way_table(baseline_summary, grpo_summary, target_summary)
        card_md = card_md.replace("{{ABLATION_3WAY_TABLE}}", ablation_md)
    else:
        card_md = card_md.replace("{{ABLATION_3WAY_TABLE}}", "")

    card_out = Path(args.model_card_out)
    card_out.parent.mkdir(parents=True, exist_ok=True)
    card_out.write_text(card_md, encoding="utf-8")

    report: dict[str, Any] = {
        "baseline": baseline_summary,
        "grpo": target_summary,
        "deltas": deltas,
        "num_training_steps": len(metrics),
        "num_improvements_sampled": len(improvements),
        "num_failures_sampled": len(failures),
        "model_card_path": str(card_out),
    }
    if v11_jsonl is not None:
        report["grpo_v1_0"] = grpo_summary
        report["grpo_v1_1"] = target_summary
        report["ablation_3way_markdown"] = format_ablation_3way_table(
            baseline_summary,
            grpo_summary,
            target_summary,
        )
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
