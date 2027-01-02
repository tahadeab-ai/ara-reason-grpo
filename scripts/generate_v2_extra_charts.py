"""Generate 300 DPI maj8_scaling_v2.png and dr_grpo_v2_curves.png charts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from huggingface_hub import hf_hub_download

CKPT_REPO = "tahadhiab/ara-reason-grpo-checkpoints"


def _make_maj8_chart(out_dir: Path) -> None:
    labels = ["Greedy\n(k=1, N=1,306)", "Maj@8\n(k=8, N=200)", "Pass@8\n(k=8, N=200)"]
    values = [58.50, 69.50, 86.50]
    colors = ["#2563eb", "#059669", "#7c3aed"]
    edges = ["#1e3a8a", "#064e3b", "#4c1d95"]

    fig, ax = plt.subplots(figsize=(8.0, 5.2), dpi=300)
    bars = ax.bar(labels, values, width=0.52, color=colors, edgecolor=edges, linewidth=0.9)
    for bar, val in zip(bars, values, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 1.8,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            color="#111827",
        )

    ax.annotate(
        "+11.00 pp",
        xy=(1, 69.50),
        xytext=(0.5, 76.5),
        ha="center",
        fontsize=9.5,
        fontweight="bold",
        color="#065f46",
        arrowprops={"arrowstyle": "->", "color": "#065f46", "lw": 1.3},
    )

    ax.set_ylabel("Accuracy (%)", fontsize=11, fontweight="bold")
    ax.set_title(
        "E05 Dr. GRPO v2.0.0 Test-Time Scaling (T=0.7, top_p=0.95)",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
    )
    ax.set_ylim(0, 100)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.text(
        0.5,
        0.02,
        "Greedy evaluated on full unseen main_test (N=1,306, max_new_tokens=768). "
        "Maj@8 & Pass@8 on 200-problem stratified main_test slice (joint_pass@8 = 86.50%).",
        ha="center",
        fontsize=7.8,
        color="#6b7280",
        style="italic",
    )
    fig.subplots_adjust(bottom=0.16)

    out_path = out_dir / "maj8_scaling_v2.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def _smooth(arr: np.ndarray, window: int = 15) -> np.ndarray:
    if len(arr) < window:
        return arr
    kernel = np.ones(window) / window
    return np.convolve(arr, kernel, mode="valid")


def _load_e05_metrics() -> list[dict]:
    by_step: dict[int, dict] = {}
    for batch in ["batch_1", "batch_2"]:
        p = hf_hub_download(
            CKPT_REPO,
            f"runs/dr_grpo_v2_e05_{batch}/metrics_history.jsonl",
            repo_type="model",
        )
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            step = row.get("step")
            rm = row.get("reward_means") or {}
            if isinstance(step, int) and rm:
                by_step[step] = row
    return [by_step[s] for s in sorted(by_step)]


def _make_curves_chart(out_dir: Path) -> None:
    rows = _load_e05_metrics()
    if not rows:
        print("Warning: no metric rows found for E05 curves")
        return

    steps = np.array([r["step"] for r in rows])

    def _rm(key: str) -> np.ndarray:
        return np.array(
            [float((r.get("reward_means") or {}).get(key, np.nan)) for r in rows],
            dtype=float,
        )

    def _top(key: str) -> np.ndarray:
        return np.array(
            [float(r[key]) if r.get(key) is not None else np.nan for r in rows],
            dtype=float,
        )

    corr = _rm("rewards/correctness_v2/mean")
    arabic = _rm("rewards/arabic_quality_v2/mean")
    ver = _rm("rewards/verified_steps_v2/mean")
    dead = _top("dead_group_ratio")

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 7.6), dpi=300, sharex=True)
    panels = [
        (axes[0, 0], corr, "Correctness v2 Mean (max 3.0)", "#059669"),
        (axes[0, 1], arabic, "Arabic Quality v2 Mean (max 0.60)", "#2563eb"),
        (axes[1, 0], ver, "Verified Steps v2 Mean (max 0.40)", "#d97706"),
        (axes[1, 1], dead, "Dead Group Ratio (zero reward std)", "#dc2626"),
    ]

    for ax, arr, title, color in panels:
        valid = ~np.isnan(arr)
        if valid.any():
            sx = steps[valid]
            sy = arr[valid]
            ax.plot(sx, sy, color=color, alpha=0.22, linewidth=0.8)
            win = min(15, max(3, len(sy) // 10))
            if len(sy) >= win:
                sm = _smooth(sy, window=win)
                ax.plot(sx[win - 1 :], sm, color=color, linewidth=2.0, label=f"{win}-step MA")
                ax.legend(loc="best", fontsize=8.5, frameon=False)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    for idx in (0, 1):
        axes[1, idx].set_xlabel(
            "Training Step (batch_1 → resumed batch_2)",
            fontsize=10,
            fontweight="bold",
        )

    fig.suptitle(
        "E05 Dr. GRPO v2.0.0 Training Dynamics (600 Steps, 0 NaN Steps, Reward v2)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))

    out_path = out_dir / "dr_grpo_v2_curves.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path} ({len(rows)} steps)")


def main() -> None:
    out_dir = Path("docs/assets")
    out_dir.mkdir(parents=True, exist_ok=True)
    _make_maj8_chart(out_dir)
    _make_curves_chart(out_dir)


if __name__ == "__main__":
    main()
