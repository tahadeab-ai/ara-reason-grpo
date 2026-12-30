"""Generate publication-grade 300 DPI ablation_5way_v2.png chart."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    out_dir = Path("docs/assets")
    out_dir.mkdir(parents=True, exist_ok=True)

    models = [
        "v0.2.0\nBaseline",
        "v1.0.0\nGRPO-Only",
        "v1.1.0\nShort-SFT+GRPO",
        "v2.0-E03\nLong-CoT SFT",
        "v2.0-E05\nDr. GRPO",
    ]
    greedy = np.array([37.83, 53.06, 38.97, 52.83, 58.50])
    joint = np.array([0.00, 0.00, 38.82, 52.37, 58.12])
    purity = np.array([0.96, 1.35, 99.85, 99.64, 99.66])
    fmt = np.array([19.91, 70.29, 98.85, 98.09, 99.31])

    # Approximate 95% binomial CI half-widths for N=1,306
    n = 1306
    g_err = 1.96 * np.sqrt((greedy / 100) * (1 - greedy / 100) / n) * 100
    j_err = 1.96 * np.sqrt((joint / 100) * (1 - joint / 100) / n) * 100

    x = np.arange(len(models))
    width = 0.34

    fig, ax = plt.subplots(figsize=(11.5, 6.2), dpi=300)
    b1 = ax.bar(
        x - width / 2,
        greedy,
        width,
        yerr=g_err,
        capsize=4,
        label="Greedy Accuracy (%)",
        color="#2563eb",
        edgecolor="#1e3a8a",
        linewidth=0.8,
    )
    b2 = ax.bar(
        x + width / 2,
        joint,
        width,
        yerr=j_err,
        capsize=4,
        label="Joint Arabic-Correct (%)",
        color="#059669",
        edgecolor="#064e3b",
        linewidth=0.8,
    )

    for bar, val in zip(b1, greedy, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 2.8,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#1e3a8a",
        )
    for bar, val in zip(b2, joint, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 2.8,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#064e3b",
        )

    for i in range(len(models)):
        ax.text(
            x[i],
            -9.5,
            f"Purity: {purity[i]:.1f}%\nFmt: {fmt[i]:.1f}%",
            ha="center",
            va="top",
            fontsize=7.6,
            color="#374151",
        )

    ax.set_ylabel("Accuracy (%) on Unseen main_test (N = 1,306)", fontsize=11, fontweight="bold")
    ax.set_title(
        "Ara-Reason-GRPO 5-Way Ablation: Mitigating the Language–Reasoning Trade-off",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 74)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=True, fontsize=9.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.subplots_adjust(bottom=0.22)
    fig.text(
        0.5,
        0.02,
        "Note: v0.2.0/v1.0.0/v1.1.0 used max_new_tokens=512; v2.0-E03/E05 used max_new_tokens=768. "
        "Error bars show 95% binomial CIs (N=1,306).",
        ha="center",
        fontsize=8,
        color="#6b7280",
        style="italic",
    )

    out_path = out_dir / "ablation_5way_v2.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
