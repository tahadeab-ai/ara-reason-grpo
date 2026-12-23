"""Paired statistical tests and correlation metrics for Evaluation Framework v2."""

from __future__ import annotations

import numpy as np
from scipy.stats import binomtest, spearmanr


def paired_bootstrap_ci(
    y_a: list[int],
    y_b: list[int],
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute paired bootstrap 95% confidence interval for mean(y_b) - mean(y_a)."""
    if len(y_a) != len(y_b):
        raise ValueError(f"Length mismatch: len(y_a)={len(y_a)} != len(y_b)={len(y_b)}")
    if len(y_a) == 0:
        raise ValueError("Input lists must be non-empty.")

    arr_a = np.asarray(y_a, dtype=np.float64)
    arr_b = np.asarray(y_b, dtype=np.float64)
    diff = arr_b - arr_a
    delta = float(np.mean(diff))

    rng = np.random.default_rng(seed)
    n = len(diff)
    indices = rng.integers(0, n, size=(n_bootstrap, n))
    boot_means = diff[indices].mean(axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])

    return {
        "delta": delta,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
    }


def mcnemar_test(y_a: list[int], y_b: list[int]) -> dict[str, int | float]:
    """Compute McNemar's exact two-sided binomial test on paired binary outcomes.

    Returns discordant counts:
      - `b`: A correct (1), B wrong (0)
      - `c`: A wrong (0), B correct (1)
      - `p_value`: exact two-sided binomial p-value
    """
    if len(y_a) != len(y_b):
        raise ValueError(f"Length mismatch: len(y_a)={len(y_a)} != len(y_b)={len(y_b)}")

    b = 0
    c = 0
    for a, b_val in zip(y_a, y_b, strict=True):
        if a == 1 and b_val == 0:
            b += 1
        elif a == 0 and b_val == 1:
            c += 1

    n_disc = b + c
    if n_disc == 0:
        p_value = 1.0
    else:
        p_value = float(binomtest(min(b, c), n=n_disc, p=0.5, alternative="two-sided").pvalue)

    return {
        "b": b,
        "c": c,
        "p_value": p_value,
    }


def spearman_length_accuracy(lengths: list[float], correct: list[int]) -> dict[str, float]:
    """Compute Spearman rank correlation between reasoning length and correctness."""
    if len(lengths) != len(correct):
        raise ValueError(
            f"Length mismatch: len(lengths)={len(lengths)} != len(correct)={len(correct)}"
        )
    if len(lengths) < 2:
        return {"rho": 0.0, "p_value": 1.0}

    res = spearmanr(lengths, correct)
    rho = float(res.statistic) if np.isfinite(res.statistic) else 0.0
    p_val = float(res.pvalue) if np.isfinite(res.pvalue) else 1.0
    return {
        "rho": rho,
        "p_value": p_val,
    }
