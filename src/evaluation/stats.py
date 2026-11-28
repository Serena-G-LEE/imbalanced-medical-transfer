"""Aggregation and uncertainty for multi-seed / multi-fold results (NumPy only).

The unit of replication is a (seed, fold) pair. Reported numbers are the mean
over runs with the standard deviation across runs; confidence intervals come
from resampling *runs* (not rows), which is the honest interval when the
question is "how much would this number move if I re-ran the study".
"""

from __future__ import annotations

from typing import Callable, Iterable, Sequence

import numpy as np


def mean_std(values: Iterable[float]) -> tuple[float, float, int]:
    """Mean, sample standard deviation (ddof=1), and count of finite values."""
    arr = np.asarray([v for v in values], dtype=np.float64).reshape(-1)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return float("nan"), float("nan"), 0
    if finite.size == 1:
        return float(finite[0]), float("nan"), 1
    return float(finite.mean()), float(finite.std(ddof=1)), int(finite.size)


def percentile_interval(values: Iterable[float], alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap-style interval of a sample (no resampling)."""
    arr = np.asarray(list(values), dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan")
    lo = float(np.quantile(arr, alpha / 2))
    hi = float(np.quantile(arr, 1 - alpha / 2))
    return lo, hi


def bootstrap_ci(
    y: Sequence[float],
    score: Sequence[float],
    metric_fn: Callable[[Sequence[float], Sequence[float]], float],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
    stratified: bool = True,
) -> dict[str, float]:
    """Percentile bootstrap CI for one metric on one prediction vector.

    With ``stratified=True`` positives and negatives are resampled separately,
    which keeps the prevalence fixed and stops the CI from absorbing sampling
    noise in the class ratio.
    """
    y_arr = np.asarray(y, dtype=np.int8).reshape(-1)
    s_arr = np.asarray(score, dtype=np.float64).reshape(-1)
    if y_arr.size != s_arr.size:
        raise ValueError("length mismatch")
    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(y_arr == 1)
    neg_idx = np.flatnonzero(y_arr == 0)
    point = float(metric_fn(y_arr, s_arr))
    stats = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        if stratified:
            take = np.concatenate(
                [rng.choice(pos_idx, size=pos_idx.size, replace=True), rng.choice(neg_idx, size=neg_idx.size, replace=True)]
            )
        else:
            take = rng.integers(0, y_arr.size, size=y_arr.size)
        stats[b] = metric_fn(y_arr[take], s_arr[take])
    finite = stats[np.isfinite(stats)]
    if finite.size == 0:
        return {"point": point, "lo": float("nan"), "hi": float("nan"), "n_boot": int(n_boot)}
    return {
        "point": point,
        "lo": float(np.quantile(finite, alpha / 2)),
        "hi": float(np.quantile(finite, 1 - alpha / 2)),
        "n_boot": int(n_boot),
        "n_valid": int(finite.size),
    }


def paired_bootstrap_diff(
    y: Sequence[float],
    score_a: Sequence[float],
    score_b: Sequence[float],
    metric_fn: Callable[[Sequence[float], Sequence[float]], float],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, float]:
    """Bootstrap the paired difference ``metric(a) - metric(b)`` on the same rows.

    Returns the point difference, its interval, and a two-sided bootstrap
    p-value (share of resamples on the other side of zero, doubled).
    """
    y_arr = np.asarray(y, dtype=np.int8).reshape(-1)
    a_arr = np.asarray(score_a, dtype=np.float64).reshape(-1)
    b_arr = np.asarray(score_b, dtype=np.float64).reshape(-1)
    if not (y_arr.size == a_arr.size == b_arr.size):
        raise ValueError("length mismatch")
    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(y_arr == 1)
    neg_idx = np.flatnonzero(y_arr == 0)
    point = float(metric_fn(y_arr, a_arr) - metric_fn(y_arr, b_arr))
    stats = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        take = np.concatenate(
            [rng.choice(pos_idx, size=pos_idx.size, replace=True), rng.choice(neg_idx, size=neg_idx.size, replace=True)]
        )
        stats[i] = metric_fn(y_arr[take], a_arr[take]) - metric_fn(y_arr[take], b_arr[take])
    finite = stats[np.isfinite(stats)]
    if finite.size == 0:
        return {"diff": point, "lo": float("nan"), "hi": float("nan"), "p_value": float("nan")}
    share_le = float(np.mean(finite <= 0.0))
    share_ge = float(np.mean(finite >= 0.0))
    p_value = 2.0 * min(share_le, share_ge)
    return {
        "diff": point,
        "lo": float(np.quantile(finite, alpha / 2)),
        "hi": float(np.quantile(finite, 1 - alpha / 2)),
        "p_value": float(min(1.0, p_value)),
        "n_valid": int(finite.size),
    }


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni step-down adjustment for a family of p-values."""
    arr = np.asarray(list(p_values), dtype=np.float64)
    n = arr.size
    if n == 0:
        return []
    order = np.argsort(arr)
    adjusted = np.empty(n, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        value = (n - rank) * arr[idx]
        running = max(running, value)
        adjusted[idx] = min(1.0, running)
    return [float(v) for v in adjusted]


def summarize_runs(
    values: Iterable[float],
    alpha: float = 0.05,
) -> dict[str, float]:
    """Mean / std / count / interval for one cell of the results table."""
    mean, std, n = mean_std(values)
    lo, hi = percentile_interval(values, alpha=alpha)
    return {"mean": mean, "std": std, "n": n, "ci_lo": lo, "ci_hi": hi}
