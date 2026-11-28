"""Figures for cross-domain comparison. Matplotlib is imported lazily."""

from __future__ import annotations

import os
from typing import Mapping, Sequence

import numpy as np

from src.evaluation.metrics import calibration_bins, threshold_curve
from src.utils.imports import optional_import


def _pyplot():
    matplotlib = optional_import("matplotlib", purpose="figures")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: WPS433 (deliberate lazy import)

    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 140,
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )
    return plt


def _save(fig, path: str) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)
    return path


def plot_pr_curves(
    curves: Mapping[str, tuple[Sequence[float], Sequence[float]]],
    path: str,
    title: str = "Precision-recall curves",
) -> str:
    """One panel, several methods, each curve from its own (y, score) pair."""
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    prevalence = 0.0
    for label, (y, score) in curves.items():
        curve = threshold_curve(y, score)
        recall = curve["tpr"][::-1]
        precision = curve["precision"][::-1]
        prevalence = float(np.mean(np.asarray(y, dtype=float)))
        ax.plot(recall, precision, linewidth=1.5, label=label)
    ax.axhline(prevalence, color="grey", linestyle=":", linewidth=1, label="prevalence baseline")
    ax.set_xlabel("Recall (sensitivity)")
    ax.set_ylabel("Precision (PPV)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=8)
    return _save(fig, path)


def plot_reliability_diagram(
    y: Sequence[float],
    prob: Sequence[float],
    path: str,
    n_bins: int = 15,
    title: str = "Calibration",
) -> str:
    """Reliability diagram with the identity line and per-bin counts."""
    plt = _pyplot()
    bins = calibration_bins(y, prob, n_bins=n_bins, strategy="equal_width")
    xs = [b["mean_prob"] for b in bins if b["count"]]
    ys = [b["frac_pos"] for b in bins if b["count"]]
    counts = [b["count"] for b in bins if b["count"]]
    fig, (ax, ax2) = plt.subplots(
        2, 1, figsize=(4.6, 4.6), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )
    ax.plot([0, 1], [0, 1], color="grey", linestyle="--", linewidth=1)
    ax.plot(xs, ys, marker="o", linewidth=1.5)
    ax.set_ylabel("Observed positive rate")
    ax.set_title(title)
    ax2.bar(xs, counts, width=0.05, color="tab:blue", alpha=0.6)
    ax2.set_xlabel("Predicted probability")
    ax2.set_ylabel("n")
    ax2.set_xlim(0, 1)
    return _save(fig, path)


def plot_metric_degradation(
    rows: Sequence[Mapping[str, object]],
    metric: str,
    path: str,
    condition_key: str = "condition",
    method_key: str = "method",
    lower_is_better: bool | None = None,
) -> str:
    """Grouped bars: one group per corruption condition, one bar per method.

    ``rows`` are summary rows carrying ``<metric>_mean`` and ``<metric>_std``.
    """
    plt = _pyplot()
    mean_key, std_key = f"{metric}_mean", f"{metric}_std"
    if not rows:
        raise ValueError("no rows to plot")
    conditions = list(dict.fromkeys(str(r[condition_key]) for r in rows))
    methods = list(dict.fromkeys(str(r[method_key]) for r in rows))
    width = 0.8 / max(len(methods), 1)
    fig, ax = plt.subplots(figsize=(max(5.0, 1.5 * len(conditions) + 2.0), 4.0))
    x = np.arange(len(conditions))
    for i, method in enumerate(methods):
        means, errs = [], []
        for cond in conditions:
            match = [r for r in rows if str(r[condition_key]) == cond and str(r[method_key]) == method]
            value = float(match[0][mean_key]) if match else float("nan")
            err = float(match[0].get(std_key, float("nan"))) if match else float("nan")
            means.append(value)
            errs.append(0.0 if np.isnan(err) else err)
        ax.bar(x + i * width - 0.4 + width / 2, means, width, yerr=errs, capsize=2, label=method)
    ax.set_xticks(x)
    ax.set_xticklabels(conditions, rotation=20, ha="right")
    ax.set_ylabel(metric)
    ax.set_title(f"{metric} by corruption condition")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    return _save(fig, path)


def plot_transfer_gap(
    values: Mapping[str, Mapping[str, float]],
    path: str,
    metric: str = "pr_auc",
    title: str = "Method ranking by domain",
) -> str:
    """Small-multiples bar chart: datasets on the x axis, methods as bars."""
    plt = _pyplot()
    datasets = list(values.keys())
    methods = list(dict.fromkeys(m for ds in values.values() for m in ds))
    if not datasets or not methods:
        raise ValueError("nothing to plot")
    fig, ax = plt.subplots(figsize=(max(5.0, 1.4 * len(datasets) + 2.0), 4.0))
    width = 0.8 / len(methods)
    x = np.arange(len(datasets))
    for i, method in enumerate(methods):
        heights = [float(values[ds].get(method, float("nan"))) for ds in datasets]
        ax.bar(x + i * width - 0.4 + width / 2, heights, width, label=method)
    ax.set_xticks(x)
    ax.set_xticklabels(datasets)
    ax.set_ylabel(metric)
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    return _save(fig, path)
