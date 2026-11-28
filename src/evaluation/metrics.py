"""Imbalanced-binary metrics implemented on NumPy only.

Design notes
------------
* Ranking metrics (PR-AUC / ROC-AUC) are computed on **all** scores, never on a
  thresholded prediction, so a method that ranks well but calibrates badly is
  visible as such.
* Operating-point metrics use ``>=`` as the positive rule and evaluate only at
  thresholds that actually occur in the data, so ties cannot create a point that
  no model could produce.
* ``average_precision`` is the step-wise AP (the value ``sklearn.metrics.
  average_precision_score`` returns), not the trapezoidal area under the PR
  curve, because the trapezoidal version is optimistic under imbalance.
* Every function returns ``nan`` instead of raising when a metric is undefined
  (e.g. only one class present in a slice); callers must count valid runs.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

METRIC_NAMES: tuple[str, ...] = (
    "pr_auc",
    "roc_auc",
    "f1",
    "precision",
    "recall",
    "specificity",
    "recall_at_fpr_01",
    "recall_at_fpr_05",
    "precision_at_recall_80",
    "brier",
    "ece",
    "ece_equal_mass",
)

#: +1 when a larger value is better, -1 when smaller is better.
METRIC_DIRECTIONS: dict[str, int] = {
    "pr_auc": +1,
    "roc_auc": +1,
    "f1": +1,
    "precision": +1,
    "recall": +1,
    "specificity": +1,
    "recall_at_fpr_01": +1,
    "recall_at_fpr_05": +1,
    "precision_at_recall_80": +1,
    "brier": -1,
    "ece": -1,
    "ece_equal_mass": -1,
}

_EPS = 1e-12


def as_binary(y: Iterable[float]) -> np.ndarray:
    """Validate and return ``y`` as an int8 array of 0/1."""
    arr = np.asarray(y)
    if arr.ndim > 1:
        arr = arr.reshape(-1)
    if arr.size == 0:
        raise ValueError("empty label vector")
    if arr.dtype == bool:
        return arr.astype(np.int8)
    arr_f = arr.astype(np.float64)
    if np.isnan(arr_f).any():
        raise ValueError("labels contain NaN")
    unique = np.unique(arr_f)
    if not np.all(np.isin(unique, (0.0, 1.0))):
        raise ValueError(f"labels must be 0/1, got {unique[:5].tolist()}")
    return arr_f.astype(np.int8)


def as_scores(score: Iterable[float]) -> np.ndarray:
    arr = np.asarray(score, dtype=np.float64).reshape(-1)
    if np.isnan(arr).any():
        raise ValueError("scores contain NaN")
    return arr


def _counts(y: np.ndarray) -> tuple[int, int]:
    pos = int(y.sum())
    return pos, int(len(y) - pos)


def rankdata(values: np.ndarray) -> np.ndarray:
    """Average ranks (1-based) with ties sharing their mean rank."""
    uniq, inv, counts = np.unique(values, return_inverse=True, return_counts=True)
    ends = np.cumsum(counts)
    starts = ends - counts + 1
    average = (starts + ends) / 2.0
    return average[inv]


def roc_auc(y: Iterable[float], score: Iterable[float]) -> float:
    """Area under the ROC curve via the Mann-Whitney rank statistic (tie-aware)."""
    y = as_binary(y)
    score = as_scores(score)
    if len(y) != len(score):
        raise ValueError(f"length mismatch: y={len(y)} score={len(score)}")
    pos, neg = _counts(y)
    if pos == 0 or neg == 0:
        return float("nan")
    ranks = rankdata(score)
    rank_sum = float(ranks[y == 1].sum())
    auc = (rank_sum - pos * (pos + 1) / 2.0) / (pos * neg)
    return float(auc)


def threshold_curve(y: Iterable[float], score: Iterable[float]) -> dict[str, np.ndarray]:
    """Operational points for every distinct ``>=`` threshold (ascending scores).

    ``tp`` counts positives with ``score >= threshold``; ``selected`` counts all
    such rows. Ties therefore enter a point together, as they would in a real
    deployment.
    """
    y = as_binary(y)
    score = as_scores(score)
    if len(y) != len(score):
        raise ValueError(f"length mismatch: y={len(y)} score={len(score)}")
    n = len(y)
    pos, neg = _counts(y)
    order = np.argsort(score, kind="mergesort")
    sorted_scores = score[order]
    sorted_y = y[order]
    cum_pos = np.concatenate([[0], np.cumsum(sorted_y)])
    thresholds = np.unique(score)
    first = np.searchsorted(sorted_scores, thresholds, side="left")
    tp = pos - cum_pos[first]
    selected = n - first
    fp = selected - tp
    tpr = tp / pos if pos else np.full_like(tp, np.nan, dtype=float)
    fpr = fp / neg if neg else np.full_like(fp, np.nan, dtype=float)
    precision = tp / np.maximum(selected, 1)
    return {
        "thresholds": thresholds,
        "tp": tp.astype(np.int64),
        "fp": fp.astype(np.int64),
        "selected": selected.astype(np.int64),
        "tpr": np.asarray(tpr, dtype=float),
        "fpr": np.asarray(fpr, dtype=float),
        "precision": np.asarray(precision, dtype=float),
    }


def average_precision(y: Iterable[float], score: Iterable[float]) -> float:
    """Step-wise area under the precision-recall curve (AP)."""
    curve = threshold_curve(y, score)
    tpr = curve["tpr"]
    precision = curve["precision"]
    if np.any(np.isnan(tpr)):
        return float("nan")
    # Ascending thresholds -> decreasing recall; reverse for the usual sweep.
    recall_desc = tpr[::-1]
    precision_desc = precision[::-1]
    deltas = np.diff(np.concatenate([[0.0], recall_desc]))
    ap = float(np.sum(deltas * precision_desc))
    return ap


def confusion_counts(y: Iterable[float], y_pred: Iterable[float]) -> dict[str, int]:
    y = as_binary(y)
    pred = as_binary(y_pred)
    if len(y) != len(pred):
        raise ValueError("length mismatch between labels and predictions")
    tp = int(np.sum((y == 1) & (pred == 1)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    tn = int(np.sum((y == 0) & (pred == 0)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def precision_recall_f1(y: Iterable[float], y_pred: Iterable[float]) -> tuple[float, float, float]:
    c = confusion_counts(y, y_pred)
    tp, fp, fn = c["tp"], c["fp"], c["fn"]
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    if np.isnan(precision) or np.isnan(recall):
        # No positive prediction (precision undefined) -> F1 is 0 by the usual
        # zero-division convention, not undefined, as long as a class exists.
        f1 = 0.0 if (tp + fp) == 0 and (tp + fn) > 0 else float("nan")
    elif (precision + recall) == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return float(precision), float(recall), float(f1)


def f1_at_threshold(y: Iterable[float], score: Iterable[float], threshold: float) -> float:
    y = as_binary(y)
    score = as_scores(score)
    return precision_recall_f1(y, (score >= threshold).astype(np.int8))[2]


def best_f1_threshold(
    y: Iterable[float],
    score: Iterable[float],
    min_recall: float | None = None,
    min_precision: float | None = None,
) -> tuple[float, float]:
    """Threshold maximising F1 on ``(y, score)``.

    Ties are broken toward the *highest* threshold, i.e. the most conservative
    operating point that attains the same F1, which keeps the choice stable when
    scores are quantised.
    """
    curve = threshold_curve(y, score)
    tp = curve["tp"].astype(float)
    fp = curve["fp"].astype(float)
    fn = curve["tp"].max() - tp  # pos - tp
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / np.maximum(curve["tp"].max(), 1)
    denom = 2 * tp + fp + fn
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, _EPS), 0.0)
    mask = np.ones_like(f1, dtype=bool)
    if min_recall is not None:
        mask &= recall >= float(min_recall)
    if min_precision is not None:
        mask &= precision >= float(min_precision)
    if not mask.any():
        return float("nan"), float("nan")
    best = np.max(f1[mask])
    candidates = np.flatnonzero(mask & np.isclose(f1, best))
    idx = candidates[-1]  # highest threshold among the maxima
    return float(curve["thresholds"][idx]), float(best)


def recall_at_fpr(y: Iterable[float], score: Iterable[float], max_fpr: float) -> tuple[float, float, float]:
    """Recall at the most permissive threshold whose FPR stays ``<= max_fpr``.

    Returns ``(recall, threshold, achieved_fpr)``.
    """
    curve = threshold_curve(y, score)
    fpr = curve["fpr"]
    tpr = curve["tpr"]
    if np.any(np.isnan(fpr)):
        return float("nan"), float("nan"), float("nan")
    mask = fpr <= float(max_fpr) + 1e-12
    if not mask.any():
        return float("nan"), float("nan"), float("nan")
    best_tpr = np.max(tpr[mask])
    candidates = np.flatnonzero(mask & np.isclose(tpr, best_tpr))
    idx = candidates[0]  # lowest threshold (most permissive) attaining that recall
    return float(tpr[idx]), float(curve["thresholds"][idx]), float(fpr[idx])


def precision_at_recall(y: Iterable[float], score: Iterable[float], target_recall: float) -> tuple[float, float]:
    """Highest precision among thresholds with recall ``>= target_recall``."""
    curve = threshold_curve(y, score)
    tpr = curve["tpr"]
    if np.any(np.isnan(tpr)):
        return float("nan"), float("nan")
    mask = tpr >= float(target_recall) - 1e-12
    if not mask.any():
        return float("nan"), float("nan")
    best_precision = np.max(curve["precision"][mask])
    candidates = np.flatnonzero(mask & np.isclose(curve["precision"], best_precision))
    idx = candidates[-1]  # highest threshold achieving that precision
    return float(best_precision), float(curve["thresholds"][idx])


def brier_score(y: Iterable[float], prob: Iterable[float]) -> float:
    y = as_binary(y).astype(np.float64)
    prob = as_scores(prob)
    if len(y) != len(prob):
        raise ValueError("length mismatch")
    return float(np.mean((prob - y) ** 2))


def calibration_bins(
    y: Iterable[float],
    prob: Iterable[float],
    n_bins: int = 15,
    strategy: str = "equal_width",
) -> list[dict[str, float]]:
    """Per-bin counts, mean predicted probability and observed positive rate."""
    y = as_binary(y).astype(np.float64)
    prob = as_scores(prob)
    if len(y) != len(prob):
        raise ValueError("length mismatch")
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    if strategy == "equal_width":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        index = np.clip(np.digitize(prob, edges[1:-1], right=False), 0, n_bins - 1)
        groups = [np.flatnonzero(index == b) for b in range(n_bins)]
    elif strategy == "equal_mass":
        order = np.argsort(prob, kind="mergesort")
        groups = [g for g in np.array_split(order, n_bins) if len(g)]
    else:
        raise ValueError(f"unknown calibration binning strategy: {strategy}")
    bins: list[dict[str, float]] = []
    n = len(y)
    for b, idx in enumerate(groups):
        if len(idx) == 0:
            bins.append({"bin": b, "count": 0, "mean_prob": float("nan"), "frac_pos": float("nan"), "weight": 0.0})
            continue
        bins.append(
            {
                "bin": b,
                "count": int(len(idx)),
                "mean_prob": float(np.mean(prob[idx])),
                "frac_pos": float(np.mean(y[idx])),
                "weight": float(len(idx) / n),
            }
        )
    return bins


def expected_calibration_error(
    y: Iterable[float],
    prob: Iterable[float],
    n_bins: int = 15,
    strategy: str = "equal_width",
) -> float:
    """Weighted mean |observed - predicted| over calibration bins (ECE)."""
    bins = calibration_bins(y, prob, n_bins=n_bins, strategy=strategy)
    total = 0.0
    for b in bins:
        if b["count"] == 0:
            continue
        total += b["weight"] * abs(b["frac_pos"] - b["mean_prob"])
    return float(total)


def metric_report(
    y: Iterable[float],
    prob: Iterable[float],
    threshold: float | None = None,
    fpr_targets: Sequence[float] = (0.01, 0.05),
    recall_target: float = 0.80,
    ece_bins: int = 15,
) -> dict[str, float | int]:
    """All headline metrics for one prediction vector.

    ``threshold`` should come from a validation split, never from ``(y, prob)``
    itself; it is only used for the thresholded metrics (F1, precision, recall,
    specificity).
    """
    y_arr = as_binary(y)
    prob_arr = as_scores(prob)
    pos, neg = _counts(y_arr)
    report: dict[str, float | int] = {
        "n": int(len(y_arr)),
        "n_pos": pos,
        "n_neg": neg,
        "prevalence": float(pos / len(y_arr)) if len(y_arr) else float("nan"),
        "pr_auc": average_precision(y_arr, prob_arr),
        "roc_auc": roc_auc(y_arr, prob_arr),
        "brier": brier_score(y_arr, prob_arr),
        "ece": expected_calibration_error(y_arr, prob_arr, n_bins=ece_bins, strategy="equal_width"),
        "ece_equal_mass": expected_calibration_error(y_arr, prob_arr, n_bins=ece_bins, strategy="equal_mass"),
    }
    for target in fpr_targets:
        key = f"recall_at_fpr_{int(round(target * 100)):02d}"
        recall, _thr, achieved = recall_at_fpr(y_arr, prob_arr, target)
        report[key] = recall
        report[f"fpr_at_{int(round(target * 100)):02d}"] = achieved
    precision_at_target, _ = precision_at_recall(y_arr, prob_arr, recall_target)
    report[f"precision_at_recall_{int(round(recall_target * 100))}"] = precision_at_target

    thr = float(threshold) if threshold is not None and not np.isnan(threshold) else float("nan")
    report["threshold"] = thr
    if not np.isnan(thr):
        pred = (prob_arr >= thr).astype(np.int8)
        counts = confusion_counts(y_arr, pred)
        precision, recall, f1 = precision_recall_f1(y_arr, pred)
        report.update(
            {
                "tp": counts["tp"],
                "fp": counts["fp"],
                "tn": counts["tn"],
                "fn": counts["fn"],
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "specificity": counts["tn"] / (counts["tn"] + counts["fp"]) if (counts["tn"] + counts["fp"]) else float("nan"),
            }
        )
    else:
        report.update(
            {
                "tp": float("nan"),
                "fp": float("nan"),
                "tn": float("nan"),
                "fn": float("nan"),
                "precision": float("nan"),
                "recall": float("nan"),
                "f1": float("nan"),
                "specificity": float("nan"),
            }
        )
    return report


def select_threshold(
    y: Iterable[float],
    prob: Iterable[float],
    rule: str = "best_f1",
    recall_target: float = 0.80,
    fixed: float | None = None,
) -> float:
    """Pick an operating threshold on a validation split.

    ``best_f1`` is the default because it is the headline number most
    imbalanced-learning papers report; ``precision_at_recall`` matches a clinical
    triage requirement ("do not miss more than x % of cases"); ``fixed`` is for
    reproducing a published cut-off.
    """
    if rule == "fixed":
        if fixed is None:
            raise ValueError("threshold.rule='fixed' needs threshold.value")
        return float(fixed)
    if rule == "best_f1":
        threshold, _ = best_f1_threshold(y, prob)
        return threshold
    if rule == "precision_at_recall":
        _, threshold = precision_at_recall(y, prob, recall_target)
        return threshold
    raise ValueError(f"unknown threshold rule: {rule}")
