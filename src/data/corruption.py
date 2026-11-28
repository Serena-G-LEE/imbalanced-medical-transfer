"""Controlled degradation: missingness and label noise applied to raw arrays.

The benchmark's central question is why imbalance recipes tuned on clean
financial features do not transfer to clinical tables. Two mechanisms are
isolated here so their effects can be measured separately and together:

``missing``
    MCAR (each cell dropped independently) or MAR (the drop probability rises
    with a driver column such as age, mimicking "sicker patients get fewer
    routine labs").
``label noise``
    Symmetric flips, or one-sided flips that simulate under-coding of the
    positive class (a missed diagnosis), which is the dominant error in
    readmission and sepsis labels.

Corruption is applied to the *raw* feature matrix before the fold preprocessor
runs, so imputation is fitted on corrupted training data exactly as it would be
in deployment. Every call returns an audit dictionary; the realised rates are
written to the results file so a mistuned rate cannot silently pass.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

import numpy as np

MECHANISMS = ("mcar", "mar")
NOISE_MODES = ("symmetric", "class_conditional", "false_negative", "false_positive")


def _as_matrix(X: np.ndarray) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("X must be 2-D")
    return arr


def inject_missing(
    X: np.ndarray,
    rate: float,
    rng: np.random.Generator,
    mechanism: str = "mcar",
    columns: Sequence[int] | None = None,
    driver_index: int | None = None,
    slope: float = 0.6,
    min_observed: int = 1,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Drop cells from ``X``; returns the new matrix and an audit dictionary.

    ``min_observed`` keeps at least that many observed values per row when every
    column is eligible, so no row becomes entirely empty (an all-missing row has
    no clinical meaning and would only test the imputer's fallback).
    """
    X = _as_matrix(X)
    if not 0.0 <= float(rate) < 1.0:
        raise ValueError("rate must be in [0, 1)")
    if mechanism not in MECHANISMS:
        raise ValueError(f"unknown mechanism {mechanism!r}; choose from {MECHANISMS}")
    n, p = X.shape
    if n == 0 or p == 0 or rate == 0.0:
        return X.copy(), {"applied": False, "mechanism": mechanism, "requested_rate": float(rate), "realised_rate": 0.0}

    cols = np.arange(p) if columns is None else np.asarray(list(columns), dtype=np.int64)
    if cols.size == 0:
        raise ValueError("columns selection is empty")
    if np.any((cols < 0) | (cols >= p)):
        raise ValueError("columns contain an out-of-range index")
    # A column that is already empty has nothing to drop; keeping it in the
    # denominator would inflate the realised rate.
    eligible = cols[np.array([np.isfinite(X[:, c]).any() for c in cols], dtype=bool)]
    if eligible.size == 0:
        return X.copy(), {"applied": False, "mechanism": mechanism, "requested_rate": float(rate), "realised_rate": 0.0}
    cols = eligible

    if mechanism == "mcar":
        prob = np.full((n, cols.size), float(rate))
    else:
        driver = cols[0] if driver_index is None else int(driver_index)
        values = X[:, driver]
        finite = np.isfinite(values)
        if finite.sum() < 2:
            prob = np.full((n, cols.size), float(rate))
        else:
            centre = np.nanmean(values)
            spread = np.nanstd(values) or 1.0
            z = np.where(finite, (values - centre) / spread, 0.0)
            # logistic in the driver's z-score, calibrated so the mean rate matches
            logit = np.log(max(rate, 1e-6) / max(1.0 - rate, 1e-6))
            row_prob = 1.0 / (1.0 + np.exp(-(logit + slope * z)))  # (n,)
            mean_prob = float(row_prob.mean())
            if mean_prob > 0:
                row_prob = row_prob * (float(rate) / mean_prob)  # keep the realised mean at `rate`
            prob = np.repeat(np.clip(row_prob, 0.0, 0.98)[:, None], cols.size, axis=1)

    drop = rng.random((n, cols.size)) < prob
    out = X.copy()
    block = out[:, cols]
    block[drop] = np.nan
    out[:, cols] = block

    if min_observed > 0 and cols.size == p:
        fully_missing = ~np.isfinite(out).any(axis=1)
        for row in np.flatnonzero(fully_missing):
            keep = rng.choice(p, size=min(min_observed, p), replace=False)
            out[row, keep] = X[row, keep]

    audit = {
        "applied": True,
        "mechanism": mechanism,
        "requested_rate": float(rate),
        "realised_rate": float(np.mean(~np.isfinite(out[:, cols]))),
        "n_columns": int(cols.size),
    }    
    return out, audit


def inject_label_noise(
    y: np.ndarray,
    rate: float,
    rng: np.random.Generator,
    mode: str = "symmetric",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Flip labels at ``rate``; returns new labels and an audit record.

    Modes, and what they mean for comparing domains
    ----------------------------------------------
    ``symmetric``
        Flips a random ``rate`` share of *all rows*. The number of false
        positives this creates is proportional to the negative count, so at
        0.17 % prevalence a 5 % rate adds ~11 000 false positives against 492 real
        ones. Honest, but not comparable across prevalences — documented rather
        than hidden.
    ``class_conditional``
        Flips ``rate`` of the positives *and* ``rate`` of the negatives, which
        keeps the relative damage to each class the same across domains.
    ``false_negative``
        Turns ``rate`` of the positives into negatives: a missed diagnosis, the
        dominant error in readmission and sepsis coding, and comparable across
        domains because it is defined on the minority class only.
    ``false_positive``
        The reverse (``rate`` of the negatives become positive).
    """
    y = np.asarray(y, dtype=np.int8).reshape(-1).copy()
    if not 0.0 <= float(rate) <= 1.0:
        raise ValueError("rate must be in [0, 1]")
    if mode not in NOISE_MODES:
        raise ValueError(f"unknown noise mode {mode!r}; choose from {NOISE_MODES}")
    n = y.size
    audit: dict[str, Any] = {"applied": False, "mode": mode, "requested_rate": float(rate), "n_flipped": 0}
    if rate <= 0.0 or n == 0:
        return y, audit

    if mode == "symmetric":
        candidates = np.arange(n)
        flips = int(round(rate * n))
    elif mode == "class_conditional":
        pos_idx = np.flatnonzero(y == 1)
        neg_idx = np.flatnonzero(y == 0)
        n_flip_pos = int(round(rate * pos_idx.size))
        n_flip_neg = int(round(rate * neg_idx.size))
        chosen = np.concatenate(
            [
                rng.choice(pos_idx, size=n_flip_pos, replace=False),
                rng.choice(neg_idx, size=n_flip_neg, replace=False),
            ]
        )
        positive_rate_before = float(np.mean(y.astype(np.float64)))
        y[chosen] = 1 - y[chosen]
        audit.update(
            {
                "applied": True,
                "n_flipped": int(chosen.size),
                "n_flipped_pos": int(n_flip_pos),
                "n_flipped_neg": int(n_flip_neg),
                "realised_rate": float(chosen.size / n),
                "positive_rate_before": positive_rate_before,
            }
        )
        return y, audit
    elif mode == "false_negative":
        candidates = np.flatnonzero(y == 1)
        flips = int(round(rate * candidates.size))
    else:
        candidates = np.flatnonzero(y == 0)
        flips = int(round(rate * candidates.size))
    if flips <= 0 or candidates.size == 0:
        return y, audit
    positive_rate_before = float(np.mean(y.astype(np.float64)))
    chosen = rng.choice(candidates, size=flips, replace=False)
    y[chosen] = 1 - y[chosen]
    audit.update(
        {
            "applied": True,
            "n_flipped": int(flips),
            "realised_rate": float(flips / n),
            "positive_rate_before": positive_rate_before,
        }
    )
    return y, audit


def apply_condition(
    X: np.ndarray,
    y: np.ndarray,
    condition: Mapping[str, Any],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Apply one named corruption condition to a raw split."""
    X_out = _as_matrix(X).copy()
    y_out = np.asarray(y, dtype=np.int8).reshape(-1).copy()
    audit: dict[str, Any] = {"condition": str(condition.get("name", "unnamed"))}

    missing_rate = float(condition.get("missing_rate", 0.0) or 0.0)
    if missing_rate > 0:
        X_out, missing_audit = inject_missing(
            X_out,
            missing_rate,
            rng,
            mechanism=str(condition.get("mechanism", "mcar")),
            columns=condition.get("columns"),
            driver_index=condition.get("driver_index"),
            slope=float(condition.get("slope", 0.6)),
        )
        audit["missing"] = missing_audit

    noise_rate = float(condition.get("label_noise", 0.0) or 0.0)
    if noise_rate > 0:
        y_out, noise_audit = inject_label_noise(y_out, noise_rate, rng, mode=str(condition.get("noise_mode", "symmetric")))
        audit["label_noise"] = noise_audit

    audit["missing_rate_after"] = float(np.mean(~np.isfinite(X_out)))
    audit["prevalence_after"] = float(y_out.mean()) if y_out.size else float("nan")
    return X_out, y_out, audit


def condition_applies_to(condition: Mapping[str, Any], side: str) -> bool:
    """Whether a condition modifies ``side`` ('train', 'val' or 'test')."""
    target = str(condition.get("apply_to", "test")).lower()
    if target == "both":
        return side in {"train", "val", "test"}
    if target == "train":
        # Training-side degradation only: the validation split used for the
        # threshold and the test split both stay clean, so the measured loss is
        # attributable to what the model learned from.
        return side == "train"
    if target == "test":
        # Deployment-side degradation: validation is degraded the same way as
        # test so the operating threshold is chosen under the same conditions.
        return side in {"test", "val"}
    return False


def train_signature(conditions: Iterable[Mapping[str, Any]]) -> list[tuple]:
    """Group key: conditions that share a training-side corruption can share a model."""
    signatures = []
    for condition in conditions:
        if condition_applies_to(condition, "train"):
            signatures.append(
                (
                    str(condition.get("name")),
                    float(condition.get("missing_rate", 0.0) or 0.0),
                    str(condition.get("mechanism", "mcar")),
                    float(condition.get("label_noise", 0.0) or 0.0),
                    str(condition.get("noise_mode", "symmetric")),
                )
            )
    return signatures or [("clean", 0.0, "mcar", 0.0, "symmetric")]
