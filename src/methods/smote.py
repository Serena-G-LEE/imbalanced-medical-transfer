"""SMOTE, implemented in NumPy, fitted inside the training fold only.

Synthetic minority samples are interpolated between a minority point and one of
its ``k`` nearest minority neighbours *in the training fold*, after standardising
the fold's own columns. Two leakage traps are avoided on purpose:

* the scaler and the neighbour graph are fitted on training rows only, and
* synthesis happens after imputation, so a synthetic lab value is never derived
  from a test-set statistic.

Limitation worth stating in any write-up: interpolating one-hot/ordinal clinical
codes produces values that no patient can have (e.g. a fractional "insulin=0.5").
That artefact is part of what the benchmark measures on clinical tables, so it is
left in place rather than hidden behind a resampling library's defaults.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from src.methods.backends import make_backend
from src.methods.base import BaseMethod, register_method


class Standardiser:
    """Column-wise z-scoring fitted on one training matrix."""

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "Standardiser":
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)
        self.std_ = np.where(std > 1e-12, std, 1.0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Standardiser.transform called before fit")
        return (np.asarray(X, dtype=np.float64) - self.mean_) / self.std_


def _knn_within_minority(X_min: np.ndarray, k: int, block_budget: int = 20_000_000) -> np.ndarray:
    """Indices of the ``k`` nearest other minority rows, per minority row."""
    n = X_min.shape[0]
    k = max(1, min(int(k), n - 1))
    block = max(1, min(n, block_budget // max(n, 1)))
    neighbours = np.empty((n, k), dtype=np.int64)
    for start in range(0, n, block):
        stop = min(start + block, n)
        diff = X_min[start:stop, None, :] - X_min[None, :, :]
        distances = np.einsum("ijk,ijk->ij", diff, diff)
        rows = np.arange(stop - start)
        distances[rows, np.arange(start, stop)] = np.inf  # exclude self
        if k < n - 1:
            partial = np.argpartition(distances, k - 1, axis=1)[:, :k]
        else:
            partial = np.argsort(distances, axis=1)[:, :k]
        neighbours[start:stop] = partial
    return neighbours


def smote_oversample(
    X: np.ndarray,
    y: np.ndarray,
    k_neighbors: int = 5,
    sampling_ratio: float = 1.0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Interpolate synthetic minority points until minority/majority ≈ ``ratio``.

    Returns ``(X_resampled, y_resampled, audit)``. ``sampling_ratio`` is the
    desired minority-to-majority ratio *after* synthesis (1.0 = balanced).
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int8).reshape(-1)
    if X.shape[0] != y.shape[0]:
        raise ValueError("X and y have different numbers of rows")
    if not 0.0 < float(sampling_ratio):
        raise ValueError("sampling_ratio must be > 0")
    rng = rng or np.random.default_rng(0)

    pos_idx = np.flatnonzero(y == 1)
    neg_count = int(np.sum(y == 0))
    n_pos = pos_idx.size
    audit = {
        "n_pos_before": int(n_pos),
        "n_neg": int(neg_count),
        "sampling_ratio": float(sampling_ratio),
        "n_synthetic": 0.0,
    }
    if n_pos < 2 or neg_count == 0:
        return X.copy(), y.copy(), audit

    target_pos = int(round(float(sampling_ratio) * neg_count))
    n_synthetic = max(0, target_pos - n_pos)
    if n_synthetic == 0:
        return X.copy(), y.copy(), audit

    X_min = X[pos_idx]
    neighbours = _knn_within_minority(X_min, k_neighbors)
    base_choice = rng.integers(0, n_pos, size=n_synthetic)
    neighbour_choice = rng.integers(0, neighbours.shape[1], size=n_synthetic)
    partners = neighbours[base_choice, neighbour_choice]
    gap = rng.random((n_synthetic, 1))
    synthetic = X_min[base_choice] + gap * (X_min[partners] - X_min[base_choice])

    X_out = np.vstack([X, synthetic])
    y_out = np.concatenate([y, np.ones(n_synthetic, dtype=np.int8)])
    audit.update(
        {
            "n_synthetic": float(n_synthetic),
            "n_pos_after": int(n_pos + n_synthetic),
            "achieved_ratio": float((n_pos + n_synthetic) / neg_count),
            "k_neighbors_used": int(neighbours.shape[1]),
        }
    )
    return X_out, y_out, audit


class SMOTEMethod(BaseMethod):
    """Standardise -> SMOTE inside the fold -> fit the booster on the result."""

    def __init__(
        self,
        backend: str = "xgboost",
        model_params: Mapping[str, Any] | None = None,
        seed: int = 0,
        n_jobs: int = 4,
        k_neighbors: int = 5,
        sampling_ratio: float = 1.0,
        scale: bool = True,
        **_: Any,
    ) -> None:
        self.backend = backend
        self.model_params = dict(model_params or {})
        self.seed = int(seed)
        self.n_jobs = int(n_jobs)
        self.k_neighbors = int(k_neighbors)
        self.sampling_ratio = float(sampling_ratio)
        self.scale = bool(scale)
        self.scaler: Standardiser | None = None
        self.model = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SMOTEMethod":
        X = np.asarray(X, dtype=np.float64)
        if self.scale:
            self.scaler = Standardiser().fit(X)
            X_fit = self.scaler.transform(X)
        else:
            X_fit = X
        X_res, y_res, self.audit_ = smote_oversample(
            X_fit,
            y,
            k_neighbors=self.k_neighbors,
            sampling_ratio=self.sampling_ratio,
            rng=np.random.default_rng(self.seed + 1),
        )
        self.model = make_backend(self.backend, self.model_params, seed=self.seed, n_jobs=self.n_jobs)
        self.model.fit(X_res, y_res)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("fit has not been called")
        X = np.asarray(X, dtype=np.float64)
        if self.scaler is not None:
            X = self.scaler.transform(X)
        return self.model.predict_proba(X)


def build_smote(**kwargs: Any) -> SMOTEMethod:
    """SMOTE oversampling inside the training fold."""
    return SMOTEMethod(**kwargs)


register_method("smote", build_smote)
