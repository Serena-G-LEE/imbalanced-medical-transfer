"""Balanced bagging: an undersampling ensemble that never loses a positive.

Each member of the ensemble is trained on *all* training positives plus a fresh
random draw of ``ratio * n_pos`` negatives; the member probabilities are averaged.
With ``ratio=1.0`` every member sees a balanced sample, so no member is dominated
by the majority class, while averaging over members recovers part of the
information that a single undersample would throw away. This is the family of
"undersampling ensembles" (including SPE-style select-positive ensembles): the
defining property kept here is that the rare class is never subsampled.

Cost note: each member is a full booster, so the ensemble is ``n_estimators``
times more expensive than the single-model methods. The runner records fit time
so that comparison stays visible.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from src.methods.backends import make_backend
from src.methods.base import BaseMethod, register_method


class BalancedBaggingMethod(BaseMethod):
    """Bagged models on all positives + a random negative subsample."""

    def __init__(
        self,
        backend: str = "xgboost",
        model_params: Mapping[str, Any] | None = None,
        seed: int = 0,
        n_jobs: int = 4,
        n_estimators: int = 10,
        ratio: float = 1.0,
        replace: bool = False,
        **_: Any,
    ) -> None:
        if int(n_estimators) < 1:
            raise ValueError("n_estimators must be >= 1")
        if float(ratio) <= 0:
            raise ValueError("ratio must be > 0")
        self.backend = backend
        self.model_params = dict(model_params or {})
        self.seed = int(seed)
        self.n_jobs = int(n_jobs)
        self.n_estimators = int(n_estimators)
        self.ratio = float(ratio)
        self.replace = bool(replace)
        self.members_: list[Any] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BalancedBaggingMethod":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int8).reshape(-1)
        pos_idx = np.flatnonzero(y == 1)
        neg_idx = np.flatnonzero(y == 0)
        if pos_idx.size == 0 or neg_idx.size == 0:
            raise ValueError("balanced bagging needs both classes in the training fold")
        n_neg_draw = max(1, int(round(self.ratio * pos_idx.size)))
        replace = self.replace or n_neg_draw > neg_idx.size

        self.members_ = []
        for member in range(self.n_estimators):
            rng = np.random.default_rng(self.seed * 1009 + member)
            draw = rng.choice(neg_idx, size=n_neg_draw, replace=replace)
            take = np.concatenate([pos_idx, draw])
            model = make_backend(self.backend, self.model_params, seed=self.seed + member, n_jobs=self.n_jobs)
            model.fit(X[take], y[take])
            self.members_.append(model)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.members_:
            raise RuntimeError("fit has not been called")
        scores = np.vstack([member.predict_proba(X) for member in self.members_])
        return scores.mean(axis=0)


def build_balanced_bagging(**kwargs: Any) -> BalancedBaggingMethod:
    """Balanced bagging (all positives + negative subsample per member)."""
    return BalancedBaggingMethod(**kwargs)


register_method("balanced_bagging", build_balanced_bagging)
register_method("undersample_ensemble", build_balanced_bagging)
