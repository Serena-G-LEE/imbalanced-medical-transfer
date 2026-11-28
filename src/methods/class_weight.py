"""Class re-weighting: ``scale_pos_weight = (n_neg / n_pos) ** balance_power``.

The weight is computed from the **training fold only**, which matters: on a
fold whose positive rate differs from the global rate (every small clinical
fold), a hard-coded weight silently mis-specifies the loss.

``balance_power`` below 1 gives a partial correction, which is what earlier
fraud work in this line of research found necessary — full balancing often
inflates the review queue without buying recall.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from src.methods.backends import make_backend
from src.methods.base import BaseMethod, register_method


def scale_pos_weight(y: np.ndarray, balance_power: float = 1.0, multiplier: float = 1.0) -> float:
    """Inverse-frequency positive weight from a training label vector."""
    y = np.asarray(y, dtype=np.int8).reshape(-1)
    pos = int(np.sum(y == 1))
    neg = int(np.sum(y == 0))
    if pos == 0 or neg == 0:
        raise ValueError("class weighting needs both classes in the training fold")
    return float((neg / pos) ** float(balance_power) * float(multiplier))


class ClassWeightMethod(BaseMethod):
    """Gradient boosting with inverse-frequency positive weights."""

    def __init__(
        self,
        backend: str = "xgboost",
        model_params: Mapping[str, Any] | None = None,
        seed: int = 0,
        n_jobs: int = 4,
        balance_power: float = 1.0,
        multiplier: float = 1.0,
        **_: Any,
    ) -> None:
        self.backend = backend
        self.model_params = dict(model_params or {})
        self.seed = int(seed)
        self.n_jobs = int(n_jobs)
        self.balance_power = float(balance_power)
        self.multiplier = float(multiplier)
        self.model = None
        self.weight_: float | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ClassWeightMethod":
        self.weight_ = scale_pos_weight(y, self.balance_power, self.multiplier)
        self.model = make_backend(
            self.backend,
            self.model_params,
            seed=self.seed,
            n_jobs=self.n_jobs,
            scale_pos_weight=self.weight_,
        )
        self.model.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("fit has not been called")
        return self.model.predict_proba(X)


def build_class_weight(**kwargs: Any) -> ClassWeightMethod:
    """Inverse-frequency class weighting (scale_pos_weight)."""
    return ClassWeightMethod(**kwargs)


register_method("class_weight", build_class_weight)
register_method("scale_pos_weight", build_class_weight)
