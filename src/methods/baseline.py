"""Reference treatment: the booster exactly as it comes out of the box.

This is the control condition of the benchmark. Any method that does not beat it
on a clinical table has not transferred, whatever it did on the fraud data.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from src.methods.backends import make_backend
from src.methods.base import BaseMethod, register_method


class UnweightedMethod(BaseMethod):
    """Unweighted gradient boosting — no resampling, no reweighting, no focal term."""

    def __init__(
        self,
        backend: str = "xgboost",
        model_params: Mapping[str, Any] | None = None,
        seed: int = 0,
        n_jobs: int = 4,
        **_: Any,
    ) -> None:
        self.backend = backend
        self.model_params = dict(model_params or {})
        self.seed = int(seed)
        self.n_jobs = int(n_jobs)
        self.model = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "UnweightedMethod":
        self.model = make_backend(self.backend, self.model_params, seed=self.seed, n_jobs=self.n_jobs)
        self.model.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("fit has not been called")
        return self.model.predict_proba(X)


def build_unweighted(**kwargs: Any) -> UnweightedMethod:
    """Unweighted baseline."""
    return UnweightedMethod(**kwargs)


register_method("unweighted", build_unweighted)
register_method("baseline", build_unweighted)
