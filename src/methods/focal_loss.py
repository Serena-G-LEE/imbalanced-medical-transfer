"""Focal loss for gradient boosting (XGBoost and LightGBM), NumPy implementation.

Binary focal loss with class prior ``alpha`` and focusing parameter ``gamma``::

    L1(z) = -alpha       * (1 - p)^gamma * log(p)        for y = 1
    L0(z) = -(1 - alpha) * p^gamma       * log(1 - p)    for y = 0

with ``p = sigmoid(z)``. Differentiating with respect to the raw margin gives the
closed form used here::

    g1 = alpha     * (1 - p)^gamma * (gamma * p * log(p) + p - 1)
    g0 = (1-alpha) * p^gamma       * (p - gamma * (1 - p) * log(1 - p))

The analytic gradient is checked against finite differences of the loss in
``tests/test_focal_loss.py``.

Hessian: the exact second derivative of this loss is **not positive definite**
(confidently misclassified rows have negative curvature), and XGBoost/LightGBM
require positive curvature for the Newton leaf weights. The default Hessian is
therefore the Gauss-Newton form — the logistic curvature ``p(1-p)`` multiplied by
the focal weight of the observed class — which is positive by construction and is
what focal-loss boosting implementations use in practice::

    h = alpha_t * (1 - p_t)^gamma * p * (1 - p)

with ``alpha_t = alpha`` for y = 1 and ``1 - alpha`` for y = 0. Passing
``hessian='finite_difference'`` gives the exact (possibly negative) curvature for
diagnostics; it is not used for training.

Why it might not transfer: focal loss down-weights *easy* examples, and in a
clinical table an "easy" negative is often one whose labs are missing — so the
term systematically discounts exactly the rows whose missingness is informative.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from src.methods.backends import make_backend
from src.methods.base import BaseMethod, register_method

_P_FLOOR = 1e-7


def _prob(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    return np.clip(1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0))), _P_FLOOR, 1.0 - _P_FLOOR)


def focal_loss_value(y: np.ndarray, z: np.ndarray, alpha: float = 0.25, gamma: float = 2.0) -> np.ndarray:
    """Per-sample focal loss (for tests and diagnostics)."""
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    p = _prob(z)
    loss_pos = -alpha * (1.0 - p) ** gamma * np.log(p)
    loss_neg = -(1.0 - alpha) * p**gamma * np.log(1.0 - p)
    return y * loss_pos + (1.0 - y) * loss_neg


def focal_grad(y: np.ndarray, z: np.ndarray, alpha: float = 0.25, gamma: float = 2.0) -> np.ndarray:
    """dL/dz for the binary focal loss."""
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    p = _prob(z)
    grad_pos = alpha * (1.0 - p) ** gamma * (gamma * p * np.log(p) + p - 1.0)
    grad_neg = (1.0 - alpha) * p**gamma * (p - gamma * (1.0 - p) * np.log(1.0 - p))
    return y * grad_pos + (1.0 - y) * grad_neg


def focal_hess(
    y: np.ndarray,
    z: np.ndarray,
    alpha: float = 0.25,
    gamma: float = 2.0,
    method: str = "gauss_newton",
    eps: float = 1e-6,
    min_hess: float = 1e-6,
) -> np.ndarray:
    """Positive curvature for the focal loss.

    ``gauss_newton`` (default): ``alpha_t (1 - p_t)^gamma p (1 - p)``, positive
    everywhere and used for training.
    ``finite_difference``: exact ``d2L/dz2``; can be negative, for diagnostics.
    """
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    z = np.asarray(z, dtype=np.float64)
    if method == "finite_difference":
        grad_plus = focal_grad(y, z + eps, alpha, gamma)
        grad_minus = focal_grad(y, z - eps, alpha, gamma)
        return (grad_plus - grad_minus) / (2.0 * eps)
    if method != "gauss_newton":
        raise ValueError(f"unknown hessian method {method!r}")
    p = _prob(z)
    weight_pos = alpha * (1.0 - p) ** gamma
    weight_neg = (1.0 - alpha) * p**gamma
    hess = (y * weight_pos + (1.0 - y) * weight_neg) * p * (1.0 - p)
    return np.maximum(hess, min_hess)


class FocalObjective:
    """Objective callable shared by the XGBoost and LightGBM low-level APIs."""

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, auto_alpha: bool = False) -> None:
        if not 0.0 < float(alpha) < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        if float(gamma) < 0.0:
            raise ValueError("gamma must be >= 0")
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.auto_alpha = bool(auto_alpha)

    def resolved_alpha(self, y: np.ndarray) -> float:
        if self.auto_alpha:
            prevalence = float(np.mean(np.asarray(y, dtype=np.float64)))
            return float(min(max(1.0 - prevalence, 0.05), 0.95))
        return self.alpha

    def __call__(self, preds: Any, data: Any) -> tuple[np.ndarray, np.ndarray]:
        y = np.asarray(data.get_label(), dtype=np.float64).reshape(-1)
        z = np.asarray(preds, dtype=np.float64).reshape(-1)
        alpha = self.resolved_alpha(y)
        return focal_grad(y, z, alpha, self.gamma), focal_hess(y, z, alpha, self.gamma)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"FocalObjective(alpha={self.alpha}, gamma={self.gamma}, auto_alpha={self.auto_alpha})"


class FocalLossMethod(BaseMethod):
    """Gradient boosting with a focal-loss objective."""

    def __init__(
        self,
        backend: str = "xgboost",
        model_params: Mapping[str, Any] | None = None,
        seed: int = 0,
        n_jobs: int = 4,
        alpha: float = 0.25,
        gamma: float = 2.0,
        auto_alpha: bool = False,
        **_: Any,
    ) -> None:
        self.backend = backend
        self.model_params = dict(model_params or {})
        self.seed = int(seed)
        self.n_jobs = int(n_jobs)
        self.objective = FocalObjective(alpha=alpha, gamma=gamma, auto_alpha=auto_alpha)
        self.model = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "FocalLossMethod":
        self.model = make_backend(
            self.backend,
            self.model_params,
            seed=self.seed,
            n_jobs=self.n_jobs,
            custom_objective=self.objective,
        )
        self.model.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("fit has not been called")
        return self.model.predict_proba(X)


def build_focal_loss(**kwargs: Any) -> FocalLossMethod:
    """Focal loss (alpha-balanced, gamma-focusing)."""
    return FocalLossMethod(**kwargs)


register_method("focal_loss", build_focal_loss)
