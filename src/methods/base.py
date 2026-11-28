"""Method registry.

A method is anything with ``fit(X, y)`` and ``predict_proba(X)``; the runner does
not care whether it wraps a booster, resamples the training set, or is the dummy
scorer used by the tests. Registration is by name so a config selects a method
with a string and ``--list-methods`` can print what exists.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping

import numpy as np


class BaseMethod:
    """Common interface. Subclasses must implement both methods."""

    name: str = "base"
    #: Human-readable one-liner used by ``--list-methods``.
    description: str = ""

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BaseMethod":  # pragma: no cover - interface
        raise NotImplementedError

    def predict_proba(self, X: np.ndarray) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"{self.__class__.__name__}(name={self.name!r})"


MethodBuilder = Callable[..., BaseMethod]
_BUILDERS: dict[str, MethodBuilder] = {}
#: Whether a method needs a gradient-boosting backend (false for test doubles).
_REQUIRES_BACKEND: dict[str, bool] = {}


def register_method(name: str, builder: MethodBuilder, requires_backend: bool = True) -> None:
    """Register a method factory by name.

    ``requires_backend=False`` marks a method that brings its own estimator
    (used by the test doubles), so the runner will not pre-flight a booster for it.
    """
    key = str(name).strip().lower()
    if not key:
        raise ValueError("method name must not be empty")
    _BUILDERS[key] = builder
    _REQUIRES_BACKEND[key] = bool(requires_backend)


def method_requires_backend(name: str) -> bool:
    key = str(name).strip().lower()
    if key not in _BUILDERS:
        raise KeyError(f"unknown method {name!r}")
    return _REQUIRES_BACKEND.get(key, True)


def available_methods() -> dict[str, str]:
    """Name -> description of every registered method."""
    return {
        name: (getattr(builder, "__doc__", "") or "").strip().split("\n")[0]
        for name, builder in sorted(_BUILDERS.items())
    }


def build_method(
    spec: Mapping[str, Any],
    model_params: Mapping[str, Any] | None = None,
    seed: int = 0,
    n_jobs: int = 4,
) -> BaseMethod:
    """Instantiate a method from its config block.

    ``spec`` looks like ``{"name": "smote", "backend": "xgboost", "params": {...}}``.
    ``model_params`` are the backend hyper-parameters shared by every method of
    that backend, so a comparison changes the imbalance treatment, not the tuned
    model capacity.
    """
    name = str(spec.get("name", "")).strip().lower()
    if name not in _BUILDERS:
        raise KeyError(f"unknown method {name!r}; choose from {', '.join(sorted(_BUILDERS))}")
    params = dict(spec.get("params") or {})
    method = _BUILDERS[name](
        backend=str(spec.get("backend", "xgboost")),
        model_params=dict(model_params or {}),
        seed=int(spec.get("seed", seed)),
        n_jobs=int(spec.get("n_jobs", n_jobs)),
        **params,
    )
    method.name = str(spec.get("label") or name)
    return method


def load_builtin_methods() -> None:
    """Import the method modules so their builders register."""
    from src.methods import balanced_bagging, baseline, class_weight, focal_loss, smote  # noqa: F401
