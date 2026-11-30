"""Model backends. XGBoost and LightGBM are imported inside ``fit`` only.

Both wrappers expose the same two methods — ``fit(X, y)`` and
``predict_proba(X)`` — and both train through the low-level API, which keeps
behaviour identical across library versions and lets a custom objective (focal
loss) be plugged in without relying on the scikit-learn estimator wrappers.

Probabilities are always produced as ``sigmoid(raw margin)`` here, so a custom
objective and the default logistic objective cannot drift apart in how the score
is turned into a probability.
"""

from __future__ import annotations

import inspect
from typing import Any, Callable, Mapping

import numpy as np

from src.utils.imports import optional_import

DEFAULT_XGBOOST_PARAMS: dict[str, Any] = {
    "objective": "binary:logistic",
    "eval_metric": "aucpr",
    "tree_method": "hist",
    "max_depth": 4,
    "eta": 0.05,
    "subsample": 0.9,
    "colsample_bytree": 0.8,
    "min_child_weight": 1.0,
    "reg_lambda": 1.0,
}

DEFAULT_LIGHTGBM_PARAMS: dict[str, Any] = {
    "objective": "binary",
    "metric": "average_precision",
    "num_leaves": 31,
    "learning_rate": 0.05,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.9,
    "bagging_freq": 1,
    "min_data_in_leaf": 20,
    "verbosity": -1,
}

BACKENDS = ("xgboost", "lightgbm")


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


class XGBoostModel:
    """Thin wrapper around ``xgboost.train``."""

    name = "xgboost"

    def __init__(
        self,
        params: Mapping[str, Any] | None = None,
        n_estimators: int = 300,
        seed: int = 0,
        n_jobs: int = 4,
        custom_objective: Callable[..., Any] | None = None,
        scale_pos_weight: float | None = None,
    ) -> None:
        self.params = dict(params or {})
        self.n_estimators = int(n_estimators)
        self.seed = int(seed)
        self.n_jobs = int(n_jobs)
        self.custom_objective = custom_objective
        self.scale_pos_weight = scale_pos_weight
        self.booster_: Any = None

    def _resolved_params(self) -> dict[str, Any]:
        params = dict(DEFAULT_XGBOOST_PARAMS)
        params.update(self.params)
        params["seed"] = self.seed
        params["nthread"] = self.n_jobs
        if self.scale_pos_weight is not None:
            params["scale_pos_weight"] = float(self.scale_pos_weight)
        if self.custom_objective is not None:
            # The custom objective supplies the gradients; the objective string
            # only determines the prediction link (sigmoid), which we apply.
            params["disable_default_eval_metric"] = 1
            params.pop("eval_metric", None)
        return params

    def fit(self, X: np.ndarray, y: np.ndarray) -> "XGBoostModel":
        xgb = optional_import("xgboost", purpose="the XGBoost backend")
        dtrain = xgb.DMatrix(np.asarray(X, dtype=np.float64), label=np.asarray(y, dtype=np.float64), nthread=self.n_jobs)
        self.booster_ = xgb.train(
            self._resolved_params(),
            dtrain,
            num_boost_round=self.n_estimators,
            obj=self.custom_objective,
        )
        return self

    def predict_margin(self, X: np.ndarray) -> np.ndarray:
        if self.booster_ is None:
            raise RuntimeError("XGBoostModel.fit has not been called")
        xgb = optional_import("xgboost", purpose="the XGBoost backend")
        dmatrix = xgb.DMatrix(np.asarray(X, dtype=np.float64), nthread=self.n_jobs)
        return np.asarray(self.booster_.predict(dmatrix, output_margin=True), dtype=np.float64)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return sigmoid(self.predict_margin(X))


class LightGBMModel:
    """Thin wrapper around ``lightgbm.train``."""

    name = "lightgbm"

    def __init__(
        self,
        params: Mapping[str, Any] | None = None,
        n_estimators: int = 300,
        seed: int = 0,
        n_jobs: int = 4,
        custom_objective: Callable[..., Any] | None = None,
        scale_pos_weight: float | None = None,
    ) -> None:
        self.params = dict(params or {})
        self.n_estimators = int(n_estimators)
        self.seed = int(seed)
        self.n_jobs = int(n_jobs)
        self.custom_objective = custom_objective
        self.scale_pos_weight = scale_pos_weight
        self.booster_: Any = None

    def _resolved_params(self) -> dict[str, Any]:
        params = dict(DEFAULT_LIGHTGBM_PARAMS)
        params.update(self.params)
        params.setdefault("seed", self.seed)
        params["num_threads"] = self.n_jobs
        params["verbose"] = -1
        if self.scale_pos_weight is not None:
            params["scale_pos_weight"] = float(self.scale_pos_weight)
        return params

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LightGBMModel":
        lgb = optional_import("lightgbm", purpose="the LightGBM backend")
        dataset = lgb.Dataset(np.asarray(X, dtype=np.float64), label=np.asarray(y, dtype=np.float64), free_raw_data=True)
        params = self._resolved_params()
        kwargs: dict[str, Any] = {}
        if self.custom_objective is not None:
            if "fobj" in inspect.signature(lgb.train).parameters:
                kwargs["fobj"] = self.custom_objective
            else:
                params["objective"] = self.custom_objective
        self.booster_ = lgb.train(params, dataset, num_boost_round=self.n_estimators, **kwargs)
        return self

    def predict_margin(self, X: np.ndarray) -> np.ndarray:
        if self.booster_ is None:
            raise RuntimeError("LightGBMModel.fit has not been called")
        raw = self.booster_.predict(np.asarray(X, dtype=np.float64), raw_score=True)
        return np.asarray(raw, dtype=np.float64).reshape(-1)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return sigmoid(self.predict_margin(X))


def make_backend(
    name: str,
    model_params: Mapping[str, Any] | None = None,
    seed: int = 0,
    n_jobs: int = 4,
    custom_objective: Callable[..., Any] | None = None,
    scale_pos_weight: float | None = None,
):
    """Build a backend by name. Model params may carry ``n_estimators``."""
    name = str(name).lower()
    params = dict(model_params or {})
    n_estimators = int(params.pop("n_estimators", 300))
    if name == "xgboost":
        return XGBoostModel(
            params=params,
            n_estimators=n_estimators,
            seed=seed,
            n_jobs=n_jobs,
            custom_objective=custom_objective,
            scale_pos_weight=scale_pos_weight,
        )
    if name == "lightgbm":
        return LightGBMModel(
            params=params,
            n_estimators=n_estimators,
            seed=seed,
            n_jobs=n_jobs,
            custom_objective=custom_objective,
            scale_pos_weight=scale_pos_weight,
        )
    raise ValueError(f"unknown backend {name!r}; choose from {BACKENDS}")
