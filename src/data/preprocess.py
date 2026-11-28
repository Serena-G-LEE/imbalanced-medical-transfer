"""Fold-wise preprocessing that cannot leak.

Everything that is *learned* — the imputation value, the scale — is fitted on the
training rows of a fold and applied unchanged to validation and test rows. The
class only stores those training statistics; :meth:`transform` never updates
them, which is the property the unit tests check directly.

Missing values stay ``NaN`` in a :class:`~src.data.loaders.DatasetBundle` until
this stage, and the fact that a value is missing is itself kept: for every
column that is incomplete in the training data, a companion indicator column is
appended. In clinical tables the indicator is often the informative part (a lab
that was not ordered says something about the patient), which is exactly why the
financial recipes being benchmarked here often fail.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


class FoldPreprocessor:
    """Median imputation (+ missing indicators) and optional standardisation."""

    def __init__(
        self,
        add_missing_indicators: bool = True,
        scale: bool = False,
        min_indicator_rate: float = 0.0,
    ) -> None:
        if min_indicator_rate < 0:
            raise ValueError("min_indicator_rate must be >= 0")
        self.add_missing_indicators = bool(add_missing_indicators)
        self.scale = bool(scale)
        self.min_indicator_rate = float(min_indicator_rate)
        self.medians_: np.ndarray | None = None
        self.indicator_columns_: np.ndarray | None = None
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.n_features_in_: int = 0

    # -- fitting ---------------------------------------------------------
    def fit(self, X: np.ndarray) -> "FoldPreprocessor":
        X = self._as_matrix(X)
        self.n_features_in_ = X.shape[1]
        with np.errstate(invalid="ignore"):
            medians = np.nanmedian(X, axis=0) if X.shape[0] else np.zeros(self.n_features_in_)
        medians = np.asarray(medians, dtype=np.float64)
        medians = np.where(np.isfinite(medians), medians, 0.0)
        self.medians_ = medians

        rates = np.mean(~np.isfinite(X), axis=0) if X.shape[0] else np.zeros(self.n_features_in_)
        if self.add_missing_indicators:
            self.indicator_columns_ = np.flatnonzero(rates > self.min_indicator_rate)
        else:
            self.indicator_columns_ = np.zeros(0, dtype=np.int64)

        filled = self._impute(X)
        if self.scale and filled.shape[0] > 0:
            mean = filled.mean(axis=0)
            std = filled.std(axis=0)
            std = np.where(std > 1e-12, std, 1.0)
        else:
            mean = np.zeros(filled.shape[1])
            std = np.ones(filled.shape[1])
        self.mean_ = mean
        self.std_ = std
        return self

    # -- applying --------------------------------------------------------
    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.medians_ is None or self.indicator_columns_ is None:
            raise RuntimeError("FoldPreprocessor.transform called before fit")
        X = self._as_matrix(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"expected {self.n_features_in_} features, got {X.shape[1]}")
        filled = self._impute(X)
        if self.indicator_columns_.size:
            indicators = (~np.isfinite(X[:, self.indicator_columns_])).astype(np.float64)
            filled = np.hstack([filled, indicators])
        if self.scale:
            filled = (filled - self.mean_) / self.std_
        return filled

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    # -- helpers ---------------------------------------------------------
    @staticmethod
    def _as_matrix(X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        if arr.ndim != 2:
            raise ValueError(f"X must be 2-D, got shape {arr.shape}")
        arr = np.where(np.isfinite(arr), arr, np.nan)
        return arr

    def _impute(self, X: np.ndarray) -> np.ndarray:
        assert self.medians_ is not None
        filled = X.copy()
        rows, cols = np.where(~np.isfinite(filled))
        if rows.size:
            filled[rows, cols] = self.medians_[cols]
        return filled

    def feature_names_out(self, names: Sequence[str]) -> list[str]:
        names = list(names)
        if self.indicator_columns_ is None:
            return names
        extra = [f"{names[j]}_missing" for j in self.indicator_columns_]
        return names + extra

    @property
    def n_features_out_(self) -> int:
        if self.indicator_columns_ is None:
            raise RuntimeError("FoldPreprocessor has not been fitted")
        return int(self.n_features_in_ + self.indicator_columns_.size)
