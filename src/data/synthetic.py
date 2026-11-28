"""Synthetic clinical-like tabular data, generated with NumPy only.

Purpose: exercise the whole pipeline (splits, preprocessing, methods, corruption
grid, reporting) with a known signal-to-noise ratio, so a plumbing bug is not
mistaken for a finding, and so the test suite needs no download. It is not a
clinical simulator and no scientific claim should rest on it.
"""

from __future__ import annotations

import numpy as np

from src.data.loaders import DatasetBundle


def make_synthetic(
    n_samples: int = 4000,
    n_features: int = 12,
    n_informative: int = 3,
    prevalence: float = 0.03,
    signal: float = 1.2,
    missing_rate: float = 0.10,
    label_noise: float = 0.0,
    seed: int = 7,
    age_shift: float = 0.0,
) -> DatasetBundle:
    """Generate a labelled table with configurable imbalance and missingness.

    Parameters
    ----------
    prevalence:
        Target fraction of positives (the latent score is thresholded at its own
        quantile, so the realised prevalence matches this exactly).
    signal:
        Weight on the informative block relative to unit-variance noise; smaller
        values make the task harder and ranking metrics collapse toward chance.
    missing_rate:
        MCAR missingness applied to the non-informative (laboratory-like) block.
    label_noise:
        Fraction of labels flipped at random, simulating mis-coded outcomes.
    age_shift:
        Adds a constant to the "age" feature so a MAR mechanism has something to
        depend on.
    """
    if not 0.0 < prevalence < 1.0:
        raise ValueError("prevalence must be in (0, 1)")
    if n_informative < 1 or n_informative > n_features:
        raise ValueError("n_informative must be between 1 and n_features")
    rng = np.random.default_rng(seed)
    n = int(n_samples)

    X = rng.normal(size=(n, n_features))
    # Make the last block look like correlated labs (shared patient-level factor).
    patient_factor = rng.normal(size=(n, 1))
    tail = slice(max(n_informative, 3), n_features)
    if n_features > max(n_informative, 3):
        X[:, tail] = 0.7 * patient_factor + 0.7 * rng.normal(size=(n, n_features - max(n_informative, 3)))

    weights = np.zeros(n_features)
    weights[:n_informative] = rng.uniform(0.6, 1.0, size=n_informative)
    latent = signal * (X @ weights) + 0.8 * rng.normal(size=n)
    cut = np.quantile(latent, 1.0 - prevalence)
    y = (latent >= cut).astype(np.int8)

    if missing_rate > 0 and n_features > n_informative:
        columns = list(range(n_informative, n_features))
        mask = rng.random((n, len(columns))) < float(missing_rate)
        X[:, columns] = np.where(mask, np.nan, X[:, columns])

    if label_noise > 0:
        n_flip = int(round(label_noise * n))
        if n_flip:
            flip = rng.choice(n, size=n_flip, replace=False)
            y[flip] = 1 - y[flip]

    names = [f"x{i}" for i in range(n_features)]
    names[0] = "age"
    X[:, 0] = X[:, 0] * 15.0 + 60.0 + float(age_shift)

    return DatasetBundle(
        name="synthetic",
        X=X,
        y=y,
        feature_names=names,
        groups=None,
        time_index=None,
        categorical_mask=np.zeros(n_features, dtype=bool),
        meta={
            "generator": "src.data.synthetic.make_synthetic",
            "seed": int(seed),
            "requested_prevalence": float(prevalence),
            "signal": float(signal),
            "missing_rate_requested": float(missing_rate),
            "label_noise_requested": float(label_noise),
            "informative_features": names[:n_informative],
        },
    )
