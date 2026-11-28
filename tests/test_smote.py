"""SMOTE: interpolation geometry, counts, determinism, and fold isolation."""

from __future__ import annotations

import unittest
from unittest import mock

import numpy as np

from src.methods.smote import SMOTEMethod, Standardiser, _knn_within_minority, smote_oversample


class _RecordingModel:
    """Stand-in backend that records what it was trained on."""

    instances: list["_RecordingModel"] = []

    def __init__(self, **kwargs):
        self.fit_X = None
        self.fit_y = None
        self.predict_X = None
        _RecordingModel.instances.append(self)

    def fit(self, X, y):
        self.fit_X = np.asarray(X)
        self.fit_y = np.asarray(y)
        return self

    def predict_proba(self, X):
        self.predict_X = np.asarray(X)
        return np.full(np.asarray(X).shape[0], 0.3)


class TestOversampling(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.X = np.vstack([rng.normal(size=(100, 3)), rng.normal(loc=2.0, size=(10, 3))])
        self.y = np.r_[np.zeros(100, dtype=np.int8), np.ones(10, dtype=np.int8)]

    def test_balanced_ratio_reaches_equal_counts(self):
        X_res, y_res, audit = smote_oversample(self.X, self.y, sampling_ratio=1.0, rng=np.random.default_rng(1))
        self.assertEqual(int(y_res.sum()), 100)
        self.assertEqual(len(y_res) - int(y_res.sum()), 100)
        self.assertEqual(audit["n_synthetic"], 90.0)

    def test_partial_ratio(self):
        X_res, y_res, _ = smote_oversample(self.X, self.y, sampling_ratio=0.5, rng=np.random.default_rng(1))
        self.assertEqual(int(y_res.sum()), 50)

    def test_synthetic_points_lie_within_the_minority_hull(self):
        X_min = self.X[self.y == 1]
        X_res, y_res, _ = smote_oversample(self.X, self.y, sampling_ratio=1.0, rng=np.random.default_rng(2))
        synthetic = X_res[len(self.X) :]
        self.assertEqual(len(synthetic), 90)
        low = X_min.min(axis=0) - 1e-9
        high = X_min.max(axis=0) + 1e-9
        self.assertTrue(np.all(synthetic >= low) and np.all(synthetic <= high))

    def test_original_rows_are_preserved_in_order(self):
        X_res, y_res, _ = smote_oversample(self.X, self.y, sampling_ratio=1.0, rng=np.random.default_rng(3))
        np.testing.assert_array_equal(X_res[: len(self.X)], self.X)
        np.testing.assert_array_equal(y_res[: len(self.y)], self.y)

    def test_deterministic_with_seed(self):
        a, _, _ = smote_oversample(self.X, self.y, sampling_ratio=1.0, rng=np.random.default_rng(9))
        b, _, _ = smote_oversample(self.X, self.y, sampling_ratio=1.0, rng=np.random.default_rng(9))
        np.testing.assert_array_equal(a, b)
        c, _, _ = smote_oversample(self.X, self.y, sampling_ratio=1.0, rng=np.random.default_rng(10))
        self.assertFalse(np.array_equal(a, c))

    def test_neighbour_count_is_clamped_for_tiny_minority(self):
        X = np.array([[0.0], [1.0], [4.0], [5.0], [6.0], [7.0]])
        y = np.array([0, 0, 0, 0, 1, 1], dtype=np.int8)
        X_res, y_res, audit = smote_oversample(X, y, k_neighbors=10, sampling_ratio=1.0, rng=np.random.default_rng(0))
        self.assertEqual(audit["k_neighbors_used"], 1)
        self.assertEqual(int(y_res.sum()), 4)

    def test_single_minority_row_is_returned_unchanged(self):
        X = np.array([[0.0], [1.0], [2.0]])
        y = np.array([0, 0, 1], dtype=np.int8)
        X_res, y_res, audit = smote_oversample(X, y, sampling_ratio=1.0)
        self.assertEqual(len(X_res), 3)
        self.assertEqual(audit["n_synthetic"], 0.0)

    def test_invalid_ratio_rejected(self):
        with self.assertRaises(ValueError):
            smote_oversample(self.X, self.y, sampling_ratio=0.0)

    def test_knn_excludes_self(self):
        X = np.array([[0.0, 0.0], [1.0, 0.0], [10.0, 0.0]])
        neighbours = _knn_within_minority(X, k=2)
        self.assertNotIn(0, neighbours[0].tolist())


class TestStandardiser(unittest.TestCase):
    def test_matches_numpy(self):
        X = np.array([[1.0, 10.0], [3.0, 30.0]])
        out = Standardiser().fit(X).transform(X)
        np.testing.assert_allclose(out, (X - X.mean(axis=0)) / X.std(axis=0))

    def test_transform_before_fit(self):
        with self.assertRaises(RuntimeError):
            Standardiser().transform(np.zeros((2, 2)))


class TestSMOTEMethodIsFoldLocal(unittest.TestCase):
    def test_model_trains_on_synthetic_rows_and_predicts_on_scaled_input(self):
        _RecordingModel.instances.clear()
        rng = np.random.default_rng(4)
        X = rng.normal(size=(60, 4))
        y = (rng.random(60) < 0.2).astype(np.int8)
        with mock.patch("src.methods.smote.make_backend", lambda *a, **k: _RecordingModel(**k)):
            method = SMOTEMethod(seed=0, sampling_ratio=1.0).fit(X, y)
            prob = method.predict_proba(np.zeros((5, 4)))
        model = _RecordingModel.instances[-1]
        self.assertGreater(len(model.fit_X), len(X))
        self.assertEqual(int(np.sum(model.fit_y == 1)), int(np.sum(model.fit_y == 0)))
        self.assertEqual(model.fit_X.shape[1], 4)
        self.assertEqual(prob.shape, (5,))

    def test_scaler_is_fitted_on_the_training_matrix_only(self):
        rng = np.random.default_rng(5)
        X = rng.normal(size=(40, 2))
        y = np.r_[np.zeros(32, dtype=np.int8), np.ones(8, dtype=np.int8)]
        with mock.patch("src.methods.smote.make_backend", lambda *a, **k: _RecordingModel(**k)):
            method = SMOTEMethod(seed=1, scale=True).fit(X, y)
        np.testing.assert_allclose(method.scaler.mean_, X.mean(axis=0))


if __name__ == "__main__":
    unittest.main()
