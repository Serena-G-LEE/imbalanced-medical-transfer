"""Balanced bagging: every positive in every member, averaged probabilities."""

from __future__ import annotations

import unittest
from unittest import mock

import numpy as np

from src.methods.balanced_bagging import BalancedBaggingMethod


class _RecordingModel:
    instances: list["_RecordingModel"] = []

    def __init__(self, **kwargs):
        self.fit_y = None
        self.fit_X = None
        self.probability = 0.25
        _RecordingModel.instances.append(self)

    def fit(self, X, y):
        self.fit_X = np.asarray(X)
        self.fit_y = np.asarray(y)
        return self

    def predict_proba(self, X):
        return np.full(np.asarray(X).shape[0], self.probability)


def _factory(*args, **kwargs):
    model = _RecordingModel(**kwargs)
    model.probability = 0.2 + 0.1 * (len(_RecordingModel.instances) - 1) % 3
    return model


class TestBalancedBagging(unittest.TestCase):
    def setUp(self):
        _RecordingModel.instances.clear()
        rng = np.random.default_rng(0)
        self.X = rng.normal(size=(80, 3))
        self.y = np.r_[np.zeros(60, dtype=np.int8), np.ones(20, dtype=np.int8)]

    def test_each_member_sees_all_positives_and_a_negative_subsample(self):
        with mock.patch("src.methods.balanced_bagging.make_backend", _factory):
            BalancedBaggingMethod(n_estimators=4, ratio=1.0).fit(self.X, self.y)
        self.assertEqual(len(_RecordingModel.instances), 4)
        for member in _RecordingModel.instances:
            self.assertEqual(int(member.fit_y.sum()), 20)
            self.assertEqual(len(member.fit_y), 40)

    def test_ratio_scales_the_negative_draw(self):
        _RecordingModel.instances.clear()
        with mock.patch("src.methods.balanced_bagging.make_backend", _factory):
            BalancedBaggingMethod(n_estimators=2, ratio=0.5).fit(self.X, self.y)
        for member in _RecordingModel.instances:
            self.assertEqual(len(member.fit_y), 20 + 10)

    def test_members_draw_different_negatives(self):
        _RecordingModel.instances.clear()
        with mock.patch("src.methods.balanced_bagging.make_backend", _factory):
            BalancedBaggingMethod(n_estimators=3, ratio=1.0, seed=1).fit(self.X, self.y)
        # every member keeps all 20 positives, but the negative rows differ
        first_rows = [tuple(np.round(m.fit_X[m.fit_y == 0][0], 6).tolist()) for m in _RecordingModel.instances]
        self.assertGreater(len(set(first_rows)), 1)

    def test_probabilities_are_averaged(self):
        with mock.patch("src.methods.balanced_bagging.make_backend", _factory):
            method = BalancedBaggingMethod(n_estimators=3, ratio=1.0).fit(self.X, self.y)
            prob = method.predict_proba(self.X[:5])
        expected = np.mean([m.probability for m in _RecordingModel.instances])
        np.testing.assert_allclose(prob, expected)

    def test_requires_both_classes(self):
        y = np.zeros(10, dtype=np.int8)
        with self.assertRaises(ValueError):
            BalancedBaggingMethod(n_estimators=2).fit(np.zeros((10, 2)), y)

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            BalancedBaggingMethod(n_estimators=0)
        with self.assertRaises(ValueError):
            BalancedBaggingMethod(ratio=0.0)

    def test_predict_before_fit(self):
        with self.assertRaises(RuntimeError):
            BalancedBaggingMethod().predict_proba(np.zeros((2, 2)))


if __name__ == "__main__":
    unittest.main()
