"""Focal-loss mathematics: gradient checked against the loss, Hessian positive."""

from __future__ import annotations

import unittest

import numpy as np

from src.methods.focal_loss import (
    FocalObjective,
    focal_grad,
    focal_hess,
    focal_loss_value,
)


class _FakeData:
    def __init__(self, y):
        self._y = np.asarray(y, dtype=np.float64)

    def get_label(self):
        return self._y


class TestGradient(unittest.TestCase):
    def test_matches_finite_difference_of_the_loss(self):
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, size=500).astype(float)
        z = rng.normal(scale=2.0, size=500)
        eps = 1e-6
        numeric = (focal_loss_value(y, z + eps) - focal_loss_value(y, z - eps)) / (2 * eps)
        analytic = focal_grad(y, z)
        self.assertLess(float(np.max(np.abs(numeric - analytic))), 1e-5)

    def test_reduces_to_weighted_cross_entropy(self):
        # gamma = 0 -> gradient of alpha-weighted logistic loss: alpha*(p - y)
        y = np.array([1.0, 0.0])
        z = np.array([0.3, -0.7])
        p = 1.0 / (1.0 + np.exp(-z))
        alpha_t = np.where(y == 1.0, 0.3, 0.7)
        np.testing.assert_allclose(focal_grad(y, z, alpha=0.3, gamma=0.0), alpha_t * (p - y), rtol=1e-9)

    def test_gradient_sign_is_sane(self):
        # a confidently wrong positive must push the score up (negative gradient
        # in the loss, so XGBoost's -g step increases z)
        self.assertLess(float(focal_grad(np.array([1.0]), np.array([-3.0]))[0]), 0.0)
        self.assertGreater(float(focal_grad(np.array([0.0]), np.array([-3.0]))[0]), 0.0)

    def test_zero_prevalence_alpha_does_not_nan(self):
        self.assertTrue(np.isfinite(focal_grad(np.ones(3), np.array([-1.0, 0.0, 1.0]), alpha=0.25, gamma=2.0)).all())


class TestLoss(unittest.TestCase):
    def test_value_at_zero_margin(self):
        value = focal_loss_value(np.array([1.0]), np.array([0.0]), alpha=1.0, gamma=0.0)[0]
        self.assertAlmostEqual(float(value), np.log(2.0), places=9)

    def test_focusing_reduces_easy_examples(self):
        easy = focal_loss_value(np.array([1.0]), np.array([6.0]), gamma=2.0)[0]
        hard = focal_loss_value(np.array([1.0]), np.array([-1.0]), gamma=2.0)[0]
        self.assertLess(float(easy), float(hard) * 1e-3)


class TestHessian(unittest.TestCase):
    def test_gauss_newton_is_strictly_positive(self):
        z = np.linspace(-10, 10, 101)
        for y_value in (0.0, 1.0):
            h = focal_hess(np.full_like(z, y_value), z)
            self.assertTrue(np.all(h > 0))

    def test_matches_exact_curvature_where_it_is_positive(self):
        # At a margin where the exact Hessian is positive the two should be close.
        z = np.array([-1.0, -0.5, 0.0])
        y = np.array([0.0, 1.0, 1.0])
        exact = focal_hess(y, z, method="finite_difference")
        approx = focal_hess(y, z)
        self.assertTrue(np.all(exact > 0))
        np.testing.assert_allclose(approx, exact, rtol=0.5, atol=0.05)

    def test_exact_curvature_can_be_negative(self):
        # Documents the known non-convexity that motivates the Gauss-Newton form.
        exact = focal_hess(np.array([0.0]), np.array([4.0]), method="finite_difference")
        self.assertLess(float(exact[0]), 0.0)

    def test_unknown_method_rejected(self):
        with self.assertRaises(ValueError):
            focal_hess(np.array([1.0]), np.array([0.0]), method="magic")


class TestObjective(unittest.TestCase):
    def test_callable_returns_gradient_and_hessian(self):
        y = np.array([0.0, 1.0, 1.0, 0.0])
        z = np.array([-0.5, 0.2, 1.5, -1.0])
        objective = FocalObjective(alpha=0.25, gamma=2.0)
        grad, hess = objective(z, _FakeData(y))
        np.testing.assert_allclose(grad, focal_grad(y, z, 0.25, 2.0))
        self.assertEqual(grad.shape, hess.shape)
        self.assertTrue(np.all(hess > 0))

    def test_auto_alpha_follows_prevalence(self):
        objective = FocalObjective(alpha=0.25, auto_alpha=True)
        self.assertAlmostEqual(objective.resolved_alpha(np.r_[np.zeros(90), np.ones(10)]), 0.9)

    def test_invalid_parameters(self):
        with self.assertRaises(ValueError):
            FocalObjective(alpha=0.0)
        with self.assertRaises(ValueError):
            FocalObjective(gamma=-1.0)

    def test_lightgbm_custom_objective_passes_via_params_without_fobj(self):
        import types
        from unittest import mock
        from src.methods.backends import LightGBMModel

        captured: dict[str, object] = {}

        def fake_train(params, train_set, num_boost_round=100):
            captured["params"] = params
            return object()

        fake_lgb = types.SimpleNamespace(
            Dataset=lambda data, label=None, free_raw_data=True: (data, label),
            train=fake_train,
        )
        obj = FocalObjective(alpha=0.25, gamma=2.0)
        model = LightGBMModel(n_estimators=5, custom_objective=obj)
        with mock.patch("src.methods.backends.optional_import", return_value=fake_lgb):
            model.fit(np.zeros((4, 2)), np.array([0, 1, 0, 1]))
        self.assertIs(captured["params"]["objective"], obj)


if __name__ == "__main__":
    unittest.main()
