"""Corruption mechanisms: realised rates, mechanisms, and side selection."""

from __future__ import annotations

import unittest

import numpy as np

from src.data.corruption import (
    apply_condition,
    condition_applies_to,
    inject_label_noise,
    inject_missing,
)


class TestMissingness(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)
        self.X = self.rng.normal(size=(2000, 8))

    def test_mcar_realised_rate_is_close_to_requested(self):
        X, audit = inject_missing(self.X, 0.25, np.random.default_rng(1), mechanism="mcar")
        self.assertAlmostEqual(audit["realised_rate"], 0.25, delta=0.02)
        self.assertGreater(np.isnan(X).sum(), 0)
        self.assertEqual(X.shape, self.X.shape)

    def test_zero_rate_is_a_no_op(self):
        X, audit = inject_missing(self.X, 0.0, np.random.default_rng(1))
        self.assertFalse(audit["applied"])
        np.testing.assert_array_equal(X, self.X)

    def test_selected_columns_only(self):
        X, _ = inject_missing(self.X, 0.5, np.random.default_rng(1), columns=[0, 2])
        untouched = np.delete(np.arange(self.X.shape[1]), [0, 2])
        np.testing.assert_array_equal(X[:, untouched], self.X[:, untouched])
        self.assertTrue(np.isnan(X[:, [0, 2]]).any())

    def test_no_row_becomes_entirely_missing(self):
        X, _ = inject_missing(self.X, 0.9, np.random.default_rng(2), min_observed=1)
        self.assertTrue(np.all(np.isfinite(X).any(axis=1)))

    def test_mar_concentrates_missingness_on_high_driver_values(self):
        driver = self.X[:, 0]
        X, _ = inject_missing(
            self.X, 0.3, np.random.default_rng(3), mechanism="mar", driver_index=0, slope=1.0
        )
        missing = np.isnan(X[:, 1])
        top = driver >= np.quantile(driver, 0.8)
        bottom = driver <= np.quantile(driver, 0.2)
        self.assertGreater(missing[top].mean(), missing[bottom].mean() + 0.1)

    def test_mar_falls_back_to_mcar_without_a_driver(self):
        X = self.X.copy()
        X[:, 0] = np.nan
        out, audit = inject_missing(X, 0.2, np.random.default_rng(4), mechanism="mar", driver_index=0)
        self.assertAlmostEqual(audit["realised_rate"], 0.2, delta=0.03)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            inject_missing(self.X, 1.5, np.random.default_rng(0))
        with self.assertRaises(ValueError):
            inject_missing(self.X, 0.2, np.random.default_rng(0), mechanism="magic")
        with self.assertRaises(ValueError):
            inject_missing(self.X, 0.2, np.random.default_rng(0), columns=[99])


class TestLabelNoise(unittest.TestCase):
    def test_symmetric_flips_exact_count(self):
        y = np.r_[np.zeros(80, dtype=np.int8), np.ones(20, dtype=np.int8)]
        noisy, audit = inject_label_noise(y, 0.10, np.random.default_rng(0), mode="symmetric")
        self.assertEqual(audit["n_flipped"], 10)
        self.assertEqual(int(np.sum(noisy != y)), 10)
        self.assertAlmostEqual(audit["positive_rate_before"], 0.2)

    def test_false_negative_only_touches_positives(self):
        y = np.r_[np.zeros(90, dtype=np.int8), np.ones(10, dtype=np.int8)]
        noisy, audit = inject_label_noise(y, 0.5, np.random.default_rng(0), mode="false_negative")
        self.assertEqual(int(np.sum((y == 0) & (noisy == 1))), 0)
        self.assertEqual(int(np.sum(noisy)), 5)
        self.assertEqual(audit["n_flipped"], 5)

    def test_false_positive_only_touches_negatives(self):
        y = np.r_[np.zeros(90, dtype=np.int8), np.ones(10, dtype=np.int8)]
        noisy, _ = inject_label_noise(y, 0.1, np.random.default_rng(0), mode="false_positive")
        self.assertEqual(int(np.sum((y == 1) & (noisy == 0))), 0)
        self.assertEqual(int(np.sum(noisy)), 19)

    def test_class_conditional_preserves_relative_damage(self):
        y = np.r_[np.zeros(1000, dtype=np.int8), np.ones(100, dtype=np.int8)]
        noisy, audit = inject_label_noise(y, 0.1, np.random.default_rng(0), mode="class_conditional")
        self.assertEqual(audit["n_flipped_pos"], 10)
        self.assertEqual(audit["n_flipped_neg"], 100)
        self.assertEqual(int(np.sum((y == 1) & (noisy == 0))), 10)
        self.assertEqual(int(np.sum((y == 0) & (noisy == 1))), 100)

    def test_symmetric_noise_is_prevalence_dependent(self):
        # documents why the finance config uses a minority-class definition
        y = np.r_[np.zeros(1000, dtype=np.int8), np.ones(10, dtype=np.int8)]
        noisy, audit = inject_label_noise(y, 0.05, np.random.default_rng(0), mode="symmetric")
        self.assertEqual(audit["n_flipped"], int(round(0.05 * len(y))))
        # almost every flip lands on the negative block, which is the whole point
        self.assertGreater(int(np.sum((y == 0) & (noisy == 1))), 0.9 * audit["n_flipped"])

    def test_zero_rate_is_a_no_op(self):
        y = np.array([0, 1, 1], dtype=np.int8)
        noisy, audit = inject_label_noise(y, 0.0, np.random.default_rng(0))
        np.testing.assert_array_equal(noisy, y)
        self.assertFalse(audit["applied"])

    def test_invalid_mode(self):
        with self.assertRaises(ValueError):
            inject_label_noise(np.array([0, 1]), 0.1, np.random.default_rng(0), mode="magic")


class TestConditions(unittest.TestCase):
    def test_apply_condition_combines_both_mechanisms(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(500, 5))
        y = (rng.random(500) < 0.2).astype(np.int8)
        condition = {"name": "combo", "missing_rate": 0.25, "label_noise": 0.1, "apply_to": "both"}
        X_out, y_out, audit = apply_condition(X, y, condition, rng)
        self.assertEqual(audit["condition"], "combo")
        self.assertAlmostEqual(audit["missing"]["realised_rate"], 0.25, delta=0.03)
        self.assertGreater(audit["label_noise"]["n_flipped"], 0)
        self.assertGreater(np.isnan(X_out).sum(), 0)
        self.assertNotEqual(float(y_out.mean()), float(y.mean()))

    def test_apply_condition_with_empty_condition_is_identity(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(20, 3))
        y = np.array([0, 1] * 10, dtype=np.int8)
        X_out, y_out, _ = apply_condition(X, y, {"name": "clean"}, rng)
        np.testing.assert_array_equal(X_out, X)
        np.testing.assert_array_equal(y_out, y)

    def test_side_mapping(self):
        case = {"missing_rate": 0.2, "apply_to": "test"}
        self.assertTrue(condition_applies_to(case, "test"))
        self.assertTrue(condition_applies_to(case, "val"))
        self.assertFalse(condition_applies_to(case, "train"))

        train_case = {"missing_rate": 0.2, "apply_to": "train"}
        self.assertTrue(condition_applies_to(train_case, "train"))
        self.assertFalse(condition_applies_to(train_case, "test"))

        both = {"missing_rate": 0.2, "apply_to": "both"}
        self.assertTrue(all(condition_applies_to(both, side) for side in ("train", "val", "test")))


if __name__ == "__main__":
    unittest.main()
