"""Aggregation, bootstrap intervals and multiplicity correction."""

from __future__ import annotations

import unittest

import numpy as np

from src.evaluation.metrics import average_precision
from src.evaluation.stats import (
    bootstrap_ci,
    holm_adjust,
    mean_std,
    paired_bootstrap_diff,
    percentile_interval,
    summarize_runs,
)


class TestAggregation(unittest.TestCase):
    def test_mean_std_ignores_nan(self):
        mean, std, n = mean_std([1.0, 2.0, float("nan"), 3.0])
        self.assertAlmostEqual(mean, 2.0)
        self.assertAlmostEqual(std, 1.0)
        self.assertEqual(n, 3)

    def test_single_value_has_no_std(self):
        mean, std, n = mean_std([5.0])
        self.assertEqual(mean, 5.0)
        self.assertTrue(np.isnan(std))
        self.assertEqual(n, 1)

    def test_all_nan(self):
        mean, std, n = mean_std([float("nan")])
        self.assertTrue(np.isnan(mean))
        self.assertEqual(n, 0)

    def test_percentile_interval_brackets_the_mean(self):
        values = np.arange(100, dtype=float)
        lo, hi = percentile_interval(values, alpha=0.05)
        self.assertLess(lo, values.mean())
        self.assertGreater(hi, values.mean())

    def test_summarize_runs(self):
        summary = summarize_runs([0.5, 0.6, 0.7])
        self.assertAlmostEqual(summary["mean"], 0.6)
        self.assertEqual(summary["n"], 3)
        self.assertLess(summary["ci_lo"], summary["ci_hi"])


class TestBootstrap(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.y = (rng.random(3000) < 0.1).astype(int)
        self.good = np.clip(0.1 + 0.6 * self.y + 0.3 * rng.random(3000), 0, 1)
        self.bad = rng.random(3000)

    def test_interval_contains_the_point_estimate(self):
        result = bootstrap_ci(self.y, self.good, average_precision, n_boot=200, seed=1)
        self.assertAlmostEqual(result["point"], average_precision(self.y, self.good))
        self.assertLessEqual(result["lo"], result["point"])
        self.assertGreaterEqual(result["hi"], result["point"])

    def test_better_model_has_higher_point_estimate(self):
        good = bootstrap_ci(self.y, self.good, average_precision, n_boot=100, seed=2)
        bad = bootstrap_ci(self.y, self.bad, average_precision, n_boot=100, seed=2)
        self.assertGreater(good["point"], bad["point"])

    def test_paired_difference_detects_clear_improvement(self):
        result = paired_bootstrap_diff(self.y, self.good, self.bad, average_precision, n_boot=200, seed=3)
        self.assertGreater(result["diff"], 0.0)
        self.assertLess(result["p_value"], 0.05)

    def test_paired_difference_of_identical_scores_is_zero(self):
        result = paired_bootstrap_diff(self.y, self.good, self.good, average_precision, n_boot=100, seed=4)
        self.assertAlmostEqual(result["diff"], 0.0)
        self.assertEqual(result["p_value"], 1.0)

    def test_length_mismatch(self):
        with self.assertRaises(ValueError):
            bootstrap_ci([0, 1], [0.2], average_precision)


class TestHolm(unittest.TestCase):
    def test_adjustment_is_monotone_and_bounded(self):
        adjusted = holm_adjust([0.001, 0.02, 0.04])
        self.assertTrue(all(0.0 <= value <= 1.0 for value in adjusted))
        self.assertLessEqual(adjusted[0], adjusted[1])
        self.assertLessEqual(adjusted[1], adjusted[2])

    def test_single_p_value_is_unchanged(self):
        self.assertAlmostEqual(holm_adjust([0.03])[0], 0.03)

    def test_empty(self):
        self.assertEqual(holm_adjust([]), [])


if __name__ == "__main__":
    unittest.main()
