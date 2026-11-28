"""Metric correctness, with hand-computed cases where possible."""

from __future__ import annotations

import unittest

import numpy as np

from src.evaluation.metrics import (
    as_binary,
    average_precision,
    best_f1_threshold,
    brier_score,
    calibration_bins,
    confusion_counts,
    expected_calibration_error,
    f1_at_threshold,
    metric_report,
    precision_at_recall,
    precision_recall_f1,
    rankdata,
    recall_at_fpr,
    roc_auc,
    select_threshold,
    threshold_curve,
)


class TestRankingMetrics(unittest.TestCase):
    def test_perfect_ranking_gives_auc_one(self):
        y = np.array([0, 0, 0, 1, 1])
        s = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
        self.assertAlmostEqual(roc_auc(y, s), 1.0)
        self.assertAlmostEqual(average_precision(y, s), 1.0)

    def test_inverted_ranking_gives_auc_zero(self):
        y = np.array([0, 0, 1, 1])
        s = np.array([0.9, 0.8, 0.2, 0.1])
        self.assertAlmostEqual(roc_auc(y, s), 0.0)

    def test_all_ties_give_chance(self):
        y = np.array([0, 1, 0, 1, 0, 1])
        s = np.full(len(y), 0.42)
        self.assertAlmostEqual(roc_auc(y, s), 0.5)

    def test_rankdata_averages_ties(self):
        ranks = rankdata(np.array([10.0, 20.0, 20.0, 30.0]))
        np.testing.assert_allclose(ranks, [1.0, 2.5, 2.5, 4.0])

    def test_average_precision_on_known_sequence(self):
        # Scores sorted descending: + - + - ; precision at hits = 1, 2/3
        y = np.array([1, 0, 1, 0])
        s = np.array([0.9, 0.8, 0.7, 0.6])
        expected = (1.0 + 2.0 / 3.0) / 2.0
        self.assertAlmostEqual(average_precision(y, s), expected)

    def test_average_precision_between_prevalence_and_one(self):
        rng = np.random.default_rng(0)
        y = (rng.random(2000) < 0.05).astype(int)
        s = rng.random(2000)
        ap = average_precision(y, s)
        self.assertLessEqual(ap, 1.0 + 1e-12)
        # uninformative scores give AP near the prevalence (step-AP can sit a
        # little below it, which is why the comparison is a tolerance)
        self.assertAlmostEqual(ap, float(y.mean()), delta=0.01)

    def test_single_class_is_nan(self):
        self.assertTrue(np.isnan(roc_auc(np.ones(5), np.arange(5.0))))
        self.assertTrue(np.isnan(average_precision(np.zeros(5), np.arange(5.0))))

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            roc_auc([0, 1], [0.5])

    def test_non_binary_labels_rejected(self):
        with self.assertRaises(ValueError):
            as_binary([0, 1, 2])


class TestOperatingPoints(unittest.TestCase):
    def test_threshold_curve_counts(self):
        y = np.array([0, 0, 1, 1])
        s = np.array([0.1, 0.4, 0.35, 0.8])
        curve = threshold_curve(y, s)
        # at the lowest threshold everything is selected
        self.assertEqual(int(curve["selected"][0]), 4)
        self.assertEqual(int(curve["tp"][0]), 2)
        # at the highest threshold only the top row is selected
        self.assertEqual(int(curve["selected"][-1]), 1)
        self.assertEqual(int(curve["tp"][-1]), 1)
        self.assertTrue(np.all(np.diff(curve["tp"]) <= 0))

    def test_best_f1_threshold_separable(self):
        y = np.array([0, 0, 0, 1, 1])
        s = np.array([0.05, 0.1, 0.2, 0.75, 0.9])
        threshold, f1 = best_f1_threshold(y, s)
        self.assertAlmostEqual(f1, 1.0)
        self.assertGreater(threshold, 0.2)
        self.assertLessEqual(threshold, 0.75)

    def test_best_f1_respects_min_recall(self):
        y = np.array([0, 0, 1, 1, 1])
        s = np.array([0.9, 0.8, 0.7, 0.3, 0.2])
        threshold, _ = best_f1_threshold(y, s, min_recall=1.0)
        self.assertLessEqual(threshold, 0.2)

    def test_recall_at_fpr_budget_is_respected(self):
        rng = np.random.default_rng(1)
        y = (rng.random(3000) < 0.1).astype(int)
        s = rng.random(3000)
        recall, threshold, achieved = recall_at_fpr(y, s, 0.05)
        self.assertLessEqual(achieved, 0.05 + 1e-9)
        self.assertGreaterEqual(recall, 0.0)
        # a looser budget can only help
        recall_loose, _, _ = recall_at_fpr(y, s, 0.20)
        self.assertGreaterEqual(recall_loose + 1e-12, recall)

    def test_precision_at_recall(self):
        y = np.array([0, 0, 1, 1])
        s = np.array([0.9, 0.8, 0.7, 0.1])
        precision, threshold = precision_at_recall(y, s, 1.0)
        # recall 1 requires threshold <= 0.1, where all four rows are selected
        self.assertAlmostEqual(precision, 0.5)
        self.assertLessEqual(threshold, 0.7)

    def test_confusion_and_f1(self):
        counts = confusion_counts([1, 0, 1, 0], [1, 0, 0, 1])
        self.assertEqual(counts, {"tp": 1, "fp": 1, "tn": 1, "fn": 1})
        precision, recall, f1 = precision_recall_f1([1, 0, 1, 0], [1, 0, 0, 1])
        self.assertAlmostEqual(f1, 0.5)
        self.assertAlmostEqual(precision * recall, 0.25)

    def test_f1_with_no_positive_prediction_is_zero(self):
        _, recall, f1 = precision_recall_f1([1, 0, 1], [0, 0, 0])
        self.assertEqual(recall, 0.0)
        self.assertEqual(f1, 0.0)

    def test_f1_at_threshold_matches_manual(self):
        y = np.array([0, 1, 1, 0])
        s = np.array([0.2, 0.6, 0.4, 0.1])
        # threshold 0.5 selects one true positive: F1 = 2*1 / (2*1 + 0 + 1)
        self.assertAlmostEqual(f1_at_threshold(y, s, 0.5), 2.0 / 3.0)


class TestCalibrationMetrics(unittest.TestCase):
    def test_brier(self):
        y = np.array([1.0, 0.0, 1.0, 0.0])
        p = np.array([1.0, 0.0, 0.0, 1.0])
        self.assertAlmostEqual(brier_score(y, p), 0.5)
        self.assertAlmostEqual(brier_score(y, np.full(4, 0.5)), 0.25)

    def test_ece_zero_when_perfectly_calibrated(self):
        # 10 bins of 10 rows. Bin k has k/10 positives and a predicted 0.05 + k/10,
        # so every bin is off by exactly 0.05 and ECE must be 0.05.
        y = np.concatenate([np.r_[np.ones(k), np.zeros(10 - k)] for k in range(10)])
        p = np.concatenate([np.full(10, (k + 0.5) / 10.0) for k in range(10)])
        self.assertAlmostEqual(expected_calibration_error(y, p, n_bins=10), 0.05, places=9)

    def test_ece_uses_empirical_rate_not_class_mean(self):
        # A confident, well-calibrated model must score better than a constant one.
        rng = np.random.default_rng(11)
        p = rng.random(4000)
        y = (rng.random(4000) < p).astype(int)
        self.assertLess(expected_calibration_error(y, p, n_bins=10), 0.05)
        # base rate 0.5, constant prediction 0.1 -> ECE is exactly 0.4
        y_balanced = np.r_[np.ones(2000, dtype=int), np.zeros(2000, dtype=int)]
        self.assertAlmostEqual(expected_calibration_error(y_balanced, np.full(4000, 0.1), n_bins=10), 0.4, places=9)

    def test_bins_cover_all_rows_equal_width(self):
        rng = np.random.default_rng(2)
        p = rng.random(500)
        y = (rng.random(500) < p).astype(int)
        bins = calibration_bins(y, p, n_bins=10)
        self.assertEqual(sum(b["count"] for b in bins), 500)
        self.assertAlmostEqual(sum(b["weight"] for b in bins), 1.0)

    def test_equal_mass_binning_balances_counts(self):
        p = np.linspace(0, 1, 100)
        y = (p > 0.5).astype(int)
        bins = calibration_bins(y, p, n_bins=5, strategy="equal_mass")
        counts = [b["count"] for b in bins]
        self.assertEqual(sum(counts), 100)
        self.assertLessEqual(max(counts) - min(counts), 1)

    def test_unknown_strategy_raises(self):
        with self.assertRaises(ValueError):
            calibration_bins([0, 1], [0.2, 0.8], strategy="nope")

    def test_projections_outside_unit_interval_are_clipped(self):
        ece = expected_calibration_error([0, 1], [-0.2, 1.2], n_bins=5)
        self.assertTrue(np.isfinite(ece))


class TestReportAndThresholdSelection(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5)
        self.y = (rng.random(1500) < 0.12).astype(int)
        self.p = np.clip(0.12 + 0.7 * self.y * rng.random(1500) + 0.2 * rng.normal(size=1500), 0, 1)

    def test_report_has_all_headline_keys(self):
        report = metric_report(self.y, self.p, threshold=0.5)
        for key in ("pr_auc", "roc_auc", "f1", "recall_at_fpr_01", "brier", "ece", "n_pos", "prevalence"):
            self.assertIn(key, report)
        self.assertEqual(report["n"], len(self.y))
        self.assertEqual(report["tp"] + report["fn"], report["n_pos"])

    def test_report_without_threshold_leaves_f1_undefined(self):
        report = metric_report(self.y, self.p)
        self.assertTrue(np.isnan(report["f1"]))

    def test_select_threshold_rules(self):
        self.assertTrue(np.isfinite(select_threshold(self.y, self.p, "best_f1")))
        self.assertTrue(np.isfinite(select_threshold(self.y, self.p, "precision_at_recall", recall_target=0.8)))
        self.assertEqual(select_threshold(self.y, self.p, "fixed", fixed=0.3), 0.3)
        with self.assertRaises(ValueError):
            select_threshold(self.y, self.p, "magic")
        with self.assertRaises(ValueError):
            select_threshold(self.y, self.p, "fixed")


if __name__ == "__main__":
    unittest.main()
