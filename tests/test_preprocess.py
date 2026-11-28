"""Preprocessing must be fitted on training rows and never learn at transform time."""

from __future__ import annotations

import unittest

import numpy as np

from src.data.preprocess import FoldPreprocessor


class TestImputation(unittest.TestCase):
    def test_median_comes_from_training_rows_only(self):
        train = np.array([[1.0, np.nan], [3.0, 2.0], [5.0, 4.0]])
        pre = FoldPreprocessor(add_missing_indicators=False).fit(train)
        # median of column 1 on train = 3.0
        np.testing.assert_allclose(pre.medians_, [3.0, 3.0])
        # an extreme value in the "test" row must not move the fill value
        out = pre.transform(np.array([[np.nan, np.nan], [1e9, np.nan]]))
        self.assertEqual(out[0, 0], 3.0)
        self.assertEqual(out[1, 0], 1e9)
        self.assertEqual(out[0, 1], 3.0)

    def test_all_nan_column_falls_back_to_zero(self):
        train = np.array([[np.nan, 1.0], [np.nan, 3.0]])
        pre = FoldPreprocessor(add_missing_indicators=False).fit(train)
        np.testing.assert_allclose(pre.transform(train)[:, 0], [0.0, 0.0])

    def test_infinities_are_treated_as_missing(self):
        train = np.array([[1.0], [np.inf], [3.0]])
        pre = FoldPreprocessor(add_missing_indicators=True).fit(train)
        self.assertEqual(pre.indicator_columns_.tolist(), [0])
        out = pre.transform(np.array([[np.inf]]))
        self.assertEqual(out[0, 0], 2.0)
        self.assertEqual(out[0, 1], 1.0)


class TestIndicators(unittest.TestCase):
    def test_indicator_only_for_columns_missing_in_training(self):
        train = np.array([[1.0, 5.0], [2.0, np.nan], [3.0, 7.0]])
        pre = FoldPreprocessor(add_missing_indicators=True).fit(train)
        self.assertEqual(pre.indicator_columns_.tolist(), [1])
        out = pre.transform(np.array([[10.0, np.nan], [11.0, 8.0]]))
        self.assertEqual(out.shape, (2, 3))
        self.assertEqual(out[0, 2], 1.0)
        self.assertEqual(out[1, 2], 0.0)

    def test_disabling_indicators(self):
        train = np.array([[1.0, np.nan]])
        pre = FoldPreprocessor(add_missing_indicators=False).fit(train)
        self.assertEqual(pre.transform(train).shape, (1, 2))

    def test_feature_names_out(self):
        train = np.array([[1.0, np.nan]])
        pre = FoldPreprocessor().fit(train)
        self.assertEqual(pre.feature_names_out(["a", "b"]), ["a", "b", "b_missing"])

    def test_unseen_missing_column_at_transform_time(self):
        train = np.array([[1.0, 2.0], [3.0, 4.0]])  # nothing missing
        pre = FoldPreprocessor(add_missing_indicators=True).fit(train)
        self.assertEqual(pre.n_features_out_, 2)
        out = pre.transform(np.array([[np.nan, 4.0]]))
        # no indicator column was created for a column complete in training,
        # so the value is imputed but not flagged — documented behaviour
        self.assertEqual(out.shape, (1, 2))
        self.assertEqual(out[0, 0], 2.0)


class TestScaling(unittest.TestCase):
    def test_standardisation_uses_training_statistics(self):
        train = np.array([[0.0], [2.0], [4.0]])
        pre = FoldPreprocessor(add_missing_indicators=False, scale=True).fit(train)
        out = pre.transform(train)
        self.assertAlmostEqual(float(out.mean()), 0.0, places=9)
        self.assertAlmostEqual(float(out.std()), 1.0, places=9)
        test_out = pre.transform(np.array([[100.0]]))
        self.assertAlmostEqual(float(test_out[0, 0]), (100.0 - 2.0) / np.std(train, ddof=0), places=9)

    def test_constant_column_is_not_divided_by_zero(self):
        train = np.array([[5.0], [5.0]])
        pre = FoldPreprocessor(add_missing_indicators=False, scale=True).fit(train)
        self.assertEqual(float(pre.transform(train)[0, 0]), 0.0)

    def test_transform_does_not_refit(self):
        train = np.array([[1.0], [2.0], [np.nan]])
        pre = FoldPreprocessor(add_missing_indicators=False).fit(train)
        before = pre.medians_.copy()
        pre.transform(np.array([[1e6], [1e6]]))
        np.testing.assert_array_equal(before, pre.medians_)


class TestGuards(unittest.TestCase):
    def test_transform_before_fit_raises(self):
        with self.assertRaises(RuntimeError):
            FoldPreprocessor().transform(np.zeros((2, 2)))

    def test_wrong_feature_count_raises(self):
        pre = FoldPreprocessor().fit(np.zeros((3, 4)))
        with self.assertRaises(ValueError):
            pre.transform(np.zeros((3, 5)))

    def test_negative_indicator_rate_rejected(self):
        with self.assertRaises(ValueError):
            FoldPreprocessor(min_indicator_rate=-0.1)


if __name__ == "__main__":
    unittest.main()
