"""Split integrity: no group leakage, class balance, chronology, determinism."""

from __future__ import annotations

import unittest

import numpy as np

from src.data.split import (
    assert_no_group_leakage,
    describe_folds,
    inner_split,
    make_folds,
)


def _toy(n=400, prevalence=0.15, n_groups=80, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < prevalence).astype(np.int8)
    groups = rng.integers(0, n_groups, size=n)
    return y, groups


class TestStratifiedFolds(unittest.TestCase):
    def test_partition_is_complete_and_disjoint(self):
        y, _ = _toy()
        folds = make_folds(y, n_splits=4, seed=1, scheme="stratified")
        self.assertEqual(len(folds), 4)
        test_indices = np.concatenate([te for _, te in folds])
        self.assertEqual(sorted(test_indices.tolist()), list(range(len(y))))
        for train, test in folds:
            self.assertEqual(len(np.intersect1d(train, test)), 0)
            self.assertEqual(len(train) + len(test), len(y))

    def test_class_balance_is_close(self):
        y, _ = _toy(n=1000, prevalence=0.10)
        folds = make_folds(y, n_splits=5, seed=3, scheme="stratified")
        rates = [y[te].mean() for _, te in folds]
        self.assertLess(max(rates) - min(rates), 0.02)

    def test_deterministic_for_a_seed(self):
        y, _ = _toy()
        a = make_folds(y, 3, seed=7, scheme="stratified")
        b = make_folds(y, 3, seed=7, scheme="stratified")
        for (train_a, test_a), (train_b, test_b) in zip(a, b):
            np.testing.assert_array_equal(test_a, test_b)

    def test_different_seeds_differ(self):
        y, _ = _toy()
        a = make_folds(y, 3, seed=1, scheme="stratified")
        b = make_folds(y, 3, seed=2, scheme="stratified")
        self.assertFalse(np.array_equal(a[0][1], b[0][1]))

    def test_too_few_positives_raises(self):
        y = np.zeros(50, dtype=np.int8)
        y[:2] = 1
        with self.assertRaises(ValueError):
            make_folds(y, n_splits=5, seed=0)


class TestGroupedFolds(unittest.TestCase):
    def test_no_group_spanning_train_and_test(self):
        y, groups = _toy(n=600, prevalence=0.2, n_groups=60)
        folds = make_folds(y, n_splits=5, seed=0, groups=groups, scheme="stratified_group")
        assert_no_group_leakage(folds, groups)

    def test_leakage_detector_fires(self):
        groups = np.array([1, 1, 2, 2])
        with self.assertRaises(AssertionError):
            assert_no_group_leakage([(np.array([0, 1]), np.array([2, 3]))], np.array([1, 2, 2, 3]))

    def test_all_groups_are_tested_exactly_once(self):
        y, groups = _toy(n=500, prevalence=0.2, n_groups=50)
        folds = make_folds(y, n_splits=5, seed=0, groups=groups, scheme="stratified_group")
        tested = np.concatenate([np.unique(groups[te]) for _, te in folds])
        self.assertEqual(sorted(tested.tolist()), sorted(np.unique(groups).tolist()))

    def test_positives_are_spread_across_folds(self):
        y, groups = _toy(n=800, prevalence=0.15, n_groups=100, seed=4)
        folds = make_folds(y, n_splits=4, seed=0, groups=groups, scheme="stratified_group")
        positives = [int(y[te].sum()) for _, te in folds]
        self.assertTrue(all(p > 0 for p in positives), positives)
        self.assertLess(max(positives) - min(positives), 0.5 * max(positives) + 5)

    def test_grouped_scheme_requires_groups(self):
        y, _ = _toy()
        with self.assertRaises(ValueError):
            make_folds(y, 3, seed=0, groups=None, scheme="stratified_group")

    def test_singleton_groups_with_remainder_positives_balances_negatives(self):
        y = np.r_[np.ones(147, dtype=np.int8), np.zeros(1452, dtype=np.int8)]
        groups = np.arange(y.size)
        folds = make_folds(y, n_splits=5, seed=59, groups=groups, scheme="stratified_group")
        for _train, test in folds:
            self.assertEqual(np.unique(y[test]).size, 2)
            self.assertGreater(test.size, 300)


class TestTimeFolds(unittest.TestCase):
    def test_expanding_window_never_sees_the_future(self):
        n = 500
        y = np.zeros(n, dtype=np.int8)
        y[::10] = 1
        time_index = np.arange(n, dtype=float)
        folds = make_folds(y, n_splits=4, seed=0, scheme="time", time_index=time_index)
        for train, test in folds:
            self.assertLess(time_index[train].max(), time_index[test].min())
        # training sets grow
        sizes = [len(train) for train, _ in folds]
        self.assertEqual(sizes, sorted(sizes))

    def test_time_scheme_requires_index(self):
        y, _ = _toy()
        with self.assertRaises(ValueError):
            make_folds(y, 3, seed=0, scheme="time", time_index=None)


class TestInnerSplit(unittest.TestCase):
    def test_disjoint_and_stratified(self):
        y, _ = _toy(n=600, prevalence=0.2)
        train_index = np.arange(600)
        fit_idx, val_idx = inner_split(y, train_index, val_fraction=0.2, seed=0)
        self.assertEqual(len(np.intersect1d(fit_idx, val_idx)), 0)
        self.assertEqual(len(fit_idx) + len(val_idx), 600)
        self.assertAlmostEqual(float(y[val_idx].mean()), 0.2, delta=0.06)

    def test_grouped_inner_split_keeps_patients_together(self):
        y, groups = _toy(n=600, prevalence=0.2, n_groups=90)
        fit_idx, val_idx = inner_split(y, np.arange(600), val_fraction=0.25, seed=0, groups=groups)
        self.assertEqual(len(set(groups[fit_idx]) & set(groups[val_idx])), 0)

    def test_invalid_fraction(self):
        y, _ = _toy()
        with self.assertRaises(ValueError):
            inner_split(y, np.arange(len(y)), val_fraction=0.7)

    def test_describe_folds_reports_prevalence(self):
        y, _ = _toy()
        folds = make_folds(y, 3, seed=0)
        rows = describe_folds(folds, y)
        self.assertEqual(len(rows), 3)
        self.assertTrue(all("prevalence_test" in row for row in rows))


if __name__ == "__main__":
    unittest.main()
