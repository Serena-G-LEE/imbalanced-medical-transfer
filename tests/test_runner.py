"""End-to-end runner test with a dummy method: no ML library required.

This is the test that would catch a broken result file name, a missing delta
column, a non-deterministic seed, or a condition that is silently ignored.
"""

from __future__ import annotations

import os
import tempfile

import unittest

import numpy as np

from src.evaluation.metrics import metric_report
from src.experiments.runner import run_experiment
from src.methods.base import BaseMethod, register_method
from src.utils.io import read_csv, load_json


class _DummyMethod(BaseMethod):
    """Univariate logistic scorer: enough signal to score, no dependencies."""

    def __init__(self, backend: str = "dummy", model_params=None, seed: int = 0, n_jobs: int = 1, **_):
        self.backend = backend
        self.seed = int(seed)
        self.centre = 0.0
        self.scale = 1.0
        self.sign = 1.0
        self.fitted = False

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).astype(int)
        column = X[:, 0]
        pos = column[y == 1]
        neg = column[y == 0]
        self.sign = -1.0 if (pos.size and neg.size and pos.mean() < neg.mean()) else 1.0
        signed = self.sign * column
        self.centre = float(np.median(signed))
        self.scale = float(np.std(signed)) or 1.0
        self.fitted = True
        return self

    def predict_proba(self, X):
        if not self.fitted:
            raise RuntimeError("not fitted")
        z = (self.sign * np.asarray(X, dtype=float)[:, 0] - self.centre) / self.scale
        return 1.0 / (1.0 + np.exp(-z))


def _dummy_builder(**kwargs):
    method = _DummyMethod(**kwargs)
    return method


register_method("dummy_test", _dummy_builder, requires_backend=False)


def _config(**overrides):
    config = {
        "dataset": "synthetic",
        "dataset_params": {
            "n_samples": 900,
            "prevalence": 0.12,
            "missing_rate": 0.10,
            "seed": 5,
        },
        "cv": {"n_splits": 3, "scheme": "stratified", "inner_val_fraction": 0.25},
        "seeds": [7],
        "methods": [{"name": "dummy_test"}],
        "corruptions": [
            {"name": "clean"},
            {"name": "missing_25", "missing_rate": 0.25, "apply_to": "test"},
            {"name": "train_noise", "label_noise": 0.10, "apply_to": "train"},
        ],
        "output": {"figures": False},
        "runtime": {"n_jobs": 1, "log_level": "WARNING"},
    }
    config.update(overrides)
    return config


class TestRunnerEndToEnd(unittest.TestCase):
    def test_writes_prefixed_files_summary_and_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run_experiment(_config(), results_dir=tmp)
            paths = result["paths"]
            for key in ("fold_metrics", "summary_metrics", "robustness_metrics", "run_manifest"):
                self.assertTrue(os.path.exists(paths[key]), key)
                self.assertTrue(os.path.basename(paths[key]).startswith("synthetic_"), paths[key])

            folds = read_csv(paths["fold_metrics"])
            summary = read_csv(paths["summary_metrics"])
            manifest = load_json(paths["run_manifest"])

        # 1 seed x 3 folds x 1 method x 3 conditions
        self.assertEqual(len(folds), 9)
        self.assertEqual(len(summary), 3)  # one row per condition for this method
        self.assertTrue(all(row["dataset"] == "synthetic" for row in folds))
        self.assertEqual({row["condition"] for row in summary}, {"clean", "missing_25", "train_noise"})

        clean = next(row for row in summary if row["condition"] == "clean")
        # the dummy scorer only sees one feature, so expect a modest but clearly
        # above-prevalence ranking quality
        self.assertGreater(float(clean["pr_auc_mean"]), 0.20)
        self.assertLessEqual(float(clean["pr_auc_mean"]), 1.0)
        self.assertIn("delta_pr_auc_vs_clean", clean)
        self.assertEqual(float(clean["delta_pr_auc_vs_clean"]), 0.0)

        self.assertIn("git_sha", manifest)
        self.assertEqual(manifest["dataset"]["dataset"], "synthetic")
        self.assertEqual(manifest["n_runs"], 9)
        self.assertEqual(manifest["config"]["dataset"], "synthetic")

    def test_degraded_condition_is_measured_not_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run_experiment(_config(), results_dir=tmp)
        rows = {row["condition"]: row for row in result["summary"]}
        self.assertIn("delta_pr_auc_vs_clean", rows["missing_25"])
        # a 25% missing rate must actually show up in the audit columns
        clean_rate = float(np.mean([row["missing_rate_test"] for row in result["rows"] if row["condition"] == "clean"]))
        injected_rate = float(np.mean([row["missing_rate_test"] for row in result["rows"] if row["condition"] == "missing_25"]))
        self.assertGreater(injected_rate, clean_rate + 0.10)

    def test_train_side_noise_is_recorded_in_the_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run_experiment(_config(), results_dir=tmp)
        noisy = [row for row in result["rows"] if row["condition"] == "train_noise"]
        self.assertTrue(noisy)
        self.assertTrue(all(row["label_noise_train"] > 0.05 for row in noisy))
        self.assertTrue(all(row["label_noise_test"] == 0.0 for row in noisy))

    def test_same_seed_reproduces_the_same_numbers(self):
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            a = run_experiment(_config(), results_dir=first)
            b = run_experiment(_config(), results_dir=second)
        for row_a, row_b in zip(a["rows"], b["rows"]):
            self.assertEqual(row_a["pr_auc"], row_b["pr_auc"])
            self.assertEqual(row_a["threshold"], row_b["threshold"])

    def test_a_different_seed_changes_the_split(self):
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            a = run_experiment(_config(seeds=[7]), results_dir=first)
            b = run_experiment(_config(seeds=[8]), results_dir=second)
        self.assertNotEqual(a["rows"][0]["pr_auc"], b["rows"][0]["pr_auc"])

    def test_max_folds_limits_the_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run_experiment(_config(), results_dir=tmp, max_folds=1)
        self.assertEqual(len(result["rows"]), 3)  # 1 fold x 1 method x 3 conditions

    def test_method_filter(self):
        config = _config(methods=[{"name": "dummy_test"}])
        with tempfile.TemporaryDirectory() as tmp:
            result = run_experiment(config, results_dir=tmp, methods=["dummy_test"])
        self.assertEqual({row["method"] for row in result["rows"]}, {"dummy_test"})
        with self.assertRaises(ValueError):
            with tempfile.TemporaryDirectory() as tmp:
                run_experiment(config, results_dir=tmp, methods=["not_configured"])

    def test_dry_run_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run_experiment(_config(), results_dir=os.path.join(tmp, "never"), dry_run=True)
            self.assertTrue(result["dry_run"])
            self.assertFalse(os.path.exists(os.path.join(tmp, "never")))
        self.assertIn("plan", result)
        self.assertIn("pr_auc", result["plan"]["metrics"])

    def test_missing_data_is_reported_not_swallowed(self):
        config = _config(dataset="thyroid", dataset_params={})
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                run_experiment(config, results_dir=os.path.join(tmp, "r"), data_dir=tmp)

    def test_metric_report_matches_runner_columns(self):
        # guards against a key rename in metrics breaking the CSV silently
        y = np.array([0, 1, 0, 1, 1, 0])
        p = np.array([0.1, 0.8, 0.2, 0.7, 0.4, 0.3])
        report = metric_report(y, p, threshold=0.5)
        for key in ("pr_auc", "roc_auc", "f1", "recall_at_fpr_01", "brier", "ece"):
            self.assertIn(key, report)


if __name__ == "__main__":
    unittest.main()
