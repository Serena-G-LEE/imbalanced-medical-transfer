"""Import-lightness guarantees.

Two things are checked here:

1. every module in ``src`` imports with nothing but NumPy available, and
2. a code path that genuinely needs a missing package raises
   ``OptionalDependencyError`` with an install hint, instead of an obscure
   ``ImportError`` from deep inside a library.

Run with ``IMT_BLOCK_OPTIONAL=1`` (``make test-numpy-only``) and the blocked-mode
assertions become active; without it they are skipped, because the packages are
present.
"""

from __future__ import annotations

import importlib
import unittest

import numpy as np

from src.utils.imports import OptionalDependencyError, have, optional_import
from tests import _bootstrap

SRC_MODULES = [
    "src",
    "src.config",
    "src.data.corruption",
    "src.data.download",
    "src.data.loaders",
    "src.data.preprocess",
    "src.data.schema",
    "src.data.split",
    "src.data.synthetic",
    "src.evaluation.metrics",
    "src.evaluation.stats",
    "src.evaluation.visualization",
    "src.experiments.runner",
    "src.methods",
    "src.methods.backends",
    "src.methods.balanced_bagging",
    "src.methods.base",
    "src.methods.baseline",
    "src.methods.class_weight",
    "src.methods.focal_loss",
    "src.methods.smote",
    "src.utils.io",
    "src.utils.seed",
]


class TestImportGraph(unittest.TestCase):
    def test_every_module_imports(self):
        for name in SRC_MODULES:
            with self.subTest(module=name):
                importlib.import_module(name)

    def test_numpy_is_the_only_hard_requirement(self):
        # the metrics and split layers must be usable directly
        from src.data.split import make_folds
        from src.evaluation.metrics import average_precision

        y = np.array([0, 1, 1, 0, 1])
        self.assertGreaterEqual(average_precision(y, np.array([0.1, 0.9, 0.8, 0.2, 0.7])), 0.0)
        self.assertEqual(len(make_folds(y, 2, seed=0)), 2)


class TestOptionalImportHelper(unittest.TestCase):
    def test_missing_package_raises_with_hint(self):
        with self.assertRaises(OptionalDependencyError) as ctx:
            optional_import("definitely_not_a_package_xyz", purpose="testing")
        self.assertIn("pip install", str(ctx.exception))

    def test_have_reports_numpy(self):
        self.assertTrue(have("numpy"))
        self.assertFalse(have("definitely_not_a_package_xyz"))

    def test_loaders_raise_cleanly_without_pandas(self):
        if have("pandas"):
            self.skipTest("pandas is installed, so this path cannot be exercised")
        from src.data.loaders import load_ulb

        with self.assertRaises(OptionalDependencyError):
            load_ulb("data/raw")


@unittest.skipUnless(_bootstrap.active(), "run with IMT_BLOCK_OPTIONAL=1 to check blocked mode")
class TestBlockedMode(unittest.TestCase):
    def test_heavy_packages_are_unavailable(self):
        for name in ("pandas", "sklearn", "xgboost", "lightgbm", "matplotlib"):
            with self.subTest(package=name):
                self.assertFalse(have(name))

    def test_runner_still_works_without_any_ml_library(self):
        import tempfile

        from src.experiments.runner import run_experiment
        from src.methods.base import register_method
        from tests.test_runner import _DummyMethod

        register_method("dummy_blocked", lambda **kwargs: _DummyMethod(**kwargs), requires_backend=False)
        config = {
            "dataset": "synthetic",
            "dataset_params": {"n_samples": 300, "prevalence": 0.15, "seed": 2},
            "cv": {"n_splits": 2, "scheme": "stratified", "inner_val_fraction": 0.25},
            "seeds": [1],
            "methods": [{"name": "dummy_blocked"}],
            "corruptions": [{"name": "clean"}],
            "output": {"figures": False},
            "runtime": {"n_jobs": 1, "log_level": "WARNING"},
        }
        with tempfile.TemporaryDirectory() as tmp:
            result = run_experiment(config, results_dir=tmp)
        self.assertTrue(result["summary"])
        self.assertGreater(float(result["summary"][0]["pr_auc_mean"]), 0.0)

    def test_backend_fails_with_a_helpful_message(self):
        from src.methods.backends import make_backend

        model = make_backend("xgboost")
        with self.assertRaises(OptionalDependencyError):
            model.fit(np.zeros((4, 2)), np.array([0, 1, 0, 1]))


if __name__ == "__main__":
    unittest.main()
