"""Config merging and validation: fail early, name the key."""

from __future__ import annotations

import copy
import unittest

from src.config import DEFAULT_CONFIG, ConfigError, deep_merge, describe_config, validate_config


def base(**overrides):
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg["dataset"] = "synthetic"
    cfg.update(overrides)
    return cfg


class TestMerge(unittest.TestCase):
    def test_nested_merge_keeps_defaults(self):
        merged = deep_merge(DEFAULT_CONFIG, {"cv": {"n_splits": 3}})
        self.assertEqual(merged["cv"]["n_splits"], 3)
        self.assertEqual(merged["cv"]["scheme"], DEFAULT_CONFIG["cv"]["scheme"])

    def test_lists_are_replaced_not_concatenated(self):
        merged = deep_merge(DEFAULT_CONFIG, {"seeds": [1]})
        self.assertEqual(merged["seeds"], [1])

    def test_input_is_not_mutated(self):
        original = copy.deepcopy(DEFAULT_CONFIG)
        deep_merge(DEFAULT_CONFIG, {"cv": {"n_splits": 2}})
        self.assertEqual(DEFAULT_CONFIG, original)


class TestValidation(unittest.TestCase):
    def test_minimal_config_passes_and_is_resolved(self):
        cfg = validate_config(base())
        self.assertEqual(cfg["seeds"], DEFAULT_CONFIG["seeds"])
        self.assertIn("preprocess", cfg)

    def test_unknown_dataset(self):
        with self.assertRaises(ConfigError):
            validate_config(base(dataset="not_a_dataset"))

    def test_unknown_method_names_are_listed(self):
        with self.assertRaises(ConfigError) as ctx:
            validate_config(base(methods=[{"name": "magic_resampler"}]))
        self.assertIn("unweighted", str(ctx.exception))

    def test_duplicate_method_labels_rejected(self):
        with self.assertRaises(ConfigError):
            validate_config(
                base(
                    methods=[
                        {"name": "unweighted", "backend": "xgboost"},
                        {"name": "unweighted", "backend": "lightgbm"},
                    ]
                )
            )

    def test_distinct_labels_allowed(self):
        cfg = validate_config(
            base(
                methods=[
                    {"name": "unweighted", "backend": "xgboost"},
                    {"name": "unweighted", "backend": "lightgbm", "label": "unweighted_lgbm"},
                ]
            )
        )
        self.assertEqual(len(cfg["methods"]), 2)

    def test_unknown_backend(self):
        with self.assertRaises(ConfigError):
            validate_config(base(methods=[{"name": "unweighted", "backend": "catboost"}]))

    def test_corruption_rate_bounds(self):
        with self.assertRaises(ConfigError):
            validate_config(base(corruptions=[{"name": "clean"}, {"name": "bad", "missing_rate": 1.5}]))

    def test_corruption_duplicate_names(self):
        with self.assertRaises(ConfigError):
            validate_config(base(corruptions=[{"name": "clean"}, {"name": "clean"}]))

    def test_corruption_unknown_mechanism(self):
        with self.assertRaises(ConfigError):
            validate_config(base(corruptions=[{"name": "x", "missing_rate": 0.2, "mechanism": "mnar"}]))

    def test_unknown_cv_scheme(self):
        with self.assertRaises(ConfigError):
            validate_config({**base(), "cv": {"n_splits": 3, "scheme": "kfold", "inner_val_fraction": 0.2}})

    def test_grouped_scheme_requires_a_group_column(self):
        cfg = base(dataset="thyroid")
        cfg["cv"] = {"n_splits": 3, "scheme": "stratified_group", "inner_val_fraction": 0.2}
        with self.assertRaises(ConfigError):
            validate_config(cfg)

    def test_fixed_threshold_needs_a_value(self):
        cfg = base()
        cfg["threshold"] = {"rule": "fixed", "recall_target": 0.8, "value": None}
        with self.assertRaises(ConfigError):
            validate_config(cfg)

    def test_fixed_threshold_with_value(self):
        cfg = base()
        cfg["threshold"] = {"rule": "fixed", "recall_target": 0.8, "value": 0.4}
        self.assertEqual(validate_config(cfg)["threshold"]["value"], 0.4)

    def test_empty_seeds_rejected(self):
        with self.assertRaises(ConfigError):
            validate_config(base(seeds=[]))

    def test_describe_config_plan(self):
        plan = describe_config(validate_config(base()))
        self.assertEqual(plan["dataset"], "synthetic")
        self.assertIn("unweighted[xgboost]", plan["methods"])
        self.assertIn("pr_auc", plan["metrics"])


if __name__ == "__main__":
    unittest.main()
