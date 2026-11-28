"""Result filenames must carry the dataset prefix; CSV/JSON I/O must round-trip."""

from __future__ import annotations

import json
import os
import tempfile
import unittest

import numpy as np

from src.utils.io import (
    ensure_dir,
    load_json,
    read_csv,
    results_filename,
    results_path,
    write_csv,
    write_json,
)


class TestNaming(unittest.TestCase):
    def test_dataset_prefix_is_always_present(self):
        self.assertEqual(results_filename("diabetes130", "summary_metrics"), "diabetes130_summary_metrics.csv")
        self.assertTrue(results_filename("ulb", "fold_metrics").startswith("ulb_"))

    def test_extension_can_be_changed(self):
        self.assertEqual(results_filename("thyroid", "run_manifest", ".json"), "thyroid_run_manifest.json")

    def test_unsafe_names_rejected(self):
        with self.assertRaises(ValueError):
            results_filename("../escape", "summary_metrics")
        with self.assertRaises(ValueError):
            results_filename("dataset", "has space")

    def test_results_path_creates_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = results_path(os.path.join(tmp, "nested"), "sepsis2019", "summary_metrics")
            self.assertTrue(os.path.isdir(os.path.join(tmp, "nested")))
            self.assertTrue(path.endswith("sepsis2019_summary_metrics.csv"))


class TestCsv(unittest.TestCase):
    def test_round_trip_preserves_values(self):
        rows = [
            {"condition": "clean", "pr_auc_mean": 0.4321, "n_runs": 5, "notes": "a,b"},
            {"condition": "missing_25", "pr_auc_mean": float("nan"), "n_runs": 5, "flag": True},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "d_summary.csv")
            write_csv(path, rows, fieldnames=["condition", "pr_auc_mean", "n_runs", "notes", "flag"])
            back = read_csv(path)
        self.assertEqual(len(back), 2)
        self.assertEqual(back[0]["condition"], "clean")
        self.assertAlmostEqual(float(back[0]["pr_auc_mean"]), 0.4321, places=6)
        self.assertEqual(back[1]["pr_auc_mean"], "nan")
        self.assertEqual(back[1]["flag"], "true")
        self.assertEqual(back[0]["notes"], "a,b")

    def test_field_order_follows_first_appearance(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "x.csv")
            write_csv(path, [{"b": 1, "a": 2}, {"c": 3}])
            with open(path, encoding="utf-8") as handle:
                header = handle.readline().strip()
        self.assertEqual(header, "b,a,c")

    def test_nested_values_are_json_encoded(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "x.csv")
            write_csv(path, [{"columns": [1, 2, 3], "meta": {"k": "v"}}])
            back = read_csv(path)
        self.assertEqual(json.loads(back[0]["columns"]), [1, 2, 3])
        self.assertEqual(json.loads(back[0]["meta"]), {"k": "v"})

    def test_no_temporary_files_left_behind(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_csv(os.path.join(tmp, "x.csv"), [{"a": 1}])
            self.assertEqual([name for name in os.listdir(tmp) if name.startswith(".tmp_")], [])


class TestJson(unittest.TestCase):
    def test_numpy_types_are_serialised(self):
        payload = {"n": np.int64(3), "x": np.float64(0.5), "row": np.array([1, 2]), "ok": True}
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "m.json")
            write_json(path, payload)
            back = load_json(path)
        self.assertEqual(back["n"], 3)
        self.assertAlmostEqual(back["x"], 0.5)
        self.assertEqual(back["row"], [1, 2])

    def test_ensure_dir_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "a", "b")
            ensure_dir(target)
            ensure_dir(target)
            self.assertTrue(os.path.isdir(target))


if __name__ == "__main__":
    unittest.main()
