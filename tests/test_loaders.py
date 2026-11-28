"""Loaders: the data contract, the synthetic generator, and real-format fixtures.

Loader tests that need pandas are skipped automatically when it is unavailable
(``make test-numpy-only``), so the suite still covers the synthetic, thyroid and
sepsis paths on a bare NumPy install.
"""

from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np

from src.data.loaders import (
    DatasetBundle,
    load_dataset,
    load_sepsis2019,
    load_thyroid,
    load_ulb,
    icd9_chapter,
)
from src.data.synthetic import make_synthetic
from src.utils.imports import have


class TestDatasetBundleContract(unittest.TestCase):
    def test_shape_and_label_validation(self):
        bundle = DatasetBundle("toy", np.zeros((4, 2)), np.array([0, 1, 0, 1]), ["a", "b"])
        self.assertEqual(bundle.n_samples, 4)
        self.assertEqual(bundle.n_features, 2)
        self.assertAlmostEqual(bundle.prevalence, 0.5)

    def test_rejects_mismatched_columns(self):
        with self.assertRaises(ValueError):
            DatasetBundle("toy", np.zeros((4, 2)), np.zeros(4, dtype=int), ["a"])

    def test_rejects_non_binary_labels(self):
        with self.assertRaises(ValueError):
            DatasetBundle("toy", np.zeros((3, 1)), np.array([0, 1, 2]), ["a"])

    def test_subset_keeps_aligned_keys(self):
        bundle = DatasetBundle(
            "toy",
            np.arange(20.0).reshape(10, 2),
            np.array([0, 1] * 5),
            ["a", "b"],
            groups=np.arange(10),
            time_index=np.arange(10.0),
        )
        part = bundle.subset([1, 3, 5])
        self.assertEqual(part.n_samples, 3)
        np.testing.assert_array_equal(part.groups, [1, 3, 5])
        np.testing.assert_array_equal(part.time_index, [1.0, 3.0, 5.0])
        np.testing.assert_array_equal(part.y, [1, 1, 1])

    def test_summary_is_json_friendly(self):
        X = np.array([[1.0, np.nan], [2.0, 3.0]])
        bundle = DatasetBundle("toy", X, np.array([0, 1]), ["a", "b"])
        summary = bundle.summary()
        self.assertEqual(summary["n_samples"], 2)
        self.assertAlmostEqual(summary["missing_rate"], 0.25)
        self.assertIn("b", summary["missing_by_column_top10"])

    def test_unknown_dataset_name_raises(self):
        with self.assertRaises(KeyError):
            load_dataset("does_not_exist")


class TestSyntheticGenerator(unittest.TestCase):
    def test_prevalence_and_missingness_are_as_requested(self):
        bundle = make_synthetic(n_samples=3000, prevalence=0.05, missing_rate=0.2, seed=1)
        self.assertEqual(bundle.n_samples, 3000)
        self.assertAlmostEqual(bundle.prevalence, 0.05, delta=0.01)
        self.assertAlmostEqual(bundle.missing_rate, 0.2 * (bundle.n_features - 3) / bundle.n_features, delta=0.02)

    def test_reproducible(self):
        a = make_synthetic(n_samples=500, seed=3)
        b = make_synthetic(n_samples=500, seed=3)
        np.testing.assert_array_equal(a.X, b.X)
        np.testing.assert_array_equal(a.y, b.y)

    def test_label_noise_increases_irreducible_error(self):
        clean = make_synthetic(n_samples=2000, prevalence=0.1, label_noise=0.0, seed=2)
        noisy = make_synthetic(n_samples=2000, prevalence=0.1, label_noise=0.2, seed=2)
        self.assertNotEqual(int(clean.y.sum()), int(noisy.y.sum()))

    def test_invalid_parameters(self):
        with self.assertRaises(ValueError):
            make_synthetic(prevalence=1.5)
        with self.assertRaises(ValueError):
            make_synthetic(n_features=3, n_informative=5)


class TestIcd9Mapping(unittest.TestCase):
    def test_known_chapters(self):
        self.assertEqual(icd9_chapter("250.83"), 3.0)   # endocrine
        self.assertEqual(icd9_chapter("428"), 7.0)      # circulatory
        self.assertEqual(icd9_chapter("V45.11"), 18.0)  # V code
        self.assertEqual(icd9_chapter("E849.0"), 19.0)  # E code
        self.assertTrue(np.isnan(icd9_chapter("?")))
        self.assertTrue(np.isnan(icd9_chapter("")))
        self.assertTrue(np.isnan(icd9_chapter("not-a-code")))

    def test_mapping_is_deterministic(self):
        codes = ["250", "401.9", "V58", "?"]
        np.testing.assert_allclose([icd9_chapter(c) for c in codes], [3.0, 7.0, 18.0, np.nan], equal_nan=True)


THYROID_ROW = {
    "hypothyroid": "hypothyroid,72,M,f,f,f,f,f,f,f,f,f,f,f,y,30,y,0.60,y,15,y,1.48,y,10,n,?",
    "negative_a": "negative,41,F,f,f,f,f,f,f,f,f,f,f,f,f,?,?,f,?,f,?,f,?,f,?,f,?",
    "negative_b": "negative,29,F,f,f,f,f,t,f,f,f,f,f,f,n,?,f,?,f,?,f,?,f,?,f,?",
}


def _write_thyroid_fixture(directory: str) -> str:
    path = os.path.join(directory, "thyroid", "hypothyroid.data")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(THYROID_ROW.values()) + "\n")
    return path


class TestThyroidLoader(unittest.TestCase):
    def test_parses_labels_features_and_missing_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_thyroid_fixture(tmp)
            bundle = load_thyroid(tmp)
        self.assertEqual(bundle.n_samples, 3)
        self.assertEqual(bundle.n_features, 25)
        np.testing.assert_array_equal(bundle.y, [1, 0, 0])
        names = bundle.feature_names
        self.assertEqual(names[0], "age")
        age = bundle.X[:, names.index("age")]
        np.testing.assert_allclose(age, [72.0, 41.0, 29.0])
        sex = bundle.X[:, names.index("sex")]
        np.testing.assert_allclose(sex, [1.0, 0.0, 0.0])
        tsh = bundle.X[:, names.index("TSH")]
        self.assertAlmostEqual(tsh[0], 30.0)
        self.assertTrue(np.isnan(tsh[1]))  # '?' becomes NaN
        flags = bundle.X[:, names.index("TSH_measured")]
        self.assertEqual(flags[0], 1.0)
        self.assertEqual(flags[1], 0.0)
        self.assertGreater(bundle.missing_rate, 0.0)

    def test_missing_file_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                load_thyroid(tmp)

    def test_unexpected_label_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "thyroid", "hypothyroid.data")
            os.makedirs(os.path.dirname(path))
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(THYROID_ROW["hypothyroid"].replace("hypothyroid", "mystery", 1) + "\n")
            with self.assertRaises(ValueError):
                load_thyroid(tmp)


class TestSepsisLoader(unittest.TestCase):
    HEADER = "HR|O2Sat|Temp|SBP|MAP|DBP|Resp|EtCO2|Lactate|Creatinine|WBC|Platelets|Age|Gender|HospAdmTime|ICULOS|SepsisLabel"

    def _write_patient(self, directory: str, name: str, hours: int, sepsis_from: int | None = None) -> None:
        os.makedirs(directory, exist_ok=True)
        with open(os.path.join(directory, name), "w", encoding="utf-8") as handle:
            handle.write(self.HEADER + "\n")
            for hour in range(1, hours + 1):
                label = 1 if sepsis_from is not None and hour >= sepsis_from else 0
                handle.write(
                    f"80|97|36.8|120|80|60|18|NaN|{'NaN' if hour % 2 else 1.5}|1.0|9.0|250|65|0|-0.5|{hour}|{label}\n"
                )

    def test_patient_level_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            set_dir = os.path.join(tmp, "sepsis2019", "training_setA")
            self._write_patient(set_dir, "p000001.psv", hours=10, sepsis_from=8)
            self._write_patient(set_dir, "p000002.psv", hours=10)
            self._write_patient(set_dir, "p000003.psv", hours=2)  # too short
            bundle = load_sepsis2019(tmp, window_hours=24, min_hours=6)
        self.assertEqual(bundle.n_samples, 2)
        self.assertEqual(bundle.n_features, len(bundle.feature_names))
        np.testing.assert_array_equal(bundle.y, [1, 0])
        np.testing.assert_array_equal(bundle.groups, [1, 2])
        self.assertIn("HR_mean", bundle.feature_names)
        self.assertIn("Window_hours_observed".lower(), [name.lower() for name in bundle.feature_names])
        self.assertEqual(bundle.meta["window_hours"], 24)
        # lactate is charted every other hour -> observed fraction near 0.5
        obs = bundle.X[0, bundle.feature_names.index("Lactate_obs")]
        self.assertAlmostEqual(float(obs), 0.5, delta=0.15)

    def test_window_is_truncated(self):
        with tempfile.TemporaryDirectory() as tmp:
            set_dir = os.path.join(tmp, "sepsis2019", "training_setA")
            self._write_patient(set_dir, "p000001.psv", hours=20)
            bundle = load_sepsis2019(tmp, window_hours=6, min_hours=3)
        self.assertEqual(bundle.X[0, bundle.feature_names.index("window_hours_observed")], 6.0)
        self.assertEqual(bundle.X[0, bundle.feature_names.index("total_hours")], 20.0)

    def test_missing_files_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                load_sepsis2019(tmp)


@unittest.skipUnless(have("pandas"), "pandas not installed")
class TestPandasBackedLoaders(unittest.TestCase):
    def test_ulb_loader_builds_features(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "creditcard.csv")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("Time,V1,V2,Amount,Class\n")
                handle.write("0,0.1,-0.2,10.0,0\n")
                handle.write("1,0.7,0.3,5000.0,1\n")
            bundle = load_ulb(tmp)
        self.assertEqual(bundle.n_samples, 2)
        self.assertEqual(bundle.feature_names, ["V1", "V2", "Amount_log1p"])
        np.testing.assert_array_equal(bundle.y, [0, 1])
        np.testing.assert_allclose(bundle.time_index, [0.0, 1.0])
        self.assertAlmostEqual(float(bundle.X[1, 2]), np.log1p(5000.0))

    def test_diabetes_loader_excludes_deaths_and_keeps_patient_groups(self):
        numeric = [
            "time_in_hospital",
            "num_lab_procedures",
            "num_procedures",
            "num_medications",
            "number_outpatient",
            "number_emergency",
            "number_inpatient",
            "number_diagnoses",
        ]
        columns = ["encounter_id", "patient_nbr", "race", "gender", "age", "weight",
                   "admission_type_id", "discharge_disposition_id", "admission_source_id",
                   "diag_1", "diag_2", "diag_3", "readmitted", *numeric]
        rows = [
            {"encounter_id": "1", "patient_nbr": "10", "race": "Caucasian", "gender": "Female",
             "age": "[70-80)", "weight": "?", "admission_type_id": "1",
             "discharge_disposition_id": "1", "admission_source_id": "7",
             "diag_1": "250.83", "diag_2": "428", "diag_3": "?", "readmitted": "<30", **{c: "1" for c in numeric}},
            {"encounter_id": "2", "patient_nbr": "10", "race": "?", "gender": "Male",
             "age": "[60-70)", "weight": "[75-100)", "admission_type_id": "5",
             "discharge_disposition_id": "11", "admission_source_id": "7",
             "diag_1": "401.9", "diag_2": "?", "diag_3": "?", "readmitted": "NO", **{c: "2" for c in numeric}},
            {"encounter_id": "3", "patient_nbr": "11", "race": "AfricanAmerican", "gender": "Male",
             "age": "[50-60)", "weight": ">200", "admission_type_id": "5",
             "discharge_disposition_id": "1", "admission_source_id": "7",
             "diag_1": "V45.11", "diag_2": "?", "diag_3": "?", "readmitted": ">30", **{c: "3" for c in numeric}},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "diabetes130", "diabetic_data.csv")
            os.makedirs(os.path.dirname(path))
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(",".join(columns) + "\n")
                for row in rows:
                    handle.write(",".join(row[c] for c in columns) + "\n")
            bundle = load_dataset("diabetes130", tmp)
        # the death row (disposition 11) is removed
        self.assertEqual(bundle.n_samples, 2)
        np.testing.assert_array_equal(bundle.y, [1, 0])
        np.testing.assert_array_equal(bundle.groups, [10, 11])
        self.assertEqual(bundle.meta["rows_dropped_expired_or_hospice"], 1)
        self.assertEqual(bundle.meta["n_unique_patients"], 2)
        names = bundle.feature_names
        self.assertEqual(bundle.X[0, names.index("age_index")], 7.0)
        self.assertEqual(bundle.X[0, names.index("diag_1_chapter")], 3.0)
        self.assertEqual(bundle.X[1, names.index("diag_1_chapter")], 18.0)
        self.assertTrue(np.isnan(bundle.X[0, names.index("weight_lb_mid")]))
        self.assertAlmostEqual(bundle.X[1, names.index("weight_lb_mid")], 225.0)
        # admission_type_id 5 means "not available" -> NaN, and the missing
        # indicator for that column is created by the preprocessor, not here
        self.assertTrue(np.isnan(bundle.X[1, names.index("admission_type_id")]))
        self.assertEqual(bundle.X[0, names.index("admission_type_id")], 1.0)


if __name__ == "__main__":
    unittest.main()
