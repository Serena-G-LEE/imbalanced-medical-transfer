"""Dataset loaders.

All loaders return a :class:`DatasetBundle`: a float64 feature matrix with
``NaN`` for missing values (never a magic number), an int8 label vector, and the
provenance needed for grouped or chronological splitting.

Loading is separate from imputation on purpose. Missingness is part of the
clinical signal, so it is preserved in ``X`` and handled inside each fold by
:class:`src.data.preprocess.FoldPreprocessor`; a loader never fills values in.
"""

from __future__ import annotations

import csv
import glob
import os
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np

from src.data.schema import get_spec
from src.utils.imports import optional_import

# ---------------------------------------------------------------------------
# Container
# ---------------------------------------------------------------------------


@dataclass
class DatasetBundle:
    """Feature matrix + labels + the keys needed for a leakage-free split."""

    name: str
    X: np.ndarray
    y: np.ndarray
    feature_names: list[str]
    groups: np.ndarray | None = None
    time_index: np.ndarray | None = None
    categorical_mask: np.ndarray | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.X = np.asarray(self.X, dtype=np.float64)
        self.y = np.asarray(self.y, dtype=np.int8).reshape(-1)
        if self.X.ndim != 2:
            raise ValueError(f"X must be 2-D, got shape {self.X.shape}")
        if self.X.shape[0] != self.y.shape[0]:
            raise ValueError("X and y have different numbers of rows")
        if len(self.feature_names) != self.X.shape[1]:
            raise ValueError("feature_names does not match X")
        unique = np.unique(self.y)
        if not np.all(np.isin(unique, (0, 1))):
            raise ValueError(f"labels must be binary, got {unique.tolist()}")

    @property
    def n_samples(self) -> int:
        return int(self.X.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.X.shape[1])

    @property
    def prevalence(self) -> float:
        return float(self.y.mean()) if len(self.y) else float("nan")

    @property
    def missing_rate(self) -> float:
        return float(np.mean(np.isnan(self.X))) if self.X.size else 0.0

    def subset(self, index: Iterable[int]) -> "DatasetBundle":
        """Copy of the bundle restricted to ``index`` (order preserved)."""
        idx = np.asarray(list(index), dtype=np.int64)
        return DatasetBundle(
            name=self.name,
            X=self.X[idx],
            y=self.y[idx],
            feature_names=list(self.feature_names),
            groups=None if self.groups is None else np.asarray(self.groups)[idx],
            time_index=None if self.time_index is None else np.asarray(self.time_index)[idx],
            categorical_mask=None if self.categorical_mask is None else np.asarray(self.categorical_mask),
            meta=dict(self.meta),
        )

    def missing_by_column(self, top: int = 10) -> dict[str, float]:
        rates = np.mean(np.isnan(self.X), axis=0) if self.n_samples else np.zeros(self.n_features)
        order = np.argsort(-rates)[:top]
        return {self.feature_names[i]: float(rates[i]) for i in order if rates[i] > 0}

    def summary(self) -> dict[str, Any]:
        """JSON-safe description, written into every run manifest."""
        payload: dict[str, Any] = {
            "dataset": self.name,
            "n_samples": self.n_samples,
            "n_features": self.n_features,
            "prevalence": self.prevalence,
            "n_positives": int(self.y.sum()),
            "missing_rate": self.missing_rate,
            "missing_by_column_top10": self.missing_by_column(10),
            "n_groups": int(len(np.unique(self.groups))) if self.groups is not None else None,
            "has_time_index": self.time_index is not None,
        }
        payload.update(self.meta)
        return payload


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------


def load_dataset(name: str, data_dir: str = "data/raw", **params: Any) -> DatasetBundle:
    """Load one of the registered datasets by name."""
    key = str(name).strip().lower()
    if key == "synthetic":
        from src.data.synthetic import make_synthetic

        return make_synthetic(**params)
    if key == "ulb":
        return load_ulb(data_dir, **params)
    if key == "diabetes130":
        return load_diabetes130(data_dir, **params)
    if key == "thyroid":
        return load_thyroid(data_dir, **params)
    if key == "sepsis2019":
        return load_sepsis2019(data_dir, **params)
    raise KeyError(f"unknown dataset {name!r}; choose from ulb, diabetes130, thyroid, sepsis2019, synthetic")


def _first_existing(paths: Sequence[str]) -> str:
    for path in paths:
        if path and os.path.exists(path):
            return path
    raise FileNotFoundError(
        "dataset file not found; looked for:\n  " + "\n  ".join(p for p in paths if p) + "\n"
        "Run: python -m src.data.download --dataset <name>"
    )


# ---------------------------------------------------------------------------
# ULB credit card fraud (financial reference)
# ---------------------------------------------------------------------------


def load_ulb(
    data_dir: str = "data/raw",
    path: str | None = None,
    log_amount: bool = True,
    include_time_as_feature: bool = False,
) -> DatasetBundle:
    """ULB credit-card fraud: 284,807 transactions, 0.172 % fraud.

    The 28 ``V*`` columns are already PCA components; ``Amount`` is log1p-scaled
    because it spans four orders of magnitude. ``Time`` is kept as the ordering
    key for a chronological split and is *not* a feature by default (it leaks the
    collection window rather than a fraud property).
    """
    pd = optional_import("pandas", purpose="loading ULB credit card data")
    candidates = [
        path,
        os.path.join(data_dir, "creditcard.csv"),
        os.path.join(data_dir, "ulb", "creditcard.csv"),
        os.path.join(data_dir, "creditcard", "creditcard.csv"),
    ]
    resolved = _first_existing(candidates)
    frame = pd.read_csv(resolved)
    if "Class" not in frame.columns:
        raise ValueError(f"{resolved} has no 'Class' column; is this the ULB fraud file?")

    v_columns = sorted(
        (c for c in frame.columns if c.startswith("V") and c[1:].isdigit()),
        key=lambda c: int(c[1:]),
    )
    if not v_columns:
        raise ValueError("no V1..V28 columns found")

    columns: list[np.ndarray] = [frame[c].to_numpy(dtype=np.float64) for c in v_columns]
    names: list[str] = list(v_columns)
    if "Amount" in frame.columns:
        amount = frame["Amount"].to_numpy(dtype=np.float64)
        columns.append(np.log1p(amount) if log_amount else amount)
        names.append("Amount" + ("_log1p" if log_amount else ""))
    if include_time_as_feature and "Time" in frame.columns:
        columns.append(frame["Time"].to_numpy(dtype=np.float64))
        names.append("Time")

    X = np.column_stack(columns)
    y = frame["Class"].to_numpy(dtype=np.int8)
    time_index = frame["Time"].to_numpy(dtype=np.float64) if "Time" in frame.columns else None

    spec = get_spec("ulb")
    return DatasetBundle(
        name="ulb",
        X=X,
        y=y,
        feature_names=names,
        groups=None,
        time_index=time_index,
        categorical_mask=np.zeros(len(names), dtype=bool),
        meta={
            "source_path": resolved,
            "target_definition": "Class == 1 (fraud)",
            "license": spec.license,
            "doi": spec.doi,
            **({"note": "time_index is seconds since the first transaction"} if time_index is not None else {}),
        },
    )


# ---------------------------------------------------------------------------
# Diabetes 130-US hospitals (clinical, real missingness)
# ---------------------------------------------------------------------------

DIABETES_EXPIRED_DISPOSITIONS = {11, 13, 14, 19, 20, 21}
DIABETES_MISSING_ID_CODES = {
    "admission_type_id": {5, 6, 8},
    "discharge_disposition_id": {18, 25, 26},
    "admission_source_id": {9, 15, 17, 20, 21},
}
DIABETES_DRUG_COLUMNS = (
    "metformin",
    "repaglinide",
    "nateglinide",
    "chlorpropamide",
    "glimepiride",
    "acetohexamide",
    "glipizide",
    "glyburide",
    "tolbutamide",
    "pioglitazone",
    "rosiglitazone",
    "acarbose",
    "miglitol",
    "troglitazone",
    "tolazamide",
    "examide",
    "citoglipton",
    "insulin",
    "glyburide-metformin",
    "glipizide-metformin",
    "glimepiride-pioglitazone",
    "metformin-rosiglitazone",
    "metformin-pioglitazone",
)
DIABETES_NUMERIC_COLUMNS = (
    "time_in_hospital",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "number_diagnoses",
)


def icd9_chapter(code: str) -> float:
    """Map an ICD-9-CM code to its chapter number (1-17), without using labels.

    Deterministic domain knowledge, so no statistic is learned from the data and
    nothing can leak between folds. ``V``/``E`` codes get their own chapters.
    """
    if code is None:
        return float("nan")
    text = str(code).strip().upper()
    if text in {"", "?", "NAN", "NONE"}:
        return float("nan")
    if text.startswith("V"):
        return 18.0
    if text.startswith("E"):
        return 19.0
    try:
        value = float(text)
    except ValueError:
        return float("nan")
    value = int(value)
    bands = (
        (1, 139, 1),
        (140, 239, 2),
        (240, 279, 3),
        (280, 289, 4),
        (290, 319, 5),
        (320, 389, 6),
        (390, 459, 7),
        (460, 519, 8),
        (520, 579, 9),
        (580, 629, 10),
        (630, 679, 11),
        (680, 709, 12),
        (710, 739, 13),
        (740, 759, 14),
        (760, 779, 15),
        (780, 799, 16),
        (800, 999, 17),
    )
    for low, high, chapter in bands:
        if low <= value <= high:
            return float(chapter)
    return float("nan")


def _age_index(text: str) -> float:
    text = str(text).strip()
    if not text.startswith("["):
        return float("nan")
    try:
        low = int(text[1:].split("-")[0])
    except (ValueError, IndexError):
        return float("nan")
    return float(low // 10)


def _weight_index(text: str) -> float:
    """Midpoint of the recorded weight band, in pounds (96.9 % missing)."""
    text = str(text).strip()
    if text.startswith(">"):
        try:
            return float(text[1:]) + 25.0
        except ValueError:
            return float("nan")
    if text.startswith("["):
        try:
            body = text[1:].split(")")[0]
            low, high = body.split("-")
            return (float(low) + float(high)) / 2.0
        except ValueError:
            return float("nan")
    return float("nan")


def _to_float(text: str) -> float:
    text = str(text).strip()
    if text in {"", "?", "None", "nan", "NaN"}:
        return float("nan")
    try:
        return float(text)
    except ValueError:
        return float("nan")


def _id_code(text: str, column: str) -> float:
    value = _to_float(text)
    if np.isnan(value):
        return float("nan")
    if int(value) in DIABETES_MISSING_ID_CODES.get(column, set()):
        return float("nan")
    return value


def _drug_level(text: str) -> float:
    """No -> 0, Steady -> 1, Down -> 2, Up -> 3 (ordinal dose trajectory)."""
    return {"No": 0.0, "Steady": 1.0, "Down": 2.0, "Up": 3.0}.get(str(text).strip(), float("nan"))


def _glu_level(text: str) -> float:
    return {"None": float("nan"), "Norm": 0.0, ">200": 1.0, ">300": 2.0}.get(str(text).strip(), float("nan"))


def _a1c_level(text: str) -> float:
    return {"None": float("nan"), "Norm": 0.0, ">7": 1.0, ">8": 2.0}.get(str(text).strip(), float("nan"))


def _binary_flag(text: str) -> float:
    return {"No": 0.0, "Ch": 1.0, "Yes": 1.0}.get(str(text).strip(), float("nan"))


DIABETES_RACE = {"Caucasian": 0.0, "AfricanAmerican": 1.0, "Asian": 2.0, "Hispanic": 3.0, "Other": 4.0}
DIABETES_GENDER = {"Female": 0.0, "Male": 1.0}


def load_diabetes130(
    data_dir: str = "data/raw",
    path: str | None = None,
    target: str = "<30",
    drop_expired: bool = True,
    include_specialty_flag: bool = True,
) -> DatasetBundle:
    """Diabetes 130-US hospitals: 30-day readmission from 101,766 encounters.

    Preprocessing decisions that matter for leakage and for the benchmark's
    meaning (all documented in docs/PROTOCOL.md):

    * encounters that ended in death or hospice are dropped, because "readmitted
      within 30 days" is undefined for them;
    * ``patient_nbr`` is returned as ``groups`` so cross-validation can keep all
      encounters of one patient in one fold;
    * ``diagnosis`` strings become ICD-9 chapter numbers (deterministic domain
      knowledge, not a learned statistic);
    * free-text high-cardinality fields (``medical_specialty``, ``payer_code``)
      are not encoded, only their presence, because encoding 70+ specialties by
      frequency would fit on data the fold may not have seen.
    """
    pd = optional_import("pandas", purpose="loading Diabetes 130-US hospitals")
    candidates = [
        path,
        os.path.join(data_dir, "diabetic_data.csv"),
        os.path.join(data_dir, "diabetes130", "diabetic_data.csv"),
        os.path.join(data_dir, "diabetes_130", "diabetic_data.csv"),
    ]
    resolved = _first_existing(candidates)
    frame = pd.read_csv(resolved, dtype=str, keep_default_na=False, na_values=[])

    required = {"encounter_id", "patient_nbr", "readmitted", *DIABETES_NUMERIC_COLUMNS}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{resolved} is missing required columns: {sorted(missing)}")

    keep = np.ones(len(frame), dtype=bool)
    if drop_expired and "discharge_disposition_id" in frame.columns:
        disposition = frame["discharge_disposition_id"].map(_to_float).to_numpy()
        keep &= ~np.isin(disposition, sorted(DIABETES_EXPIRED_DISPOSITIONS))
    frame = frame.loc[keep].reset_index(drop=True)

    values: list[np.ndarray] = []
    names: list[str] = []

    def add(column: str, array: np.ndarray) -> None:
        values.append(np.asarray(array, dtype=np.float64))
        names.append(column)

    add("age_index", frame["age"].map(_age_index).to_numpy())
    add("gender", frame.get("gender", pd.Series([""] * len(frame))).map(lambda v: DIABETES_GENDER.get(str(v).strip(), float("nan"))).to_numpy())
    add("race_code", frame.get("race", pd.Series([""] * len(frame))).map(lambda v: DIABETES_RACE.get(str(v).strip(), float("nan"))).to_numpy())
    add("weight_lb_mid", frame["weight"].map(_weight_index).to_numpy() if "weight" in frame.columns else np.full(len(frame), np.nan))
    for column in ("admission_type_id", "discharge_disposition_id", "admission_source_id"):
        add(column, frame[column].map(lambda v, c=column: _id_code(v, c)).to_numpy())
    for column in DIABETES_NUMERIC_COLUMNS:
        add(column, frame[column].map(_to_float).to_numpy())
    for column in ("diag_1", "diag_2", "diag_3"):
        add(f"{column}_chapter", frame[column].map(icd9_chapter).to_numpy() if column in frame.columns else np.full(len(frame), np.nan))
    add("max_glu_serum", frame.get("max_glu_serum", pd.Series(["None"] * len(frame))).map(_glu_level).to_numpy())
    add("A1Cresult", frame.get("A1Cresult", pd.Series(["None"] * len(frame))).map(_a1c_level).to_numpy())
    for column in DIABETES_DRUG_COLUMNS:
        if column in frame.columns:
            add(f"drug_{column}", frame[column].map(_drug_level).to_numpy())
    add("change", frame.get("change", pd.Series(["No"] * len(frame))).map(_binary_flag).to_numpy())
    add("diabetesMed", frame.get("diabetesMed", pd.Series(["No"] * len(frame))).map(_binary_flag).to_numpy())
    if include_specialty_flag:
        add("specialty_recorded", (frame.get("medical_specialty", pd.Series([""] * len(frame))).str.strip() != "?").to_numpy().astype(np.float64))
        add("payer_code_recorded", (frame.get("payer_code", pd.Series([""] * len(frame))).str.strip() != "?").to_numpy().astype(np.float64))

    X = np.column_stack(values) if values else np.empty((len(frame), 0))
    positive = frame["readmitted"].str.strip() == target
    y = positive.to_numpy().astype(np.int8)
    groups = frame["patient_nbr"].to_numpy().astype(np.int64)

    spec = get_spec("diabetes130")
    bundle = DatasetBundle(
        name="diabetes130",
        X=X,
        y=y,
        feature_names=names,
        groups=groups,
        time_index=None,
        categorical_mask=np.array(
            [n in {"gender", "race_code", "admission_type_id", "discharge_disposition_id", "admission_source_id"} or n.startswith("drug_") for n in names],
            dtype=bool,
        ),
        meta={
            "source_path": resolved,
            "target_definition": f"readmitted == '{target}'",
            "rows_before_expired_filter": int(len(keep)),
            "rows_dropped_expired_or_hospice": int((~keep).sum()),
            "n_unique_patients": int(len(np.unique(groups))),
            "license": spec.license,
            "doi": spec.doi,
            "notes": "medical_specialty and payer_code are represented by presence flags only",
        },
    )
    return bundle


# ---------------------------------------------------------------------------
# Thyroid (clinical, small, informative missingness)
# ---------------------------------------------------------------------------

THYROID_COLUMNS = (
    "class",
    "age",
    "sex",
    "on_thyroxine",
    "query_on_thyroxine",
    "on_antithyroid_medication",
    "thyroid_surgery",
    "query_hypothyroid",
    "query_hyperthyroid",
    "pregnant",
    "sick",
    "tumor",
    "lithium",
    "goitre",
    "TSH_measured",
    "TSH",
    "T3_measured",
    "T3",
    "TT4_measured",
    "TT4",
    "T4U_measured",
    "T4U",
    "FTI_measured",
    "FTI",
    "TBG_measured",
    "TBG",
)
THYROID_NUMERIC = ("age", "TSH", "T3", "TT4", "T4U", "FTI", "TBG")
THYROID_FLAGS = tuple(c for c in THYROID_COLUMNS if c not in ("class", "age", "sex", *THYROID_NUMERIC))


def load_thyroid(data_dir: str = "data/raw", path: str | None = None, filename: str = "hypothyroid.data") -> DatasetBundle:
    """Thyroid hypothyroid vs negative: 3,163 records, 4.77 % positive.

    ``hypothyroid.data`` is the 26-column binary subset of the Garavan Institute
    archive (the other files in the same zip are multi-class variants). A ``?``
    means the assay was not ordered, which is why the ``*_measured`` flags are
    kept as features alongside the values.
    """
    candidates = [
        path,
        os.path.join(data_dir, "thyroid", filename),
        os.path.join(data_dir, filename),
        os.path.join(data_dir, "thyroid_disease", filename),
    ]
    resolved = _first_existing(candidates)

    rows: list[list[str]] = []
    with open(resolved, newline="", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("|"):
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < len(THYROID_COLUMNS):
                continue
            rows.append(parts[: len(THYROID_COLUMNS)])
    if not rows:
        raise ValueError(f"no parsable records in {resolved}")

    labels = []
    for parts in rows:
        token = parts[0].lower()
        if token in {"hypothyroid", "1", "yes", "true"}:
            labels.append(1)
        elif token in {"negative", "0", "no", "false"}:
            labels.append(0)
        else:
            raise ValueError(f"unexpected class label {parts[0]!r} in {resolved}")
    y = np.asarray(labels, dtype=np.int8)

    names: list[str] = []
    columns: list[np.ndarray] = []
    for idx, column in enumerate(THYROID_COLUMNS[1:], start=1):
        raw = [parts[idx] for parts in rows]
        if column == "sex":
            column_values = np.array(
                [1.0 if v.strip().upper() == "M" else 0.0 if v.strip().upper() == "F" else float("nan") for v in raw],
                dtype=np.float64,
            )
        elif column in THYROID_NUMERIC:
            column_values = np.array([_to_float(v) for v in raw], dtype=np.float64)
        else:
            column_values = np.array(
                [1.0 if v.strip().lower() in {"t", "y", "true"} else 0.0 if v.strip().lower() in {"f", "n", "false"} else float("nan") for v in raw],
                dtype=np.float64,
            )
        columns.append(column_values)
        names.append(column)

    X = np.column_stack(columns)
    spec = get_spec("thyroid")
    return DatasetBundle(
        name="thyroid",
        X=X,
        y=y,
        feature_names=names,
        groups=None,
        time_index=None,
        categorical_mask=np.array([n in {"sex"} or n in THYROID_FLAGS for n in names], dtype=bool),
        meta={
            "source_path": resolved,
            "target_definition": "class == 'hypothyroid'",
            "license": spec.license,
            "doi": spec.doi,
            "notes": "'?' is preserved as NaN; *_measured flags indicate whether an assay was ordered",
        },
    )


# ---------------------------------------------------------------------------
# PhysioNet 2019 sepsis (clinical time series -> patient-level table)
# ---------------------------------------------------------------------------

SEPSIS_VITALS = ("HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2")
SEPSIS_LABS = (
    "BaseExcess",
    "HCO3",
    "FiO2",
    "pH",
    "PaCO2",
    "SaO2",
    "AST",
    "BUN",
    "Alkalinephos",
    "Calcium",
    "Chloride",
    "Creatinine",
    "Bilirubin_direct",
    "Glucose",
    "Lactate",
    "Magnesium",
    "Phosphate",
    "Potassium",
    "Bilirubin_total",
    "TroponinI",
    "Hct",
    "Hgb",
    "PTT",
    "WBC",
    "Fibrinogen",
    "Platelets",
)
SEPSIS_STATIC = ("Age", "Gender", "HospAdmTime")
SEPSIS_VARIABLES = SEPSIS_VITALS + SEPSIS_LABS


def find_sepsis_files(data_dir: str) -> list[str]:
    """Locate per-patient ``*.psv`` files under the usual layouts."""
    patterns = [
        os.path.join(data_dir, "sepsis2019", "training_set*", "p*.psv"),
        os.path.join(data_dir, "sepsis2019", "**", "p*.psv"),
        os.path.join(data_dir, "training_set*", "p*.psv"),
        os.path.join(data_dir, "**", "p*.psv"),
    ]
    for pattern in patterns:
        found = sorted(glob.glob(pattern, recursive=True))
        if found:
            return found
    raise FileNotFoundError(
        f"no PhysioNet 2019 *.psv files under {data_dir!r}. "
        "Run: python -m src.data.download --dataset sepsis2019 --max-patients 2000"
    )


def load_sepsis2019(
    data_dir: str = "data/raw",
    window_hours: int = 24,
    min_hours: int = 6,
    max_patients: int | None = None,
    label_window: str = "stay",
) -> DatasetBundle:
    """Patient-level table from the hourly challenge records.

    Features are summary statistics (mean / min / max / last / observed fraction)
    of vitals and labs over the first ``window_hours`` ICU hours, plus age,
    gender, admission offset and the observed length of the window. The label is
    Sepsis-3 onset, either anywhere in the stay (``label_window='stay'``, the
    default: onset after the feature window is the thing being predicted) or
    inside the window (``label_window='window'``).
    """
    if label_window not in {"stay", "window"}:
        raise ValueError("label_window must be 'stay' or 'window'")
    files = find_sepsis_files(data_dir)
    if max_patients is not None:
        files = files[: int(max_patients)]

    names: list[str] = []
    for variable in SEPSIS_VARIABLES:
        names.extend([f"{variable}_mean", f"{variable}_min", f"{variable}_max", f"{variable}_last", f"{variable}_obs"])
    names.extend([f"{s}_value" for s in SEPSIS_STATIC])
    names.extend(["window_hours_observed", "total_hours", "n_rows_window"])

    rows: list[np.ndarray] = []
    labels: list[int] = []
    patient_ids: list[int] = []
    skipped = 0

    for path in files:
        with open(path, newline="", encoding="utf-8", errors="replace") as handle:
            reader = csv.DictReader(handle, delimiter="|")
            window: list[dict[str, str]] = []
            stay_sepsis = 0
            window_sepsis = 0
            total_hours = 0.0
            static: dict[str, float] = {}
            for record in reader:
                total_hours += 1
                if stay_sepsis == 0 and _to_float(record.get("SepsisLabel", "0")) >= 1.0:
                    stay_sepsis = 1
                hour_index = _to_float(record.get("ICULOS", "nan"))
                if np.isnan(hour_index):
                    hour_index = float(total_hours)
                if hour_index <= window_hours:
                    window.append(record)
                    if window_sepsis == 0 and _to_float(record.get("SepsisLabel", "0")) >= 1.0:
                        window_sepsis = 1
                if not static:
                    for key in SEPSIS_STATIC:
                        static[key] = _to_float(record.get(key, "nan"))
        if len(window) < int(min_hours):
            skipped += 1
            continue
        values: list[float] = []
        for variable in SEPSIS_VARIABLES:
            series = np.array([_to_float(rec.get(variable, "nan")) for rec in window], dtype=np.float64)
            observed = series[~np.isnan(series)]
            if observed.size == 0:
                values.extend([np.nan, np.nan, np.nan, np.nan, 0.0])
            else:
                values.extend(
                    [
                        float(np.mean(observed)),
                        float(np.min(observed)),
                        float(np.max(observed)),
                        float(observed[-1]),
                        float(observed.size / len(window)),
                    ]
                )
        values.extend([static.get(key, float("nan")) for key in SEPSIS_STATIC])
        values.append(float(len(window)))
        values.append(float(total_hours))
        values.append(float(len(window)))
        rows.append(np.asarray(values, dtype=np.float64))
        labels.append(stay_sepsis if label_window == "stay" else window_sepsis)
        stem = os.path.basename(path)
        digits = "".join(ch for ch in stem if ch.isdigit())
        patient_ids.append(int(digits) if digits else len(patient_ids))

    if not rows:
        raise ValueError(
            f"no patient had at least {min_hours} hours in the first {window_hours} h; "
            "lower min_hours or check the files"
        )

    X = np.vstack(rows)
    y = np.asarray(labels, dtype=np.int8)
    spec = get_spec("sepsis2019")
    return DatasetBundle(
        name="sepsis2019",
        X=X,
        y=y,
        feature_names=names,
        groups=np.asarray(patient_ids, dtype=np.int64),
        time_index=None,
        categorical_mask=np.zeros(len(names), dtype=bool),
        meta={
            "n_files_found": len(files),
            "n_patients_used": len(rows),
            "n_patients_skipped_short_stay": int(skipped),
            "window_hours": int(window_hours),
            "min_hours": int(min_hours),
            "label_rule": "any SepsisLabel==1 in the stay" if label_window == "stay" else "any SepsisLabel==1 in the window",
            "license": spec.license,
            "doi": spec.doi,
        },
    )
