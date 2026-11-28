"""Verified dataset registry.

Every entry was checked against the provider on 2026-11-29: the landing page,
the license statement, the download URL, and, where the data was actually
downloaded, the row counts and class balance measured from the files. Numbers
marked *measured* come from the files themselves; numbers marked *reported* come
from the provider's documentation and are recomputed at load time anyway
(:class:`src.data.loaders.DatasetBundle` carries the exact values in ``meta``).

Nothing here is a guess. If a value could not be verified it is ``None`` and the
loader reports it instead.
"""

from __future__ import annotations

from dataclasses import dataclass, field

VERIFIED_ON = "2026-11-29"


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    title: str
    domain: str
    task: str
    target: str
    positive_label: str
    n_instances: int | None
    n_features: int | None
    minority_rate: float | None
    missingness: str
    group_key: str | None
    time_key: str | None
    license: str
    license_url: str
    doi: str | None
    homepage: str
    download_url: str
    citation: str
    notes: tuple[str, ...] = field(default_factory=tuple)

    def as_dict(self) -> dict[str, object]:
        return {k: v for k, v in self.__dict__.items()}


DATASETS: dict[str, DatasetSpec] = {
    "ulb": DatasetSpec(
        name="ulb",
        title="ULB Credit Card Fraud Detection (2013)",
        domain="finance",
        task="binary classification",
        target="Class",
        positive_label="fraudulent transaction",
        n_instances=284_807,
        n_features=29,
        minority_rate=0.001727,
        missingness="none (features are PCA components; missingness is not part of the task)",
        group_key=None,
        time_key="Time",
        license="ODbL v1.0 (database) / DbCL v1.0 (contents) — author-published; the OpenML mirror lists it as 'Public'",
        license_url="https://opendatacommons.org/licenses/odbl/1-0/",
        doi=None,
        homepage="https://www.openml.org/d/1597",
        download_url="https://www.openml.org/d/1597",
        citation=(
            "Dal Pozzolo, A., Caelen, O., Le Borgne, Y.-A., Waterschoot, S., & Bontempi, G. (2015). "
            "Learned lessons in credit card fraud detection from a practitioner perspective. "
            "Expert Systems with Applications, 41(10), 4915-4928."
        ),
        notes=(
            "492 frauds out of 284,807 transactions (0.1727%, measured on the downloaded file).",
            "The file has 30 columns; Time is kept as the ordering key, so the model sees 29 features (V1-V28 + log1p(Amount)).",
            "Time is seconds since the first transaction; a chronological split is available via cv.scheme=time.",
            "Financial reference baseline: the domain where the imbalance recipes being transferred were tuned.",
        ),
    ),
    "diabetes130": DatasetSpec(
        name="diabetes130",
        title="UCI Diabetes 130-US Hospitals for Years 1999-2008",
        domain="clinical",
        task="binary classification (early readmission)",
        target="readmitted",
        positive_label="readmitted within 30 days ('<30')",
        n_instances=101_766,
        n_features=47,
        minority_rate=0.1139,
        missingness=(
            "real clinical missingness recorded as '?': weight 96.9%, medical_specialty 49.1%, "
            "payer_code 39.6%, race 2.2%, diag_3 1.4% (measured)"
        ),
        group_key="patient_nbr",
        time_key=None,
        license="CC BY 4.0",
        license_url="https://creativecommons.org/licenses/by/4.0/",
        doi="10.24432/C5230J",
        homepage="https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008",
        download_url=(
            "https://archive.ics.uci.edu/static/public/296/"
            "diabetes+130-us+hospitals+for+years+1999-2008.zip"
        ),
        citation=(
            "Strack, B., DeShazo, J. P., Gennings, C., Olmo, J. L., Ventura, S., Cios, K. J., & Clore, J. N. (2014). "
            "Impact of HbA1c measurement on hospital readmission rates: analysis of 70,000 clinical database "
            "patient records. BioMed Research International, 2014, 781670. Dataset: UCI ML Repository, "
            "doi:10.24432/C5230J."
        ),
        notes=(
            "101,766 encounters from 71,518 unique patients (measured) — encounters are not independent, "
            "so cross-validation must be grouped by patient_nbr.",
            "Target is the 3-class 'readmitted' column collapsed to '<30' vs rest; 11,357 positives (11.16%, measured). "
            "After removing encounters that ended in death/hospice the loader keeps 99,343 encounters from 69,990 "
            "patients with a prevalence of 11.39% (measured).",
            "Encounters ending in death/hospice (discharge_disposition_id 11, 13, 14, 19, 20, 21) are excluded "
            "by default, following Strack et al.; they cannot be readmitted.",
        ),
    ),
    "thyroid": DatasetSpec(
        name="thyroid",
        title="UCI Thyroid Disease (Garavan Institute, hypothyroid subset)",
        domain="clinical",
        task="binary classification",
        target="class",
        positive_label="hypothyroid",
        n_instances=3_163,
        n_features=25,
        minority_rate=0.0477,
        missingness=(
            "laboratory values recorded as '?' when not ordered: TBG 91.8%, T3 22.0%, TSH 14.8%, "
            "TT4 7.9%, T4U 7.8%, FTI 7.8%, age 14.1%, sex 2.3% (measured)"
        ),
        group_key=None,
        time_key=None,
        license="CC BY 4.0",
        license_url="https://creativecommons.org/licenses/by/4.0/",
        doi="10.24432/C5D010",
        homepage="https://archive.ics.uci.edu/dataset/102/thyroid+disease",
        download_url="https://archive.ics.uci.edu/static/public/102/thyroid+disease.zip",
        citation=(
            "Quinlan, J. R. (1986). Thyroid Disease [Dataset]. UCI Machine Learning Repository. "
            "doi:10.24432/C5D010. Records supplied by the Garavan Institute, Sydney."
        ),
        notes=(
            "hypothyroid.data: 3,163 records, 151 hypothyroid (4.77%, measured) out of 26 columns.",
            "Missingness is informative: a '?' in TSH/T3/TT4/T4U/FTI means the assay was not ordered, "
            "and the accompanying *_measured flags are kept as features.",
            "The archive also ships multi-class variants (allbp/allhypo/allrep/allhyper, 2,800 rows each, "
            "30 columns); this benchmark uses the hypothyroid subset for a clean binary target.",
        ),
    ),
    "sepsis2019": DatasetSpec(
        name="sepsis2019",
        title="PhysioNet/Computing in Cardiology Challenge 2019 — Early Sepsis Prediction",
        domain="clinical",
        task="binary classification (patient-level early warning)",
        target="SepsisLabel",
        positive_label="Sepsis-3 onset during the ICU stay",
        n_instances=40_336,
        n_features=None,
        minority_rate=None,
        missingness=(
            "per-hour labs are charted only when ordered: in a 300-patient sample the core lab columns are "
            "absent most of the time (e.g. lactate, bilirubin, blood gas panels); vitals are denser"
        ),
        group_key="Patient_ID",
        time_key="ICULOS",
        license=(
            "PhysioNet resource page: Creative Commons Attribution 4.0 International; the shipped "
            "LICENSE.txt is the ODC Open Database License (ODbL) v1.0 — both statements are recorded here"
        ),
        license_url="https://physionet.org/content/challenge-2019/view-license/1.0.0/",
        doi=None,
        homepage="https://physionet.org/content/challenge-2019/1.0.0/",
        download_url="https://physionet.org/files/challenge-2019/1.0.0/training/",
        citation=(
            "Reyna, M. A., Josef, C. S., Jeter, R., Shashikumar, S. P., Moody, B., Westover, M. B., "
            "Sharma, A., Nemati, S., & Clifford, G. D. (2020). Early prediction of sepsis from clinical data: "
            "the PhysioNet/Computing in Cardiology Challenge 2019. Critical Care Medicine, 48(2), 210-217."
        ),
        notes=(
            "40,336 ICU patients in set A (20,336) + set B (20,000); files are one .psv per patient, 40 hourly "
            "columns plus Age/Gender/Unit1/Unit2/HospAdmTime/ICULOS/SepsisLabel.",
            "Open access: no credentialed DUA, no login — the files download directly (verified 2026-11-29). "
            "There is no archive zip on the server, so the downloader fetches per-patient files.",
            "Patient-level prevalence is ~9.7% and ~2.4% of hourly rows are labelled positive in a 300-patient "
            "set-A sample (measured 2026-11-29); the loader reports the exact figures for whatever subset is fetched.",
            "SepsisLabel is 1 from 6 h before Sepsis-3 onset onwards, following the challenge definition.",
        ),
    ),
    "synthetic": DatasetSpec(
        name="synthetic",
        title="Built-in synthetic clinical tabular generator (no download)",
        domain="synthetic",
        task="binary classification",
        target="label",
        positive_label="synthetic event",
        n_instances=None,
        n_features=None,
        minority_rate=None,
        missingness="configurable MCAR/MAR missingness",
        group_key=None,
        time_key=None,
        license="not applicable (generated)",
        license_url="",
        doi=None,
        homepage="",
        download_url="",
        citation="Generated by src/data/synthetic.py; no external data.",
        notes=(
            "Exists so that the whole pipeline (splits, methods, corruption grid, reporting) can be exercised "
            "and unit tested without any download, and so that the effect of a known signal-to-noise ratio "
            "can be checked before blaming a method.",
        ),
    ),
}

#: Datasets that need no download.
NO_DOWNLOAD = ("synthetic",)


def dataset_names() -> list[str]:
    return list(DATASETS)


def get_spec(name: str) -> DatasetSpec:
    key = str(name).strip().lower()
    if key not in DATASETS:
        raise KeyError(f"unknown dataset {name!r}; choose from {', '.join(DATASETS)}")
    return DATASETS[key]


def facts_table() -> list[dict[str, object]]:
    """Flat rows used by the README/docs generation and by ``--list-datasets``."""
    rows = []
    for spec in DATASETS.values():
        rows.append(
            {
                "dataset": spec.name,
                "domain": spec.domain,
                "instances": spec.n_instances,
                "features": spec.n_features,
                "minority_rate": spec.minority_rate,
                "license": spec.license,
                "doi": spec.doi,
            }
        )
    return rows
