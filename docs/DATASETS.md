# Datasets: provenance, licence and the quirks that matter

Everything below was checked against the provider on **2026-11-29**. Row counts, class balances
and missingness marked *(measured)* were computed from the downloaded files with
`src/data/loaders.py`; the same numbers are produced at run time and stored in
`results/<dataset>_run_manifest.json`, so a drift in the source would be visible.

No dataset is redistributed by this repository. `python -m src.data.download` fetches each one
from its own provider under its own licence.

---

## 1. ULB Credit Card Fraud Detection — financial reference

| | |
| --- | --- |
| Source | Machine Learning Group, Université Libre de Bruxelles (2013) |
| Landing page | <https://www.openml.org/d/1597> (OpenML dataset 1597, "creditcard", v1) |
| Mirror used by the downloader | `sklearn.datasets.fetch_openml(data_id=1597)` → `data/raw/creditcard.csv` |
| Licence | ODbL v1.0 for the database, DbCL v1.0 for the contents (author-published); the OpenML mirror lists the licence field as "Public" |
| Licence text | <https://opendatacommons.org/licenses/odbl/1-0/> |
| Rows | 284,807 *(measured)* |
| Positives | 492 → 0.1727 % *(measured)* |
| Columns | `Time`, `V1`–`V28`, `Amount`, `Class` |

**What the loader keeps.** The 28 PCA components as they are, `log1p(Amount)` (the raw amount
spans four orders of magnitude), and `Time` as the **ordering key** for a chronological split —
not as a feature, because the collection window is not a property of a transaction. The model
therefore sees 29 features.

**Quirks.**
- The Kaggle original requires an account; the OpenML mirror does not. If OpenML is unreachable,
  place `creditcard.csv` at `data/raw/creditcard.csv` and the loader will use it.
- There is no missingness in the file, which is exactly why it is a useful contrast: the
  clinical datasets are the ones that introduce it.
- `Time` restarts every two days in the original release; a chronological fold is still valid
  because it only relies on order.

**Citation.** Dal Pozzolo, A., Caelen, O., Le Borgne, Y.-A., Waterschoot, S., & Bontempi, G.
(2015). *Learned lessons in credit card fraud detection from a practitioner perspective.*
Expert Systems with Applications, 41(10), 4915–4928.

---

## 2. UCI Diabetes 130-US Hospitals for Years 1999–2008 — primary clinical target

| | |
| --- | --- |
| Landing page | <https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008> |
| Download | <https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip> (verified HTTP 200) |
| Licence | **CC BY 4.0** — <https://creativecommons.org/licenses/by/4.0/> |
| DOI | `10.24432/C5230J` |
| Rows | 101,766 encounters from 71,518 patients *(measured)* |
| Positives | `readmitted == '<30'`: 11,357 (11.16 %, measured) |
| Missingness (measured) | weight 96.9 %, medical_specialty 49.1 %, payer_code 39.6 %, race 2.2 %, diag_3 1.4 % |

**Target.** The three-level `readmitted` column (`NO`, `>30`, `<30`) collapses to a binary
"readmitted within 30 days". That is the definition used by Strack et al. and the one every
published model reports, so numbers stay comparable.

**Rows dropped.** Encounters ending in death or hospice
(`discharge_disposition_id` ∈ {11, 13, 14, 19, 20, 21}) are removed, following Strack et al.:
a patient who died cannot be readmitted, and keeping them encodes an outcome as a feature.
After this filter the loader holds **99,343 encounters from 69,990 patients with 11.39 %
positives** *(measured)*. The count of removed rows is recorded in the bundle metadata.

**Grouping.** `patient_nbr` is returned as the grouping key, so every encounter of a patient
lands in one fold. Ignoring this inflates scores: 30 % of encounters belong to repeat patients.

**Encoding (deterministic, no statistics learned from data).**
- `age` band → decade index; `weight` band → midpoint in pounds (96.9 % missing anyway);
- `diag_1..3` ICD-9 codes → chapter number (1–17, plus 18 for `V`, 19 for `E` codes) — domain
  knowledge, not a data-derived mapping;
- drug columns → ordinal dose trajectory (`No` 0, `Steady` 1, `Down` 2, `Up` 3);
- `max_glu_serum` / `A1Cresult` → `None` = missing, `Norm` 0, `>200`/`>7` 1, `>300`/`>8` 2;
- `medical_specialty` and `payer_code` are **not** encoded (70+ / 5 levels, and frequency
  encoding would fit on rows the fold may not have seen); only their *presence* is kept, because
  documentation quality is itself a signal;
- "not available / NULL / not mapped" values of `admission_type_id`, `discharge_disposition_id`
  and `admission_source_id` become `NaN`, not a category with the lowest code.

**Citation.** Strack, B., DeShazo, J. P., Gennings, C., Olmo, J. L., Ventura, S., Cios, K. J., &
Clore, J. N. (2014). *Impact of HbA1c measurement on hospital readmission rates: analysis of
70,000 clinical database patient records.* BioMed Research International, 2014, 781670.
Dataset: UCI Machine Learning Repository, doi:10.24432/C5230J.

---

## 3. UCI Thyroid Disease (Garavan Institute) — small clinical set with informative missingness

| | |
| --- | --- |
| Landing page | <https://archive.ics.uci.edu/dataset/102/thyroid+disease> |
| Download | <https://archive.ics.uci.edu/static/public/102/thyroid+disease.zip> (verified HTTP 200) |
| Licence | **CC BY 4.0** |
| DOI | `10.24432/C5D010` |
| File used | `hypothyroid.data` — 3,163 records, 26 columns |
| Positives | `hypothyroid`: 151 (4.77 %, measured) |
| Missingness (measured) | TBG 91.8 %, T3 22.0 %, TSH 14.8 %, TT4 7.9 %, T4U 7.8 %, FTI 7.8 %, age 14.1 %, sex 2.3 % |

**Why this file.** The archive holds ten related databases. `hypothyroid.data` is the clean
binary subset (hypothyroid vs negative) with the original "lab not ordered" gaps intact; the
`allbp`/`allhypo`/`allrep`/`allhyper` files are 2,800-row multi-class variants on a different
30-column layout and are not used.

**A `?` means the assay was not ordered**, and the file also carries the `*_measured` flags.
Both are kept: the value (missing → `NaN`, imputed in-fold) and the fact that it was missing.
That pairing is the reason this dataset can separate "the model needs the lab value" from "the
model needs to know whether the lab was ordered".

**Citation.** Quinlan, J. R. (1986). *Thyroid Disease* [Dataset]. UCI Machine Learning
Repository. doi:10.24432/C5D010. Records supplied by the Garavan Institute, Sydney.

---

## 4. PhysioNet/CinC Challenge 2019 — early sepsis prediction

| | |
| --- | --- |
| Landing page | <https://physionet.org/content/challenge-2019/1.0.0/> |
| Files | <https://physionet.org/files/challenge-2019/1.0.0/training/training_setA/> (one `.psv` per patient) |
| Access | open — no credentialing, no login (verified: an individual `.psv` returns HTTP 200) |
| Licence | resource page: **CC BY 4.0**; the shipped `LICENSE.txt` is the **ODbL v1.0** — both recorded |
| Scale | 40,336 patients: set A 20,336, set B 20,000 |
| Positives | ≈9.7 % of patients, ≈2.4 % of hourly rows *(measured on the first 300 set-A patients)* |

**Feature construction.** One row per patient: for each of 8 vitals and 26 lab variables, the
mean, minimum, maximum, last observed value and observed fraction over the first 24 ICU hours
(`window_hours`), plus `Age`, `Gender`, `HospAdmTime`, observed window length and total stay
length. Patients with fewer than `min_hours` (default 6) hours in that window are skipped.

**Label.** `SepsisLabel` follows the challenge definition (1 from 6 h before Sepsis-3 onset).
The default `label_window: stay` labels a patient positive if sepsis occurs **at any point in
the stay**, while features stop at hour 24 — so the task is genuinely anticipatory. With
`label_window: window` only onset inside the feature window counts.

**Quirks.**
- There is no archive on the server; the downloader fetches per-patient files (parallel,
  resumable, `--max-patients` to bound a pilot). `SHA256SUMS.txt` is published at the resource
  root for integrity checks of the full tree.
- Lab columns are mostly empty: a panel is charted a few times per stay, so the missing-indicator
  channels carry a large share of the signal. That is the reason this dataset is in the suite.
- Prevalence depends on the subset fetched; the loader reports the exact figure rather than
  hard-coding one.

**Citation.** Reyna, M. A., Josef, C. S., Jeter, R., Shashikumar, S. P., Moody, B., Westover,
M. B., Sharma, A., Nemati, S., & Clifford, G. D. (2020). *Early prediction of sepsis from
clinical data: the PhysioNet/Computing in Cardiology Challenge 2019.* Critical Care Medicine,
48(2), 210–217.

---

## 5. Synthetic (`--dataset synthetic`)

Generated by `src/data/synthetic.py` with NumPy only: a latent linear score over three
informative features plus correlated "lab" noise, thresholded so the requested prevalence is
hit exactly; optional MCAR missingness and label-noise injection. It exists so the whole
pipeline can be exercised (and unit tested) without a download and with a known signal-to-noise
ratio. **No scientific claim in this repository rests on it.**

---

## Licence summary

| Dataset | Licence | Redistribution in this repo |
| --- | --- | --- |
| ULB | ODbL v1.0 / DbCL v1.0 | none (downloaded by the user) |
| Diabetes-130 | CC BY 4.0 | none |
| Thyroid | CC BY 4.0 | none |
| Sepsis-2019 | CC BY 4.0 (page) / ODbL v1.0 (file) | none |
| Code | MIT | yes |

If you publish results from this benchmark, attribute each dataset as listed above; CC BY 4.0
and ODbL both require attribution, and ODbL additionally requires share-alike for derived
*database* products (a trained model is not one).
