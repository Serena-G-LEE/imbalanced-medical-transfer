# imbalanced-medical-transfer

**Do the imbalance recipes that work in fraud detection still work on clinical tables?**

This repository is a cross-domain benchmark. It takes the treatments that are standard in
financial fraud detection — an unweighted gradient-boosted model, `scale_pos_weight`, SMOTE,
focal loss, and a balanced-bagging undersampling ensemble — and re-runs them, unchanged in
spirit and evaluated by identical code, on clinical tabular data that has two properties the
fraud datasets do not: **real missingness that is itself informative**, and **labels that
carry coding noise**.

The point is not to find a winner on one dataset. It is to measure *where the transfer breaks*
and to attribute the break to a mechanism (missing cells, missingness that depends on the
patient, corrupted labels, or both at once) rather than to a dataset.

---

## The research question

An imbalance technique is a statement about a loss or a sampling distribution. Fraud features
are engineered, dense and complete; clinical features are charted only when someone orders the
test, and "not charted" correlates with how sick the patient is. So a method can be sound in
both domains and still lose its advantage on transfer, for at least three distinguishable
reasons:

1. **Missingness destroys the geometry the method relies on.** SMOTE interpolates between
   neighbours; when a third of the cells in a lab block are absent, the imputed values flatten
   the neighbourhoods and synthetic points are drawn between patients who are not similar.
2. **The signal is in the missingness itself.** A `*_measured` flag or a missing indicator is
   often predictive (a lactate that was never ordered says something). Reweighting or
   resampling the minority class changes how the model trades that signal against recall.
3. **Labels are noisy in a class-asymmetric way.** Readmission and sepsis labels under-count
   events (a readmission to another hospital is invisible). Re-weighting amplifies whatever
   label noise is present, so a recipe that helps on clean fraud labels can hurt here.

The repository therefore reports, for every method × backend × dataset cell: ranking quality
(PR-AUC, ROC-AUC), an operating point chosen on held-out validation data (F1, recall at a 1 % /
5 % false-positive budget), and probability quality (Brier score, ECE) — under a grid of
degradations applied to raw data before preprocessing.

## What is compared

| Method | What it changes | Reference |
| --- | --- | --- |
| `unweighted` | nothing — the control condition | — |
| `class_weight` | `scale_pos_weight = (n_neg / n_pos) ** balance_power`, computed on the training fold | standard XGBoost / LightGBM practice |
| `smote` | fold-local SMOTE oversampling in standardised space, own NumPy implementation | Chawla et al., 2002 |
| `focal_loss` | focal loss with α-balancing and γ-focusing, custom gradient/Hessian for both boosters | Lin et al., 2017 |
| `balanced_bagging` | bagged models, each on **all** positives + a fresh negative subsample (the undersampling-ensemble family, incl. SPE-style positive-preserving undersampling) | standard ensemble undersampling |

Every method runs on both **XGBoost** and **LightGBM**, with one shared hyper-parameter set per
backend, so a difference between cells is the imbalance treatment and not the model capacity.

## Datasets

All four are open: no credentialed DUA, no login, no API key. Licences, DOIs and URLs were
checked against the providers on **2026-11-29**; row counts and class balance marked *(measured)*
were computed from the downloaded files. Details and quirks: [`docs/DATASETS.md`](docs/DATASETS.md).

| Dataset | Domain | Rows | Features | Minority class | Licence | DOI |
| --- | --- | ---: | ---: | ---: | --- | --- |
| ULB Credit Card Fraud | finance (reference) | 284,807 | 29 | 0.173 % *(measured: 492)* | ODbL v1.0 / DbCL v1.0 | — |
| UCI Diabetes 130-US Hospitals | clinical | 101,766 → 99,343 after exclusions | 47 | 11.16 % → 11.39 % *(measured)* | CC BY 4.0 | `10.24432/C5230J` |
| UCI Thyroid (hypothyroid) | clinical | 3,163 | 25 | 4.77 % *(measured: 151)* | CC BY 4.0 | `10.24432/C5D010` |
| PhysioNet/CinC 2019 Sepsis | clinical | 40,336 patients | 174 summary stats | ≈9.7 % of patients *(measured on 300 patients)* | CC BY 4.0 (page) / ODbL v1.0 (`LICENSE.txt`) | — |

Why these four: ULB is the domain where the recipes were tuned (an extreme 0.17 % positive
rate, no missingness); Diabetes-130 brings real, heavily skewed missingness (weight 97 %
absent, specialty 49 %) at a moderate 11 % prevalence with repeated patients; Thyroid is small
enough to run the whole grid and has *informative* assay missingness; Sepsis is the sparse,
hourly, high-acuity case with a ~10 % patient-level event rate and labs that are mostly absent.

> **Licence note (Sepsis).** The PhysioNet resource page states *Creative Commons Attribution
> 4.0 International*, while the `LICENSE.txt` shipped with the files is the *ODC Open Database
> License v1.0*. Both are recorded in `src/data/schema.py` and in `docs/DATASETS.md`; the data
> is redistributed by nobody here — every dataset is downloaded by the user.

## Protocol in one screen

The full reasoning and every leak path that was closed is in [`docs/PROTOCOL.md`](docs/PROTOCOL.md).

1. **Raw data keeps its `NaN`s.** Loaders never impute; missingness is data.
2. **Folds respect the unit of independence.** Diabetes-130 is grouped by `patient_nbr`
   (71 k patients, 102 k encounters), ULB can be split chronologically on `Time`, the rest use
   stratified folds. `assert_no_group_leakage` runs on every grouped split.
3. **Preprocessing is fitted inside the fold** — median, scale and the set of missing-indicator
   columns come from the training rows only.
4. **The operating threshold comes from an inner validation split**, never from the test fold.
5. **Degradation is applied to raw arrays before preprocessing**, so the imputer is fitted on
   corrupted data exactly as it would be in deployment. Test-side degradations reuse one trained
   model; train-side degradations retrain (and are labelled `apply_to: train`).
6. **Every cell is reported over seeds × folds** as mean ± standard deviation, with per-fold CSVs
   kept for audit and the realised corruption rates written next to the metrics.

## Repository layout

```
configs/                     one YAML per dataset + a no-download smoke config
  ulb_baseline.yaml          finance reference (2 seeds, 7 conditions)
  diabetes130_baseline.yaml  clinical, grouped by patient, 11 conditions
  thyroid_baseline.yaml      clinical, small, full grid
  sepsis2019_baseline.yaml   clinical, patient-level hourly aggregation
  synthetic_smoke.yaml       end-to-end check without any download
src/
  data/
    schema.py                verified registry: licence, DOI, prevalence, missingness
    loaders.py               ULB / Diabetes-130 / Thyroid / Sepsis -> DatasetBundle
    download.py              download CLI (per-file fetch for PhysioNet)
    split.py                 stratified / stratified-group / expanding-window time folds
    preprocess.py            fold-local median imputation + missing indicators + scaling
    corruption.py            MCAR / MAR missingness and class-asymmetric label noise
    synthetic.py             NumPy generator used by the tests and the smoke run
  methods/
    backends.py              XGBoost / LightGBM wrappers (lazy imports)
    baseline.py              unweighted control
    class_weight.py          scale_pos_weight from the training fold
    smote.py                 NumPy SMOTE, fold-local, own scaler
    focal_loss.py            focal loss (analytic gradient, Gauss-Newton curvature)
    balanced_bagging.py      positive-preserving undersampling ensemble
  evaluation/
    metrics.py               PR-AUC, ROC-AUC, F1, recall@FPR, precision@recall, Brier, ECE
    stats.py                 multi-run aggregation, bootstrap CIs, paired differences, Holm
    visualization.py         PR curves, reliability diagrams, degradation bars
  experiments/runner.py      the protocol, in one auditable place
  config.py                  defaults, merge, validation
run_experiment.py            CLI
tests/                       185 unit tests, runnable without the ML stack
docs/                        dataset provenance and experimental protocol
```

## Install and get the data

```bash
git clone https://github.com/Serena-G-LEE/imbalanced-medical-transfer.git
cd imbalanced-medical-transfer
pip install -r requirements.txt

python -m src.data.download --dataset all                # ULB, Diabetes-130, Thyroid
python -m src.data.download --dataset sepsis2019 --max-patients 4000
```

PowerShell, one line:

```powershell
git clone https://github.com/Serena-G-LEE/imbalanced-medical-transfer.git; cd imbalanced-medical-transfer; pip install -r requirements.txt; python -m src.data.download --dataset all
```

Notes:
- raw data goes to `data/raw/` and is **git-ignored**; nothing clinical is redistributed here;
- ULB comes from the OpenML mirror (dataset 1597); if that is unavailable, put Kaggle's
  `creditcard.csv` at `data/raw/creditcard.csv`;
- PhysioNet ships one `.psv` per patient (no archive), so the downloader fetches files in
  parallel and `--max-patients` bounds a pilot;
- `data/raw/<dataset>_download_manifest.json` records URL, byte size, SHA-256 and time.

## Running an experiment

```bash
# what exists
python run_experiment.py --list-datasets
python run_experiment.py --list-methods

# validate a config without touching data
python run_experiment.py --dataset diabetes130 --dry-run

# pilot: one seed, two folds, XGBoost cells only
python run_experiment.py --dataset diabetes130 --seeds 42 --max-folds 2 --backends xgboost

# the benchmark as configured (both backends, 3 seeds, 5 folds, full corruption grid)
python run_experiment.py --dataset diabetes130 --config configs/diabetes130_baseline.yaml

# no download needed: whole pipeline on synthetic data
python run_experiment.py --dataset synthetic --config configs/synthetic_smoke.yaml
```

Selection rules: `--methods` matches an exact cell label first (`unweighted_lgbm`), otherwise
every cell of that method family; `--backends` narrows to one booster. A missing booster is
detected *before* the first model is trained.

## Outputs

Everything is written with the dataset name first, so a CSV out of context still says which
cohort it belongs to:

| File | One row per | Use |
| --- | --- | --- |
| `results/<dataset>_fold_metrics.csv` | seed × fold × method × condition | audit: metrics, confusion counts, realised missing/noise rates, fit time |
| `results/<dataset>_summary_metrics.csv` | method × condition | headline table: `*_mean`, `*_std`, `*_n`, and `delta_*_vs_clean` |
| `results/<dataset>_robustness_metrics.csv` | method × condition | the transfer table: PR-AUC, recall@1 % FPR, ECE, Brier and their change under degradation |
| `results/<dataset>_run_manifest.json` | run | resolved config, dataset summary, fold audit, library versions, git SHA, paths |
| `results/figures/<dataset>_*.png` | — | degradation bars per condition |

## Verification

```bash
python -m compileall -q src run_experiment.py tests   # syntax gate
python -m tests.run_tests                             # 187 unit tests
IMT_BLOCK_OPTIONAL=1 python -m tests.run_tests        # same suite, ML stack blocked
```

(`make compile`, `make test`, `make test-numpy-only` and `make smoke` are the same commands.)

On PowerShell:

```powershell
$env:IMT_BLOCK_OPTIONAL=1; python -m tests.run_tests; Remove-Item Env:\IMT_BLOCK_OPTIONAL
```

`make test-numpy-only` is the important one: the metrics, splits, corruption, loaders and the
runner itself must work with nothing but NumPy, so that a reported number cannot depend on a
library silently changing behaviour. The focal-loss gradient is checked against finite
differences of the loss; the splits are checked for group leakage; the preprocessor is checked
to never learn at transform time.

**Pipeline check on real data** (single seed, deliberately small — this is a correctness check,
not the study):

| Dataset / cell | PR-AUC clean | PR-AUC with 25 % MCAR missingness | ECE clean |
| --- | ---: | ---: | ---: |
| Thyroid, unweighted / xgboost | 0.910 | 0.757 | 0.011 |
| Thyroid, focal loss / xgboost | 0.871 | 0.796 | 0.079 |
| Thyroid, balanced bagging / xgboost | 0.876 | 0.682 | 0.048 |
| Diabetes-130, unweighted / xgboost | 0.430 | 0.428 | 0.335 |
| ULB, unweighted / xgboost | 0.884 | 0.754 | 0.000 |

The commands were `--seeds 42 --max-folds 2` (thyroid) and `--seeds 42 --max-folds 1`
(diabetes, ulb) with `--backends xgboost`.

## Benchmark results

Full baseline runs across all four datasets (both XGBoost and LightGBM backends, 5-fold CV;
ULB: 2 seeds = 10 runs/cell, Thyroid / Diabetes-130 / Sepsis-2019: 3 seeds = 15 runs/cell;
Sepsis-2019 run on 1,999 patients). Values are `PR-AUC` mean ± std and `ECE` mean:

| Dataset | Best clean (`PR-AUC`, `ECE`) | Best under 25 % MCAR missingness (`PR-AUC`) | Notable failure / reversal |
| --- | --- | --- | --- |
| **ULB** (0.173 % pos) | `unweighted` XGB (`0.848±0.037`, `0.000`) / `focal_loss` XGB (`0.847`, `0.014`) | `focal_loss_lgbm` (`0.747±0.040`, `missing_40`: `0.612`) | `class_weight_lgbm` collapses at extreme imbalance (`0.031`); `smote` drops below `unweighted` at `missing_40` (`0.320` vs `0.566`) |
| **Thyroid** (4.77 % pos) | `class_weight` XGB (`0.921±0.029`, `0.010`) / `smote_lgbm` (`0.918`, `0.012`) | `focal_loss` XGB (`0.774±0.033`, `ECE`: `0.070`) | Rank reversal: `focal_loss` overtakes `unweighted` (`0.735`) at 25 % missingness, at the cost of higher ECE (`0.070` vs `0.029`) |
| **Diabetes-130** (11.39 % pos) | `focal_loss_lgbm` (`0.367±0.176`, `0.283`) / `focal_loss` XGB (`0.364`, `0.262`) | `focal_loss` XGB (`0.359±0.173`) / `focal_loss_lgbm` (`0.358`) | `unweighted` & `smote` show severe miscalibration (`ECE 0.36–0.37`); `focal_loss` leads PR-AUC across all missing/noise cells |
| **Sepsis-2019** (9.20 % pos) | `unweighted_lgbm` (`0.784±0.053`, `0.044`) / `class_weight_lgbm` (`0.783`, `0.043`) | `unweighted_lgbm` (`0.652±0.061`) / `class_weight_lgbm` (`0.651`) | `focal_loss` XGB drops sharply (`0.619` clean, `0.482` at `missing_25`); `balanced_bagging` lags in both PR-AUC (`0.744`) and ECE (`0.165`) |

Key takeaways:
1. **No single imbalance recipe transfers cleanly across domains.** `focal_loss_lgbm` is the most resilient under heavy missingness on ULB (`missing_40`: `0.612`) and `focal_loss` leads on Diabetes-130, yet `focal_loss` XGBoost underperforms badly on Sepsis-2019 (`0.619` vs `0.776` unweighted).
2. **SMOTE loses its advantage under missingness.** Across ULB (`missing_40`: `0.320` vs `0.566`), Diabetes-130, and Sepsis-2019, fold-local SMOTE fails to beat `unweighted` or `class_weight` once feature missingness rises.
3. **Extreme `scale_pos_weight` destabilises LightGBM.** With a ~577:1 ratio on ULB, `class_weight_lgbm` collapses (`PR-AUC 0.031`), whereas at clinical prevalence (5–11 %) `class_weight_lgbm` is competitive and ranks near the top on Thyroid and Sepsis-2019.
4. **Test-side label noise cannot be rescued by imbalance weighting.** Under 5–10 % symmetric test label noise, all methods drop together (e.g. Thyroid `0.92 → 0.51 → 0.41`), while 10 % train-side label noise inflates `balanced_bagging` / `class_weight` ECE (`0.20–0.40`).

## Branch strategy

`main` is never committed to directly. Work happens on a prefixed branch and lands through a
merge commit, so the graph keeps the history of each experiment.

| Prefix | Use |
| --- | --- |
| `feat/` | a new method, loader or experiment |
| `fix/` | a correction |
| `docs/` | README, protocol, provenance |
| `chore/` | tooling, licence, structure |
| `test/` | test-only changes |
| `exp/` | throw-away experiment branch |

```bash
git checkout -b feat/my-method
git commit -m "feat(methods): add ..."
git checkout main
git merge --no-ff feat/my-method -m "merge: my method"
git push origin main
```

Conventional Commits are used throughout. Details in [`CONTRIBUTING.md`](CONTRIBUTING.md).

## Reproducibility

- Every seed is explicit (`seeds:` in the config, `--seeds` on the CLI); each (seed, condition,
  fold, stage) draws from its own derived random stream, so adding a condition does not shift
  another condition's random numbers.
- The resolved config, library versions and git SHA are written into the run manifest; the
  manifest also records whether each backend could actually be imported, because an installed
  wheel that fails to load means its cells were not run.
- Determinism is covered by tests: the same seed produces identical metrics; a different seed
  changes the split.
- Runtime is dominated by the boosters: XGBoost with 300 trees at depth 4 takes a few seconds per
  fold on ~100 k rows. Start with `--seeds 42 --max-folds 1` and scale up.

## Citation and licence

Code: MIT (see [`LICENSE`](LICENSE)). Datasets keep their own licences and must be cited
individually — see [`docs/DATASETS.md`](docs/DATASETS.md) and [`CITATION.cff`](CITATION.cff).

If this benchmark is useful, cite the datasets it is built on (Strack et al. 2014 for
Diabetes-130; Quinlan 1986 for Thyroid; Reyna et al. 2020 for the 2019 sepsis challenge;
Dal Pozzolo et al. 2015 for ULB) alongside this repository.
