# Experimental protocol

This document is the contract behind every number the repository produces. If a result and this
file disagree, the file is wrong and must be fixed in the same branch (see `CONTRIBUTING.md`).

---

## 1. What is being measured

For each dataset, method and backend, the benchmark reports four families of numbers, always on
the held-out fold and always over multiple seeds:

| Family | Metric | Why it is here |
| --- | --- | --- |
| Ranking | PR-AUC (step-wise AP), ROC-AUC | a method can improve ranking while harming decisions, and vice versa |
| Operating point | F1, recall at FPR = 1 % and 5 %, precision at recall 80 % | what a deployed screen actually costs |
| Probability | Brier score, ECE (15 equal-width bins, plus an equal-mass variant) | reweighting and resampling distort calibration even when they help recall |
| Robustness | the change (Δ and relative) of the above versus the clean condition | the transfer question |

AP is the **step-wise** average precision (the value `sklearn.metrics.average_precision_score`
returns), not the trapezoidal area under the PR curve: trapezoidal PR-AUC is optimistic under
imbalance because it interpolates through operating points no threshold can reach.

Undefined metrics stay `NaN` and are excluded from the mean rather than being replaced by zero;
each summary cell carries `*_n` so a reader can see how many runs contributed.

## 2. Splitting

| Dataset | Scheme | Unit of independence |
| --- | --- | --- |
| Diabetes-130 | `stratified_group` on `patient_nbr` | patient (102 k encounters, 71 k patients) |
| ULB | `stratified` (default) or `time` on `Time` | transaction / chronological block |
| Thyroid | `stratified` | record |
| Sepsis-2019 | `stratified` (one row per patient) | patient |

`stratified_group` orders groups by positive count, then size, and greedily assigns each to the
fold with the fewest positives (ties: fewest rows, then lowest fold id). All rows of a group land
in the same fold. `assert_no_group_leakage` re-checks this and raises rather than warning — a
leaky split is not something to log and continue past.

`time` folds are expanding-window: the series is cut into `n_splits + 1` contiguous blocks; fold
*k* trains on blocks `0..k` and tests on block `k + 1`, so the model never sees the future.

Every splitter is deterministic for a given `(seed, scheme, n_splits)`, and each
`(seed, condition, fold, stage)` draws from its own derived random stream, so adding a condition
does not shift the random numbers another condition sees.

## 3. Preprocessing inside the fold

Fitted on the training rows of the fold **only**:

- median imputation per column (`NaN` → training median; an all-missing column → 0);
- one missing-indicator column for every column that is incomplete in the training rows;
- optional standardisation (used by SMOTE's internal scaler; trees do not need it).

`transform` never updates a statistic — the unit tests check exactly this, because a
`transform` that quietly refits is the most common way a "leakage-free" pipeline leaks.

Consequence worth stating: if a column is complete in training but missing in test, the value is
imputed but **not** flagged (no indicator column exists for it). That is deliberate — creating
the indicator at transform time would mean the feature set depends on the test data.

## 4. Threshold selection

The model's operating point is chosen on an **inner validation split** carved out of the
training fold (stratified, group-aware when groups exist, default 20 %). Rules:

- `best_f1` (default): maximises validation F1, ties broken toward the highest threshold;
- `precision_at_recall`: highest precision at a target recall (triage requirement);
- `fixed`: a constant, for reproducing a published cut-off.

The test fold never informs the threshold. Thresholds are reported next to the metrics, so a
reader can see how far a method had to move the cut-off to reach its numbers.

## 5. Degradation grid

Applied to **raw feature matrices before preprocessing**, so the imputer is fitted on corrupted
training data exactly as it would be in deployment.

### 5.1 Missingness

- **MCAR**: each cell in the eligible columns is dropped independently with probability `rate`.
- **MAR**: the per-row drop probability is `sigmoid(logit(rate) + slope · z_driver)` and is then
  rescaled so the realised mean equals `rate`; `z_driver` is the standardised driver column
  (age by default). This mimics "a routine panel is less likely to be ordered for this patient".
- Columns that are already entirely missing are excluded from the eligible set, so the realised
  rate is not inflated by them.
- `min_observed = 1` keeps at least one observed value per row, so an all-empty row cannot turn
  the test into a test of the imputer's fallback.

### 5.2 Label noise — and why the mode matters for cross-domain claims

| Mode | Definition | Comparable across prevalences? |
| --- | --- | --- |
| `symmetric` | flip `rate × n` rows at random | **no** — at 0.17 % positives a 5 % rate injects ~11,000 false positives against 492 real ones |
| `class_conditional` | flip `rate` of the positives and `rate` of the negatives | yes (same relative damage per class) |
| `false_negative` | turn `rate` of the positives into negatives (missed diagnosis) | yes (defined on the minority class) |
| `false_positive` | turn `rate` of the negatives into positives | no (scales with the majority count) |

The finance config therefore uses `false_negative` for its noise conditions; the clinical
configs use `symmetric` (where the prevalence makes it a mild perturbation) *and*
`false_negative` (the realistic coding failure). **Cross-domain noise comparisons must use
`class_conditional` or `false_negative`** — a `symmetric` comparison across 0.17 % and 11 %
prevalence measures prevalence, not label quality. This is the kind of detail that decides
whether a transfer claim is real.

### 5.3 Which side a condition touches

| `apply_to` | train | val (threshold) | test |
| --- | --- | --- | --- |
| `test` (default) | clean | degraded | degraded |
| `train` | degraded | clean | clean |
| `both` | degraded | degraded | degraded |

A test-side condition degrades validation too, because the threshold must be chosen under the
conditions the model will be deployed in. A train-side condition leaves validation and test
clean, so the measured loss is attributable to what the model learned from.

Models are trained once per `(seed, fold, training-side corruption)` and evaluated on every
test-side condition sharing that training set — the corruption grid does not multiply training
cost by the number of deployment-side conditions.

## 6. Aggregation and uncertainty

- Replication unit: `(seed, fold)`. Reported values are mean ± sample standard deviation
  (`ddof = 1`) with the number of contributing runs.
- `delta_<metric>_vs_<clean>` and `relative_<metric>_vs_<clean>` are computed from the means of
  the same method × backend cell, so a delta never compares different models.
- `src/evaluation/stats.py` provides percentile bootstrap CIs (stratified by class), a paired
  bootstrap difference for two methods on the same rows, and Holm–Bonferroni adjustment for a
  family of comparisons. Row-level bootstraps are *not* used for headline uncertainty: the
  question is how much a number moves when the study is re-run, not how much it moves when the
  cohort is resampled.

## 7. Known limitations (stated, not hidden)

1. **SMOTE on clinical codes.** Interpolating ordinal codes (drug dose 0..3, ICD chapter) yields
   values no patient can have. This is left in place because it is one of the mechanisms the
   benchmark is meant to expose; it is not a bug to be smoothed over by a resampling library.
2. **Focal loss is not convex in the margin.** Confidently misclassified rows have negative
   curvature, so training uses the Gauss-Newton curvature `α_t (1-p_t)^γ p(1-p)`; the exact
   Hessian is available for diagnostics and can be negative. Reported focal-loss differences
   therefore include this approximation.
3. **Missing indicators at test time.** See §3: a column complete in training but incomplete in
   test is imputed without a flag.
4. **Sepsis aggregation discards time structure.** Hourly records become 174 summary statistics
   over the first 24 h; a sequence model would do better and is out of scope. The label looks at
   the whole stay by default, so onset after hour 24 is the prediction target.
5. **Group structure is only as good as the identifier.** Diabetes-130 `patient_nbr` is a
   within-hospital identifier; transfers between hospitals are invisible.
6. **No hyper-parameter search per method.** One shared configuration per backend keeps the
   comparison about the imbalance treatment. A method that would win with tuning may not win here
   — that is a deliberate choice, documented so it cannot be mistaken for a tuning claim.
7. **Single-machine, CPU.** No GPU, no distributed training; runtime notes in the README.

## 8. Reporting rules

- Every number comes with the dataset in its filename (`results/<dataset>_*.csv`).
- The resolved config, git SHA and library versions are written into the run manifest; a result
  without a manifest is not reportable.
- Realised corruption rates and confusion counts are stored per run, so a condition that silently
  failed to apply is visible without re-running.
- Figures are generated from the summary table, never from ad-hoc numbers typed into a notebook.
