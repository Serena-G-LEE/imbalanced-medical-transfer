"""The experiment runner: one place where the protocol is actually applied.

Protocol (see docs/PROTOCOL.md for the reasoning)
-------------------------------------------------
1. Load the dataset once; features keep their ``NaN`` values.
2. For each seed, build cross-validation folds (grouped by patient where the
   dataset has repeated patients, chronological where the data has a time axis).
3. Inside each training fold, carve a stratified inner-validation split.
4. For each corruption condition: corrupt **raw** arrays first, then fit the
   preprocessor on the corrupted training rows only, then fit the method.
   Models are trained once per (seed, fold, training-side corruption) and
   evaluated on every test-side condition that shares it.
5. Choose the operating threshold on the inner validation scores; never on test.
6. Score the untouched test rows and record every metric with its fold, seed,
   corruption audit and timings.
7. Aggregate over runs: mean, standard deviation, count, and the change from the
   clean condition.

Everything the runner decides is written to ``<dataset>_run_manifest.json``
(resolved config, dataset summary, fold composition, library versions, git SHA).
"""

from __future__ import annotations

import platform
import subprocess
import sys
import time
from collections import OrderedDict
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

import numpy as np

from src.config import describe_config, validate_config
from src.data.corruption import apply_condition, condition_applies_to
from src.data.loaders import DatasetBundle, load_dataset
from src.data.preprocess import FoldPreprocessor
from src.data.split import inner_split, make_folds
from src.evaluation.metrics import METRIC_NAMES, metric_report, select_threshold
from src.evaluation.stats import mean_std
from src.methods.base import build_method
from src.utils.io import ensure_dir, results_path, write_csv, write_json
from src.utils.logging_utils import format_duration, get_logger, timer
from src.utils.seed import rng_for, set_seed

SUMMARY_METRICS = tuple(METRIC_NAMES) + ("threshold",)
AUDIT_COLUMNS = (
    "dataset",
    "condition",
    "method",
    "backend",
    "seed",
    "fold",
    "n_train",
    "n_val",
    "n_test",
    "n_pos_train",
    "n_pos_test",
    "prevalence_test",
    "missing_rate_test",
    "fit_seconds",
)


def _train_signature(condition: Mapping[str, Any]) -> tuple:
    """Conditions with the same training-side corruption can share a fitted model."""
    if not condition_applies_to(condition, "train"):
        return ("clean",)
    return (
        str(condition.get("name")),
        float(condition.get("missing_rate", 0.0) or 0.0),
        str(condition.get("mechanism", "mcar")),
        float(condition.get("label_noise", 0.0) or 0.0),
        str(condition.get("noise_mode", "symmetric")),
    )


def _corrupt_split(
    X: np.ndarray,
    y: np.ndarray,
    condition: Mapping[str, Any],
    seed: int,
    fold: int,
    side: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    if not condition_applies_to(condition, side):
        return X, y, {"applied": False}
    rng = rng_for(seed, str(condition.get("name")), fold, side)
    return apply_condition(X, y, condition, rng)


def _library_versions() -> dict[str, Any]:
    """Installed versions *and* whether the backend can actually be imported.

    The distinction matters: a wheel can be installed and still fail to load
    (e.g. a missing libgomp), and then its cells were simply not run.
    """
    from importlib import metadata

    from src.utils.imports import have

    versions: dict[str, Any] = {"python": platform.python_version(), "numpy": np.__version__}
    for package in ("pandas", "scikit-learn", "xgboost", "lightgbm", "matplotlib", "PyYAML"):
        try:
            versions[package] = metadata.version(package)
        except Exception:
            versions[package] = "not installed"
    versions["importable"] = {name: bool(have(name)) for name in ("pandas", "sklearn", "xgboost", "lightgbm")}
    return versions


def _git_sha(repo_dir: str = ".") -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_dir,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout.strip()
    except Exception:
        return "unknown"


def run_experiment(
    config: Mapping[str, Any],
    *,
    dataset: str | None = None,
    seeds: Sequence[int] | None = None,
    methods: Sequence[str] | None = None,
    data_dir: str | None = None,
    results_dir: str | None = None,
    max_folds: int | None = None,
    backends: Sequence[str] | None = None,
    dry_run: bool = False,
    logger: Any | None = None,
) -> dict[str, Any]:
    """Run the configured benchmark and write its result files.

    Returns a dictionary with the resolved config, the output paths, the summary
    rows, and the per-run rows (also written to disk unless ``dry_run``).
    """
    overrides: dict[str, Any] = {}
    if dataset:
        overrides["dataset"] = dataset
    if seeds:
        overrides["seeds"] = [int(s) for s in seeds]
    if data_dir:
        overrides["data_dir"] = data_dir
    if results_dir:
        overrides["results_dir"] = results_dir
    cfg = validate_config(_apply_overrides(config, overrides))
    log = logger or get_logger("imt", cfg["runtime"]["log_level"])

    if methods:
        wanted = {m.strip().lower() for m in methods if m.strip()}
        selected = []
        for spec in cfg["methods"]:
            name = str(spec.get("name", "")).lower()
            label = str(spec.get("label", "")).lower()
            # an exact label wins, otherwise every cell of that method family is kept
            if label and label in wanted:
                selected.append(spec)
            elif name in wanted:
                selected.append(spec)
        cfg["methods"] = selected
        if not cfg["methods"]:
            configured = sorted({str(s.get("label") or s.get("name")) for s in config.get("methods", [])})
            raise ValueError(f"--methods selected nothing; configured cells: {configured}")

    if backends:
        wanted_backends = {b.strip().lower() for b in backends if b.strip()}
        unknown = wanted_backends.difference({"xgboost", "lightgbm"})
        if unknown:
            raise ValueError(f"unknown backend(s) {sorted(unknown)}; choose from xgboost, lightgbm")
        cfg["methods"] = [s for s in cfg["methods"] if str(s.get("backend", "xgboost")).lower() in wanted_backends]
        if not cfg["methods"]:
            raise ValueError(f"--backends selected nothing; configured backends: {sorted({str(s.get('backend')) for s in config.get('methods', [])})}")

    if dry_run:
        # a plan needs no installed booster, so backends are only checked when
        # the run is real
        plan = describe_config(cfg)
        log.info("dry run: %s", plan)
        return {"config": cfg, "plan": plan, "dry_run": True}

    _preflight_backends(cfg)

    dataset_name = cfg["dataset"]
    log.info("loading dataset %s from %s", dataset_name, cfg["data_dir"])
    with timer() as load_time:
        bundle = load_dataset(dataset_name, cfg["data_dir"], **(cfg.get("dataset_params") or {}))
    log.info(
        "%s: %d rows x %d features, prevalence %.4f, missing %.4f (%s)",
        dataset_name,
        bundle.n_samples,
        bundle.n_features,
        bundle.prevalence,
        bundle.missing_rate,
        format_duration(load_time[0]),
    )
    _check_split_compatibility(bundle, cfg)

    conditions = list(cfg["corruptions"])
    clean_names = {str(c.get("name")) for c in conditions if float(c.get("missing_rate", 0) or 0) == 0 and float(c.get("label_noise", 0) or 0) == 0}
    reference_condition = next(iter(sorted(clean_names)), str(conditions[0].get("name")))

    run_rows: list[dict[str, Any]] = []
    fold_audit: list[dict[str, Any]] = []
    started = time.perf_counter()

    for seed in cfg["seeds"]:
        set_seed(seed)
        folds = make_folds(
            bundle.y,
            n_splits=int(cfg["cv"]["n_splits"]),
            seed=seed,
            groups=bundle.groups,
            scheme=str(cfg["cv"]["scheme"]),
            time_index=bundle.time_index,
        )
        if max_folds:
            folds = folds[: int(max_folds)]
        for fold_index, (train_idx, test_idx) in enumerate(folds):
            fit_idx, val_idx = inner_split(
                bundle.y,
                train_idx,
                val_fraction=float(cfg["cv"]["inner_val_fraction"]),
                seed=seed,
                groups=bundle.groups,
            )
            fold_audit.append(
                {
                    "seed": seed,
                    "fold": f"{fold_index}:inner_val",
                    "n_train": int(len(fit_idx)),
                    "n_test": int(len(val_idx)),
                    "n_pos_train": int(bundle.y[fit_idx].sum()),
                    "n_pos_test": int(bundle.y[val_idx].sum()),
                    "prevalence_test": float(bundle.y[val_idx].mean()) if len(val_idx) else float("nan"),
                }
            )
            groups = _group_conditions(conditions)
            for signature, shared_conditions in groups.items():
                train_condition = shared_conditions[0] if condition_applies_to(shared_conditions[0], "train") else {"name": "clean"}
                X_fit_raw, y_fit_raw, train_audit = _corrupt_split(
                    bundle.X[fit_idx], bundle.y[fit_idx], train_condition, seed, fold_index, "train"
                )
                preprocessor = FoldPreprocessor(**cfg["preprocess"]).fit(X_fit_raw)
                X_fit = preprocessor.transform(X_fit_raw)

                for spec in cfg["methods"]:
                    label = str(spec.get("label") or spec.get("name"))
                    backend = str(spec.get("backend", "xgboost")).lower()
                    model_cfg = cfg["models"].get(backend, {})
                    model_params = {**dict(model_cfg.get("params") or {}), "n_estimators": int(model_cfg.get("n_estimators", 300))}
                    method = build_method(
                        {**dict(spec), "label": label},
                        model_params=model_params,
                        seed=seed,
                        n_jobs=int(cfg["runtime"]["n_jobs"]),
                    )
                    with timer() as fit_time:
                        method.fit(X_fit, y_fit_raw)
                    for condition in shared_conditions:
                        X_val_raw, y_val_raw, val_audit = _corrupt_split(
                            bundle.X[val_idx], bundle.y[val_idx], condition, seed, fold_index, "val"
                        )
                        X_test_raw, y_test_raw, test_audit = _corrupt_split(
                            bundle.X[test_idx], bundle.y[test_idx], condition, seed, fold_index, "test"
                        )
                        X_val = preprocessor.transform(X_val_raw)
                        X_test = preprocessor.transform(X_test_raw)
                        with timer() as predict_time:
                            prob_val = method.predict_proba(X_val)
                            prob_test = method.predict_proba(X_test)
                        threshold = select_threshold(
                            y_val_raw,
                            prob_val,
                            rule=str(cfg["threshold"]["rule"]),
                            recall_target=float(cfg["threshold"]["recall_target"]),
                            fixed=cfg["threshold"].get("value"),
                        )
                        report = metric_report(
                            y_test_raw,
                            prob_test,
                            threshold=threshold,
                            fpr_targets=tuple(cfg["metrics"]["fpr_targets"]),
                            recall_target=float(cfg["metrics"]["recall_target"]),
                            ece_bins=int(cfg["metrics"]["ece_bins"]),
                        )
                        row = {
                            "dataset": dataset_name,
                            "condition": str(condition.get("name")),
                            "method": label,
                            "backend": backend,
                            "seed": int(seed),
                            "fold": int(fold_index),
                            "n_train": int(len(fit_idx)),
                            "n_val": int(len(val_idx)),
                            "n_test": int(len(test_idx)),
                            "n_pos_train": int(y_fit_raw.sum()),
                            "n_pos_test": int(y_test_raw.sum()),
                            "prevalence_test": float(y_test_raw.mean()) if len(y_test_raw) else float("nan"),
                            "missing_rate_test": float(np.mean(~np.isfinite(X_test_raw))),
                            "fit_seconds": float(fit_time[0]),
                            "predict_seconds": float(predict_time[0]),
                            "train_missing_rate": float(np.mean(~np.isfinite(X_fit_raw))),
                            "train_prevalence": float(y_fit_raw.mean()) if len(y_fit_raw) else float("nan"),
                            "label_noise_train": float(train_audit.get("label_noise", {}).get("realised_rate", 0.0) or 0.0),
                            "label_noise_test": float(test_audit.get("label_noise", {}).get("realised_rate", 0.0) or 0.0),
                            "preprocessor_features": int(preprocessor.n_features_out_),
                            "tp": report.get("tp"),
                            "fp": report.get("fp"),
                            "tn": report.get("tn"),
                            "fn": report.get("fn"),
                            **{k: report.get(k) for k in SUMMARY_METRICS},
                        }
                        run_rows.append(row)
                        log.info(
                            "seed=%d fold=%d %-16s %-18s pr_auc=%.4f recall@fpr1=%.4f ece=%.4f",
                            seed,
                            fold_index,
                            label,
                            row["condition"],
                            row["pr_auc"],
                            row["recall_at_fpr_01"],
                            row["ece"],
                        )
            if fold_index == 0 and seed == cfg["seeds"][0]:
                log.info(
                    "fold 0 audit: train=%d val=%d test=%d pos(train/val/test)=%d/%d/%d",
                    len(fit_idx),
                    len(val_idx),
                    len(test_idx),
                    int(bundle.y[fit_idx].sum()),
                    int(bundle.y[val_idx].sum()),
                    int(bundle.y[test_idx].sum()),
                )

    elapsed = time.perf_counter() - started
    summary_rows, robustness_rows = aggregate_results(run_rows, reference_condition)

    out_dir = ensure_dir(cfg["results_dir"])
    paths = {
        "fold_metrics": results_path(out_dir, dataset_name, "fold_metrics"),
        "summary_metrics": results_path(out_dir, dataset_name, "summary_metrics"),
        "robustness_metrics": results_path(out_dir, dataset_name, "robustness_metrics"),
        "run_manifest": results_path(out_dir, dataset_name, "run_manifest", extension=".json"),
    }
    write_csv(
        paths["fold_metrics"],
        run_rows,
        fieldnames=list(AUDIT_COLUMNS)
        + [
            "predict_seconds",
            "train_missing_rate",
            "train_prevalence",
            "label_noise_train",
            "label_noise_test",
            "preprocessor_features",
            "tp",
            "fp",
            "tn",
            "fn",
        ]
        + list(SUMMARY_METRICS),
    )
    write_csv(paths["summary_metrics"], summary_rows)
    write_csv(paths["robustness_metrics"], robustness_rows)

    manifest = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_sha": _git_sha(),
        "dataset": bundle.summary(),
        "config": cfg,
        "n_runs": len(run_rows),
        "reference_condition": reference_condition,
        "fold_audit": fold_audit,
        "runtime_seconds": float(elapsed),
        "library_versions": _library_versions(),
        "python_executable": sys.executable,
        "output_paths": paths,
    }
    write_json(paths["run_manifest"], manifest)

    figures = _maybe_plot(cfg, summary_rows, dataset_name, out_dir, log)
    log.info("wrote %s (%d runs, %s)", paths["summary_metrics"], len(run_rows), format_duration(elapsed))
    return {
        "config": cfg,
        "dataset_summary": bundle.summary(),
        "rows": run_rows,
        "summary": summary_rows,
        "robustness": robustness_rows,
        "paths": {**paths, "figures": figures},
        "runtime_seconds": float(elapsed),
    }


def _preflight_backends(cfg: Mapping[str, Any]) -> None:
    """Fail before loading data if a requested backend cannot be imported.

    A missing LightGBM wheel on a machine would otherwise surface in the middle
    of a long run, after every XGBoost cell had already been trained.
    """
    from src.methods.base import method_requires_backend
    from src.utils.imports import OptionalDependencyError, optional_import

    needed = {
        str(spec.get("backend", "xgboost")).lower()
        for spec in cfg["methods"]
        if method_requires_backend(str(spec.get("name", "")))
    }
    for backend in sorted(needed):
        try:
            optional_import(backend, purpose=f"the {backend} backend")
        except OptionalDependencyError as exc:
            cells = [str(s.get("label") or s.get("name")) for s in cfg["methods"] if str(s.get("backend", "")).lower() == backend]
            raise OptionalDependencyError(
                f"backend {backend!r} is required by {', '.join(cells)} but is not usable: {exc}\n"
                "Install it, or run only the other cells with --methods <label> ..."
            ) from exc


def _apply_overrides(config: Mapping[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(config)
    merged.update(overrides)
    return merged


def _check_split_compatibility(bundle: DatasetBundle, cfg: Mapping[str, Any]) -> None:
    scheme = str(cfg["cv"]["scheme"])
    if scheme == "stratified_group" and bundle.groups is None:
        raise ValueError(
            f"{bundle.name} has no group column; cv.scheme must be 'stratified' (or 'time' if it has a time index)"
        )
    if scheme == "time" and bundle.time_index is None:
        raise ValueError(f"{bundle.name} has no time index; cv.scheme must be 'stratified'")


def _group_conditions(conditions: Sequence[Mapping[str, Any]]) -> "OrderedDict[tuple, list[Mapping[str, Any]]]":
    grouped: "OrderedDict[tuple, list[Mapping[str, Any]]]" = OrderedDict()
    for condition in conditions:
        grouped.setdefault(_train_signature(condition), []).append(condition)
    return grouped


def aggregate_results(
    run_rows: Sequence[Mapping[str, Any]],
    reference_condition: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Mean/std per (condition, method, backend) plus deltas against the clean run."""
    cells: "OrderedDict[tuple, list[Mapping[str, Any]]]" = OrderedDict()
    for row in run_rows:
        key = (str(row["condition"]), str(row["method"]), str(row["backend"]))
        cells.setdefault(key, []).append(row)

    summary: list[dict[str, Any]] = []
    for (condition, method, backend), rows in cells.items():
        entry: dict[str, Any] = {"condition": condition, "method": method, "backend": backend, "n_runs": len(rows)}
        for metric in SUMMARY_METRICS:
            mean, std, n = mean_std([row.get(metric, float("nan")) for row in rows])
            entry[f"{metric}_mean"] = mean
            entry[f"{metric}_std"] = std
            entry[f"{metric}_n"] = n
        entry["mean_fit_seconds"] = mean_std([row.get("fit_seconds", float("nan")) for row in rows])[0]
        summary.append(entry)

    if reference_condition is not None:
        reference = {(r["method"], r["backend"]): r for r in summary if r["condition"] == reference_condition}
        for entry in summary:
            base = reference.get((entry["method"], entry["backend"]))
            if base is None:
                continue
            for metric in SUMMARY_METRICS:
                if metric == "threshold":
                    continue
                delta = _numeric(entry.get(f"{metric}_mean")) - _numeric(base.get(f"{metric}_mean"))
                entry[f"delta_{metric}_vs_{reference_condition}"] = delta
                base_value = _numeric(base.get(f"{metric}_mean"))
                ratio = delta / base_value if (base_value != 0.0 and np.isfinite(base_value)) else float("nan")
                entry[f"relative_{metric}_vs_{reference_condition}"] = ratio
    summary.sort(key=lambda r: (r["condition"], r["method"], r["backend"]))

    robustness: list[dict[str, Any]] = []
    for entry in summary:
        row = {
            "condition": entry["condition"],
            "method": entry["method"],
            "backend": entry["backend"],
            "n_runs": entry["n_runs"],
            "pr_auc_mean": entry.get("pr_auc_mean"),
            "pr_auc_std": entry.get("pr_auc_std"),
            f"delta_pr_auc_vs_{reference_condition}": entry.get(f"delta_pr_auc_vs_{reference_condition}"),
            "recall_at_fpr_01_mean": entry.get("recall_at_fpr_01_mean"),
            f"delta_recall_at_fpr_01_vs_{reference_condition}": entry.get(f"delta_recall_at_fpr_01_vs_{reference_condition}"),
            "ece_mean": entry.get("ece_mean"),
            f"delta_ece_vs_{reference_condition}": entry.get(f"delta_ece_vs_{reference_condition}"),
            "brier_mean": entry.get("brier_mean"),
            f"delta_brier_vs_{reference_condition}": entry.get(f"delta_brier_vs_{reference_condition}"),
            "f1_mean": entry.get("f1_mean"),
        }
        robustness.append(row)
    return summary, robustness


def _numeric(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _maybe_plot(
    cfg: Mapping[str, Any],
    summary_rows: Sequence[Mapping[str, Any]],
    dataset_name: str,
    out_dir: str,
    log: Any,
) -> list[str]:
    if not cfg["output"].get("figures", True) or not summary_rows:
        return []
    try:
        from src.evaluation.visualization import plot_metric_degradation
    except Exception as exc:  # pragma: no cover - matplotlib missing
        log.warning("skipping figures (%s)", exc)
        return []
    figures_dir = ensure_dir(f"{out_dir}/figures")
    written: list[str] = []
    try:
        written.append(
            plot_metric_degradation(
                summary_rows,
                "pr_auc",
                f"{figures_dir}/{_figure_stem(dataset_name, 'pr_auc_by_condition')}.png",
            )
        )
        written.append(
            plot_metric_degradation(
                summary_rows,
                "recall_at_fpr_01",
                f"{figures_dir}/{_figure_stem(dataset_name, 'recall_at_fpr01_by_condition')}.png",
            )
        )
    except Exception as exc:  # pragma: no cover - plotting is best effort
        log.warning("figure generation failed: %s", exc)
    return written


def _figure_stem(dataset: str, kind: str) -> str:
    from src.utils.io import results_filename

    return results_filename(dataset, kind, extension="")
