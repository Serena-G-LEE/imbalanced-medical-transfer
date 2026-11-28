"""Experiment configuration: defaults, YAML loading and validation.

A config is plain data so that an experiment can be reproduced from the file that
produced it (the resolved config is copied into every run manifest). Validation
happens before any data is loaded, and messages name the offending key instead of
failing deep inside a loop.
"""

from __future__ import annotations

import copy
import os
from typing import Any, Mapping

from src.data.corruption import MECHANISMS, NOISE_MODES
from src.data.schema import DATASETS
from src.evaluation.metrics import METRIC_NAMES
from src.methods.backends import BACKENDS
from src.methods.base import available_methods, load_builtin_methods
from src.utils.imports import optional_import

DEFAULT_CONFIG: dict[str, Any] = {
    "dataset": None,
    "dataset_params": {},
    "data_dir": "data/raw",
    "results_dir": "results",
    "cv": {
        "n_splits": 5,
        "scheme": "stratified",
        "inner_val_fraction": 0.2,
    },
    "seeds": [42, 1337, 2024],
    "preprocess": {
        "add_missing_indicators": True,
        "scale": False,
        "min_indicator_rate": 0.0,
    },
    "threshold": {
        "rule": "best_f1",
        "recall_target": 0.8,
        "value": None,
    },
    "metrics": {
        "fpr_targets": [0.01, 0.05],
        "recall_target": 0.8,
        "ece_bins": 15,
    },
    "models": {
        "xgboost": {"n_estimators": 300, "params": {}},
        "lightgbm": {"n_estimators": 300, "params": {}},
    },
    "methods": [{"name": "unweighted", "backend": "xgboost"}],
    "corruptions": [{"name": "clean"}],
    "output": {
        "figures": True,
        "save_fold_metrics": True,
    },
    "runtime": {
        "n_jobs": 4,
        "log_level": "INFO",
    },
}

ALLOWED_CV_SCHEMES = ("stratified", "stratified_group", "time")
ALLOWED_THRESHOLD_RULES = ("best_f1", "precision_at_recall", "fixed")
ALLOWED_APPLY_TO = ("test", "train", "both")


class ConfigError(ValueError):
    """Raised when a configuration cannot be run as written."""


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base`` (lists replace)."""
    result = copy.deepcopy(dict(base))
    for key, value in (override or {}).items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_config(path: str) -> dict[str, Any]:
    """Read a YAML config file (JSON is accepted by the same parser)."""
    if not os.path.exists(path):
        raise ConfigError(f"config file not found: {path}")
    yaml = optional_import("yaml", purpose="reading config files")
    with open(path, encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    if not isinstance(payload, Mapping):
        raise ConfigError(f"{path} must contain a mapping at the top level")
    return dict(payload)


def default_config_path(dataset: str) -> str:
    return os.path.join("configs", f"{dataset}_baseline.yaml")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


def _check_dataset_contract(cfg: dict[str, Any]) -> None:
    dataset = cfg["dataset"]
    _require(dataset in DATASETS, f"dataset must be one of {', '.join(DATASETS)} (got {dataset!r})")
    spec = DATASETS[dataset]
    scheme = cfg["cv"]["scheme"]
    _require(scheme in ALLOWED_CV_SCHEMES, f"cv.scheme must be one of {ALLOWED_CV_SCHEMES} (got {scheme!r})")
    if scheme == "stratified_group" and spec.group_key is None:
        raise ConfigError(
            f"cv.scheme='stratified_group' needs a grouping column, and {dataset} has none; "
            "use cv.scheme='stratified'"
        )
    if scheme == "time" and spec.time_key is None:
        raise ConfigError(
            f"cv.scheme='time' needs a time index, and {dataset} has none; use cv.scheme='stratified'"
        )


def _check_methods(cfg: dict[str, Any]) -> None:
    load_builtin_methods()
    known = available_methods()
    methods = cfg.get("methods") or []
    _require(bool(methods), "methods must list at least one method")
    seen = set()
    for index, spec in enumerate(methods):
        _require(isinstance(spec, Mapping), f"methods[{index}] must be a mapping")
        name = str(spec.get("name", "")).strip().lower()
        _require(name in known, f"methods[{index}].name={name!r} is unknown; available: {', '.join(sorted(known))}")
        backend = str(spec.get("backend", "xgboost")).strip().lower()
        _require(backend in BACKENDS, f"methods[{index}].backend must be one of {BACKENDS} (got {backend!r})")
        params = spec.get("params") or {}
        _require(isinstance(params, Mapping), f"methods[{index}].params must be a mapping")
        label = str(spec.get("label") or name)
        _require(label not in seen, f"methods[{index}] duplicates label {label!r}; give it a distinct 'label'")
        seen.add(label)


def _check_corruptions(cfg: dict[str, Any]) -> None:
    conditions = cfg.get("corruptions") or []
    _require(bool(conditions), "corruptions must list at least one condition (use {'name': 'clean'})")
    names = set()
    for index, cond in enumerate(conditions):
        _require(isinstance(cond, Mapping), f"corruptions[{index}] must be a mapping")
        name = str(cond.get("name", "")).strip()
        _require(bool(name), f"corruptions[{index}].name is required")
        _require(name not in names, f"duplicate corruption name {name!r}")
        names.add(name)
        rate = float(cond.get("missing_rate", 0.0) or 0.0)
        _require(0.0 <= rate < 1.0, f"corruptions[{index}].missing_rate must be in [0, 1) (got {rate})")
        noise = float(cond.get("label_noise", 0.0) or 0.0)
        _require(0.0 <= noise <= 1.0, f"corruptions[{index}].label_noise must be in [0, 1] (got {noise})")
        mechanism = str(cond.get("mechanism", "mcar"))
        _require(mechanism in MECHANISMS, f"corruptions[{index}].mechanism must be one of {MECHANISMS}")
        mode = str(cond.get("noise_mode", "symmetric"))
        _require(mode in NOISE_MODES, f"corruptions[{index}].noise_mode must be one of {NOISE_MODES}")
        apply_to = str(cond.get("apply_to", "test"))
        _require(apply_to in ALLOWED_APPLY_TO, f"corruptions[{index}].apply_to must be one of {ALLOWED_APPLY_TO}")


def validate_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Merge with defaults and validate; returns a fresh resolved config."""
    cfg = deep_merge(DEFAULT_CONFIG, config)
    _require(cfg.get("dataset"), "dataset is required")
    cfg["dataset"] = str(cfg["dataset"]).strip().lower()
    _check_dataset_contract(cfg)

    seeds = cfg.get("seeds") or []
    _require(isinstance(seeds, (list, tuple)) and len(seeds) >= 1, "seeds must be a non-empty list")
    cfg["seeds"] = [int(s) for s in seeds]

    cv = cfg["cv"]
    _require(int(cv["n_splits"]) >= 2, "cv.n_splits must be >= 2")
    _require(0.0 < float(cv["inner_val_fraction"]) < 0.5, "cv.inner_val_fraction must be in (0, 0.5)")

    rule = str(cfg["threshold"]["rule"])
    _require(rule in ALLOWED_THRESHOLD_RULES, f"threshold.rule must be one of {ALLOWED_THRESHOLD_RULES}")
    if rule == "fixed":
        _require(cfg["threshold"].get("value") is not None, "threshold.rule='fixed' requires threshold.value")

    _check_methods(cfg)
    _check_corruptions(cfg)

    for name, spec in cfg["models"].items():
        _require(name in BACKENDS, f"models.{name}: unknown backend")
        _require(isinstance(spec, Mapping), f"models.{name} must be a mapping")
        _require(int(spec.get("n_estimators", 1)) >= 1, f"models.{name}.n_estimators must be >= 1")

    _require(int(cfg["runtime"]["n_jobs"]) >= 1, "runtime.n_jobs must be >= 1")
    return cfg


def describe_config(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Compact plan used by ``--dry-run``."""
    return {
        "dataset": cfg["dataset"],
        "seeds": list(cfg["seeds"]),
        "cv": dict(cfg["cv"]),
        "methods": [f"{m.get('name')}[{m.get('backend', 'xgboost')}]" for m in cfg["methods"]],
        "corruptions": [str(c.get("name")) for c in cfg["corruptions"]],
        "metrics": list(METRIC_NAMES),
        "threshold": dict(cfg["threshold"]),
        "results_dir": cfg["results_dir"],
        "data_dir": cfg["data_dir"],
    }
