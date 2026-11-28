#!/usr/bin/env python3
"""Run one benchmark experiment.

Examples
--------
    # after cloning and installing requirements
    python -m src.data.download --dataset diabetes130
    python run_experiment.py --dataset diabetes130 --config configs/diabetes130_baseline.yaml

    # quick pilot: two folds, one seed, prints a table
    python run_experiment.py --dataset diabetes130 --seeds 42 --max-folds 2

    # no data needed: end-to-end smoke test on the synthetic generator
    python run_experiment.py --dataset synthetic --config configs/synthetic_smoke.yaml

    # what is available?
    python run_experiment.py --list-datasets
    python run_experiment.py --list-methods

Outputs go to ``results/<dataset>_*.csv`` (dataset-prefixed by rule) plus
``results/<dataset>_run_manifest.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Iterable

from src.config import ConfigError, default_config_path, describe_config, load_config, validate_config
from src.data.schema import DATASETS, facts_table
from src.experiments.runner import run_experiment
from src.methods.base import available_methods, load_builtin_methods
from src.utils.imports import OptionalDependencyError
from src.utils.logging_utils import get_logger


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Cross-domain benchmark of class-imbalance methods (finance -> clinical tabular data).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--dataset", choices=sorted(DATASETS), help="dataset to run (overrides the config)")
    parser.add_argument("--config", help="YAML config path; defaults to configs/<dataset>_baseline.yaml")
    parser.add_argument("--seeds", help="comma-separated seeds, e.g. 42,1337 (overrides the config)")
    parser.add_argument("--methods", help="comma-separated method names to run (overrides the config)")
    parser.add_argument("--backends", help="comma-separated backends to run, e.g. xgboost (skips lightgbm cells)")
    parser.add_argument("--data-dir", help="where raw data lives (default data/raw)")
    parser.add_argument("--results-dir", help="where results are written (default results)")
    parser.add_argument("--max-folds", type=int, help="run only the first N folds per seed (pilot runs)")
    parser.add_argument("--no-figures", action="store_true", help="skip figure generation")
    parser.add_argument("--dry-run", action="store_true", help="validate the config and print the plan without loading data")
    parser.add_argument("--log-level", default="INFO", help="DEBUG / INFO / WARNING")
    parser.add_argument("--quiet", action="store_true", help="suppress per-run log lines")
    parser.add_argument("--list-datasets", action="store_true", help="show the verified dataset registry and exit")
    parser.add_argument("--list-methods", action="store_true", help="show the registered methods and exit")
    return parser


def _print_datasets() -> None:
    rows = facts_table()
    print(f"{'dataset':<12}{'domain':<10}{'rows':>9}{'features':>10}{'minority':>10}  license")
    for row in rows:
        minority = row["minority_rate"]
        print(
            f"{row['dataset']:<12}{row['domain']:<10}"
            f"{(row['instances'] if row['instances'] is not None else '-'):>9}"
            f"{(row['features'] if row['features'] is not None else '-'):>10}"
            f"{(f'{minority:.3%}' if isinstance(minority, float) else '-'):>10}  {row['license']}"
        )


def _print_methods() -> None:
    load_builtin_methods()
    for name, description in available_methods().items():
        print(f"{name:<22}{description}")


def _print_summary(result: dict) -> None:
    rows = result.get("summary") or []
    if not rows:
        return
    condition_width = max(18, max(len(str(row["condition"])) for row in rows) + 2)
    method_width = max(20, max(len(str(row["method"])) for row in rows) + 2)
    header = (
        f"{'condition':<{condition_width}}{'method':<{method_width}}{'backend':<10}"
        f"{'PR-AUC':>20}{'Rec@FPR1%':>20}{'ECE':>20}"
    )
    print("\n" + header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{str(row['condition']):<{condition_width}}{str(row['method']):<{method_width}}"
            f"{str(row['backend']):<10}"
            f"{_fmt(row.get('pr_auc_mean'), row.get('pr_auc_std')):>20}"
            f"{_fmt(row.get('recall_at_fpr_01_mean'), row.get('recall_at_fpr_01_std')):>20}"
            f"{_fmt(row.get('ece_mean'), row.get('ece_std'), 4):>20}"
        )
    paths = result.get("paths") or {}
    print("\nfiles:")
    for key, value in paths.items():
        if isinstance(value, list):
            for item in value:
                print(f"  {key}: {item}")
        elif value:
            print(f"  {key}: {value}")


def _fmt(mean, std, digits: int = 4) -> str:
    try:
        mean = float(mean)
    except (TypeError, ValueError):
        return "-"
    if mean != mean:  # NaN
        return "-"
    try:
        std = float(std)
    except (TypeError, ValueError):
        return f"{mean:.{digits}f}"
    if std != std:
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f}±{std:.{digits}f}"


def main(argv: Iterable[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.list_datasets:
        _print_datasets()
        return 0
    if args.list_methods:
        _print_methods()
        return 0

    config_path = args.config
    if config_path is None:
        if not args.dataset:
            parser.error("give --dataset (and optionally --config), or --list-datasets / --list-methods")
        config_path = default_config_path(args.dataset)

    if not os.path.exists(config_path):
        print(
            f"config not found: {config_path}\n"
            f"available configs: {', '.join(sorted(os.listdir('configs'))) if os.path.isdir('configs') else 'none'}",
            file=sys.stderr,
        )
        return 2

    try:
        config = load_config(config_path)
        if args.dataset:
            config["dataset"] = args.dataset
        if args.no_figures:
            config.setdefault("output", {})["figures"] = False
        if args.log_level:
            config.setdefault("runtime", {})["log_level"] = "WARNING" if args.quiet else args.log_level
        validate_config(config)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2

    logger = get_logger("imt", "WARNING" if args.quiet else args.log_level)
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else None
    methods = [m.strip() for m in args.methods.split(",")] if args.methods else None
    backends = [b.strip() for b in args.backends.split(",")] if args.backends else None

    try:
        result = run_experiment(
            config,
            dataset=args.dataset,
            seeds=seeds,
            methods=methods,
            data_dir=args.data_dir,
            results_dir=args.results_dir,
            max_folds=args.max_folds,
            backends=backends,
            dry_run=args.dry_run,
            logger=logger,
        )
    except FileNotFoundError as exc:
        print(f"data missing: {exc}", file=sys.stderr)
        return 3
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    except OptionalDependencyError as exc:
        print(f"missing dependency: {exc}", file=sys.stderr)
        return 4

    if args.dry_run:
        print(json.dumps(result.get("plan", describe_config(result["config"])), indent=2, ensure_ascii=False))
        return 0

    _print_summary(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
