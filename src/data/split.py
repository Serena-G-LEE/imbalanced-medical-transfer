"""Cross-validation splitters that respect groups and time.

Why not scikit-learn's helpers: the benchmark must run (and be tested) without
scikit-learn, and the split has to be *auditable* — this module therefore
implements stratified, stratified-group and expanding-window time folds in a few
dozen lines of NumPy, and exposes :func:`assert_no_group_leakage` so a mistake
becomes a failing test rather than an optimistic result.

Every splitter returns a list of ``(train_index, test_index)`` pairs of global
row indices. Folds are deterministic for a given ``(seed, scheme, n_splits)``.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np


def _check_inputs(y: np.ndarray, n_splits: int, groups: np.ndarray | None) -> tuple[np.ndarray, np.ndarray | None]:
    y = np.asarray(y).reshape(-1)
    if y.size == 0:
        raise ValueError("empty label vector")
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2")
    if groups is not None:
        groups = np.asarray(groups).reshape(-1)
        if groups.size != y.size:
            raise ValueError("groups and labels have different lengths")
    positives = int(np.sum(y == 1))
    if positives < n_splits:
        raise ValueError(
            f"{positives} positives cannot populate {n_splits} stratified folds; "
            "reduce cv.n_splits or pool data first"
        )
    return y, groups


def _round_robin_by_class(y: np.ndarray, n_splits: int, rng: np.random.Generator) -> np.ndarray:
    """Assign fold ids so every fold gets a proportional share of each class."""
    fold_of = np.empty(y.size, dtype=np.int64)
    for label in (0, 1):
        idx = np.flatnonzero(y == label)
        rng.shuffle(idx)
        fold_of[idx] = np.arange(idx.size) % n_splits
    return fold_of


def make_folds(
    y: Iterable[float],
    n_splits: int = 5,
    seed: int = 0,
    groups: Sequence[int] | np.ndarray | None = None,
    scheme: str = "stratified",
    time_index: Sequence[float] | np.ndarray | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return ``n_splits`` (train, test) index pairs.

    Schemes
    -------
    ``stratified``
        Per-class round robin. For i.i.d. rows (thyroid, ULB at random).
    ``stratified_group``
        Groups (patients) are ordered by their positive count and size, then
        greedily assigned to the fold that currently has the fewest positives
        (ties: fewest rows, then lowest fold id). All rows of a group land in the
        same fold, and class balance is preserved as far as the group structure
        allows.
    ``time``
        Expanding window over ``time_index``: with ``n_splits`` folds the series
        is cut into ``n_splits + 1`` contiguous blocks and fold *k* trains on
        blocks ``0..k`` and tests on block ``k + 1``. Never trains on the future.
    """
    y_arr, groups_arr = _check_inputs(np.asarray(y).reshape(-1), n_splits, None if groups is None else np.asarray(groups))
    y_arr = y_arr.astype(np.int64)
    n = y_arr.size
    rng = np.random.default_rng(seed)

    if scheme == "stratified":
        fold_of = _round_robin_by_class(y_arr, n_splits, rng)
        return [
            (np.flatnonzero(fold_of != k), np.flatnonzero(fold_of == k))
            for k in range(n_splits)
        ]

    if scheme == "stratified_group":
        if groups_arr is None:
            raise ValueError("scheme='stratified_group' needs groups")
        return _stratified_group_folds(y_arr, groups_arr, n_splits, rng)

    if scheme == "time":
        if time_index is None:
            raise ValueError("scheme='time' needs time_index")
        return _time_folds(y_arr, np.asarray(time_index, dtype=np.float64), n_splits)

    raise ValueError(f"unknown cv scheme: {scheme}")


def _stratified_group_folds(
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int,
    rng: np.random.Generator,
) -> list[tuple[np.ndarray, np.ndarray]]:
    unique_groups, inverse = np.unique(groups, return_inverse=True)
    n_groups = unique_groups.size
    if n_groups < n_splits:
        raise ValueError(f"{n_groups} groups cannot fill {n_splits} folds")
    group_size = np.bincount(inverse, minlength=n_groups).astype(np.int64)
    group_pos = np.bincount(inverse, weights=y.astype(np.float64), minlength=n_groups).astype(np.float64)

    tiebreak = rng.random(n_groups)
    order = np.lexsort((tiebreak, -group_size, -group_pos))
    fold_of_group = np.empty(n_groups, dtype=np.int64)
    fold_pos = np.zeros(n_splits, dtype=np.float64)
    fold_size = np.zeros(n_splits, dtype=np.int64)
    for g in order:
        if group_pos[g] > 0:
            choice = min(range(n_splits), key=lambda f: (fold_pos[f], fold_size[f], f))
        else:
            choice = min(range(n_splits), key=lambda f: (fold_size[f], fold_pos[f], f))
        fold_of_group[g] = choice
        fold_pos[choice] += group_pos[g]
        fold_size[choice] += group_size[g]

    row_fold = fold_of_group[inverse]
    folds = [(np.flatnonzero(row_fold != k), np.flatnonzero(row_fold == k)) for k in range(n_splits)]
    assert_no_group_leakage(folds, groups)
    for k, (_train, test) in enumerate(folds):
        if np.unique(y[test]).size < 2:
            raise ValueError(
                f"fold {k} has a single class after grouping ({int(y[test].sum())} positives in {test.size} rows); "
                "use fewer folds or a lower cv.n_splits"
            )
    return folds


def _time_folds(y: np.ndarray, time_index: np.ndarray, n_splits: int) -> list[tuple[np.ndarray, np.ndarray]]:
    order = np.argsort(time_index, kind="mergesort")
    blocks = np.array_split(order, n_splits + 1)
    folds = []
    for k in range(n_splits):
        train = np.concatenate(blocks[: k + 1])
        test = blocks[k + 1]
        if np.unique(y[test]).size < 2 or np.unique(y[train]).size < 2:
            raise ValueError(
                f"time fold {k} has a single class in train or test; "
                "reduce cv.n_splits or use cv.scheme=stratified"
            )
        folds.append((np.sort(train), np.sort(test)))
    return folds


def inner_split(
    y: Iterable[float],
    train_index: Sequence[int] | np.ndarray,
    val_fraction: float = 0.2,
    seed: int = 0,
    groups: Sequence[int] | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Split a training fold into (fit, validation) for threshold selection.

    The validation rows are used only to choose an operating threshold; the
    test fold never informs it.
    """
    train_index = np.asarray(train_index, dtype=np.int64)
    y_train = np.asarray(y).reshape(-1)[train_index]
    if not 0.0 < val_fraction < 0.5:
        raise ValueError("val_fraction must be in (0, 0.5)")
    n_val_folds = max(2, int(round(1.0 / val_fraction)))
    scheme = "stratified_group" if groups is not None else "stratified"
    group_subset = None if groups is None else np.asarray(groups).reshape(-1)[train_index]
    folds = make_folds(y_train, n_splits=n_val_folds, seed=seed + 17, groups=group_subset, scheme=scheme)
    _train_local, val_local = folds[0]
    val_global = train_index[val_local]
    fit_global = train_index[_train_local]
    return fit_global, val_global


def assert_no_group_leakage(folds: Iterable[tuple[Iterable[int], Iterable[int]]], groups: Sequence[int] | np.ndarray) -> None:
    """Raise if any group appears in both sides of a fold."""
    groups = np.asarray(groups).reshape(-1)
    for k, (train_idx, test_idx) in enumerate(folds):
        train_groups = set(np.asarray(groups)[np.asarray(train_idx, dtype=np.int64)].tolist())
        test_groups = set(np.asarray(groups)[np.asarray(test_idx, dtype=np.int64)].tolist())
        overlap = train_groups & test_groups
        if overlap:
            raise AssertionError(f"fold {k}: {len(overlap)} group(s) appear in both train and test")


def describe_folds(folds: Sequence[tuple[np.ndarray, np.ndarray]], y: Sequence[float]) -> list[dict[str, float]]:
    """Per-fold audit rows written next to the metrics."""
    y = np.asarray(y).reshape(-1)
    rows = []
    for k, (train, test) in enumerate(folds):
        rows.append(
            {
                "fold": k,
                "n_train": int(len(train)),
                "n_test": int(len(test)),
                "n_pos_train": int(y[train].sum()),
                "n_pos_test": int(y[test].sum()),
                "prevalence_test": float(y[test].mean()) if len(test) else float("nan"),
            }
        )
    return rows
