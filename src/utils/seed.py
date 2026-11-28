"""Small shared helpers: deterministic seeding and parsed CLI lists."""

from __future__ import annotations

import os
import random
from typing import Iterable, Sequence

import numpy as np


def set_seed(seed: int) -> np.random.Generator:
    """Seed the global RNGs for libraries that still use them, and return a generator.

    The generator is what this repository's own sampling code consumes; seeding
    the globals keeps XGBoost / LightGBM / scikit-learn reproducible for the
    code paths that read them.
    """
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    return np.random.default_rng(seed)


def normalize_seeds(seeds: int | str | Iterable[int] | None, default: Sequence[int] = (42, 1337, 2024)) -> list[int]:
    """Accept ``42``, ``"42,1337"``, ``[42, 1337]`` and return a list of ints."""
    if seeds is None:
        return [int(s) for s in default]
    if isinstance(seeds, int):
        return [seeds]
    if isinstance(seeds, str):
        parts = [p.strip() for p in seeds.split(",") if p.strip()]
        if not parts:
            raise ValueError("no seeds given")
        return [int(p) for p in parts]
    values = [int(s) for s in seeds]
    if not values:
        raise ValueError("no seeds given")
    return values


def rng_for(base_seed: int, *tags: str | int) -> np.random.Generator:
    """Derive an independent, reproducible generator from a base seed and tags.

    Using a derived stream per (seed, condition, fold, stage) means a change in
    one condition does not shift the random numbers seen by another.
    """
    key = "|".join(str(t) for t in tags)
    digest = 0
    for idx, char in enumerate(key.encode("utf-8")):
        digest = (digest * 131 + char + idx) % (2**63 - 1)
    return np.random.default_rng((int(base_seed) * 1_000_003 + digest) % (2**63 - 1))
