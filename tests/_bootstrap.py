"""Optional-dependency blocker used by ``make test-numpy-only``.

When ``IMT_BLOCK_OPTIONAL`` is set, any attempt to import pandas, scikit-learn,
XGBoost, LightGBM, matplotlib or scipy raises. Running the suite in that mode is
the check that the evaluation logic, the data contract and the runner are truly
independent of the heavy stack — the same guarantee the README makes.
"""

from __future__ import annotations

import importlib.abc
import os
import sys

BLOCKED_ROOTS = {"pandas", "sklearn", "xgboost", "lightgbm", "matplotlib", "imblearn", "scipy"}


class _Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):  # noqa: D401 - import hook
        root = fullname.split(".")[0]
        if root in BLOCKED_ROOTS:
            raise ImportError(f"blocked by IMT_BLOCK_OPTIONAL: {fullname}")
        return None


def active() -> bool:
    return os.environ.get("IMT_BLOCK_OPTIONAL", "").strip().lower() in {"1", "true", "yes"}


def install() -> bool:
    """Install the blocker; returns whether it was activated."""
    if not active():
        return False
    if not any(isinstance(finder, _Blocker) for finder in sys.meta_path):
        sys.meta_path.insert(0, _Blocker())
    return True
