"""Optional-dependency helpers.

Every heavy import in this repository goes through :func:`optional_import` so
that the evaluation layer and the unit tests can run on NumPy alone. The error
raised names the extra to install instead of surfacing a bare ``ImportError``.
"""

from __future__ import annotations

import importlib
from typing import Any


class OptionalDependencyError(ImportError):
    """Raised when a code path needs a package that is not installed."""


_PACKAGE_HINTS = {
    "pandas": "pandas>=2.0",
    "sklearn": "scikit-learn>=1.3",
    "xgboost": "xgboost>=2.0",
    "lightgbm": "lightgbm>=4.0",
    "matplotlib": "matplotlib>=3.7",
    "yaml": "PyYAML>=6.0",
    "scipy": "scipy>=1.10",
}


def optional_import(name: str, purpose: str = "") -> Any:
    """Import ``name`` or raise an error that says which extra is missing."""
    try:
        return importlib.import_module(name)
    except Exception as exc:  # ImportError, or OSError for a broken binary wheel
        hint = _PACKAGE_HINTS.get(name.split(".")[0], name)
        where = f" ({purpose})" if purpose else ""
        raise OptionalDependencyError(
            f"'{name}' is required{where} but could not be imported ({exc.__class__.__name__}: {exc}). "
            f"Install it with: pip install '{hint}'"
        ) from exc


def have(name: str) -> bool:
    """True when ``name`` can be imported in this environment."""
    try:
        importlib.import_module(name)
        return True
    except Exception:
        return False
