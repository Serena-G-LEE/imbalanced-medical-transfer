"""Imbalance methods under comparison.

Importing this package registers every built-in method with
:data:`src.methods.base._BUILDERS`, which is what ``run_experiment.py
--list-methods`` and the YAML configs resolve against.
"""

from src.methods import balanced_bagging, baseline, class_weight, focal_loss, smote  # noqa: F401
from src.methods.base import (  # noqa: F401
    BaseMethod,
    available_methods,
    build_method,
    register_method,
)

__all__ = [
    "BaseMethod",
    "available_methods",
    "build_method",
    "register_method",
]
