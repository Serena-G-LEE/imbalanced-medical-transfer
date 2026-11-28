"""Cross-domain benchmark for class-imbalance methods: finance -> clinical tabular data.

The package is deliberately import-light. Modules that need an optional
dependency (``pandas``, ``scikit-learn``, ``xgboost``, ``lightgbm``,
``matplotlib``) import it inside the function that uses it, so that the
evaluation logic and the test suite run on NumPy alone.
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
