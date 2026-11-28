"""Test entry point: ``python -m tests.run_tests`` (or ``make test``).

Set ``IMT_BLOCK_OPTIONAL=1`` to run the same suite with pandas, scikit-learn,
XGBoost, LightGBM, matplotlib and scipy unavailable (``make test-numpy-only``).
"""

from __future__ import annotations

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def main() -> int:
    sys.path.insert(0, ROOT)
    from tests import _bootstrap

    blocked = _bootstrap.install()
    print(f"optional dependencies blocked: {blocked}")
    suite = unittest.defaultTestLoader.discover(start_dir=HERE, pattern="test_*.py", top_level_dir=ROOT)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    print(
        f"\nran {result.testsRun} tests, failures={len(result.failures)}, errors={len(result.errors)}, "
        f"skipped={len(result.skipped)}"
    )
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
