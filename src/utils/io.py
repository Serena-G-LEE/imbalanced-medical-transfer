"""Result I/O with the repository's dataset-prefix rule.

Every artefact written by an experiment carries the dataset name at the start
of its filename (``results/<dataset>_summary_metrics.csv``), so a CSV copied
out of context still says which cohort it belongs to. :func:`results_filename`
is the only supported way to build those names.
"""

from __future__ import annotations

import csv
import json
import os
import re
import tempfile
from typing import Any, Iterable, Mapping, Sequence

_SAFE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def ensure_dir(path: str) -> str:
    """Create ``path`` (and parents) if needed and return it."""
    if path:
        os.makedirs(path, exist_ok=True)
    return path


def _safe_token(value: str, what: str) -> str:
    value = str(value)
    if not _SAFE.match(value):
        raise ValueError(f"{what} must match {_SAFE.pattern} (got {value!r})")
    return value


def results_filename(dataset: str, kind: str, extension: str = ".csv") -> str:
    """Build ``<dataset>_<kind><extension>``, refusing names without the prefix."""
    dataset = _safe_token(dataset, "dataset name")
    kind = _safe_token(kind, "result kind")
    if extension and not extension.startswith("."):
        extension = "." + extension
    return f"{dataset}_{kind}{extension}"


def results_path(results_dir: str, dataset: str, kind: str, extension: str = ".csv") -> str:
    """Full path for a result artefact, creating ``results_dir``."""
    ensure_dir(results_dir)
    return os.path.join(results_dir, results_filename(dataset, kind, extension))


def _format_cell(value: Any) -> Any:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if value != value:  # NaN
            return "nan"
        return format(value, ".10g")
    return value


def write_csv(path: str, rows: Iterable[Mapping[str, Any]], fieldnames: Sequence[str] | None = None) -> str:
    """Write rows as CSV atomically (temp file + rename).

    Column order follows ``fieldnames`` when given, otherwise the order in which
    keys first appear across the rows. Nested values are JSON-encoded.
    """
    rows = [dict(r) for r in rows]
    if fieldnames is None:
        fieldnames = []
        seen = set()
        for row in rows:
            for key in row:
                if key not in seen:
                    seen.add(key)
                    fieldnames.append(key)
    ensure_dir(os.path.dirname(path) or ".")
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", suffix=".csv", dir=os.path.dirname(path) or ".")
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow({k: _format_cell(_flatten(row.get(k))) for k in fieldnames})
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return path


def _flatten(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return json.dumps(list(value), ensure_ascii=False)
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return value


def read_csv(path: str) -> list[dict[str, str]]:
    """Read a CSV written by :func:`write_csv` (all values as strings)."""
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_json(path: str, payload: Any) -> str:
    """Write JSON atomically, with NumPy scalars lowered to Python types."""
    ensure_dir(os.path.dirname(path) or ".")
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=os.path.dirname(path) or ".")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, default=_json_default)
            handle.write("\n")
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return path


def _json_default(value: Any) -> Any:
    try:
        import numpy as np

        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
    except Exception:
        pass
    if isinstance(value, (set, tuple)):
        return list(value)
    return str(value)


def load_json(path: str) -> Any:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)
