"""Download the public datasets into ``data/raw`` (never committed).

    python -m src.data.download --dataset all
    python -m src.data.download --dataset sepsis2019 --max-patients 2000
    python -m src.data.download --dataset diabetes130 --data-dir data/raw --force

Only sources that were verified open on 2026-11-29 are listed: no credentialed
DUA, no login, no API key. Each archive is hashed and the size, URL and hash are
written to ``data/raw/<dataset>_download_manifest.json`` so a reader can tell
which copy a reported number came from.

ULB note: the authors distribute the credit-card file through Kaggle (account
required). The OpenML mirror (dataset 1597, licence field "Public") is fetched
via scikit-learn's ``fetch_openml``; if that is unavailable, download the file
yourself and place it at ``data/raw/creditcard.csv``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Iterable, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

DIABETES_URL = (
    "https://archive.ics.uci.edu/static/public/296/"
    "diabetes+130-us+hospitals+for+years+1999-2008.zip"
)
THYROID_URL = "https://archive.ics.uci.edu/static/public/102/thyroid+disease.zip"
SEPSIS_BASE = "https://physionet.org/files/challenge-2019/1.0.0/training/training_set{set_name}/{patient}.psv"
SEPSIS_LICENSE = "https://physionet.org/content/challenge-2019/view-license/1.0.0/"
_USER_AGENT = "imbalanced-medical-transfer/0.1 (research benchmark; contact via GitHub)"


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_of(path: str, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def download_file(url: str, dest: str, force: bool = False, timeout: int = 300, retries: int = 3) -> dict:
    """Stream ``url`` to ``dest``; skip when the file is already there."""
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    if os.path.exists(dest) and not force:
        return {"url": url, "path": dest, "bytes": os.path.getsize(dest), "sha256": sha256_of(dest), "skipped": True}
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            request = Request(url, headers={"User-Agent": _USER_AGENT})
            tmp = dest + ".part"
            with urlopen(request, timeout=timeout) as response, open(tmp, "wb") as handle:
                while True:
                    block = response.read(1 << 16)
                    if not block:
                        break
                    handle.write(block)
            os.replace(tmp, dest)
            return {
                "url": url,
                "path": dest,
                "bytes": os.path.getsize(dest),
                "sha256": sha256_of(dest),
                "skipped": False,
                "fetched_at": _now(),
            }
        except (HTTPError, URLError, TimeoutError, OSError) as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(1.5 * attempt)
    raise RuntimeError(f"failed to download {url}: {last_error}")


def extract_zip(zip_path: str, dest_dir: str, members: Sequence[str] | None = None) -> list[str]:
    os.makedirs(dest_dir, exist_ok=True)
    written = []
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.namelist():
            if member.endswith("/"):
                continue
            base = os.path.basename(member)
            if members is not None and base not in members:
                continue
            target = os.path.join(dest_dir, base)
            with archive.open(member) as src, open(target, "wb") as out:
                out.write(src.read())
            written.append(target)
    return written


def _write_manifest(data_dir: str, dataset: str, payload: dict) -> str:
    os.makedirs(data_dir, exist_ok=True)
    path = os.path.join(data_dir, f"{dataset}_download_manifest.json")
    existing = {}
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as handle:
                existing = json.load(handle)
        except json.JSONDecodeError:
            existing = {}
    existing.update(payload)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(existing, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    return path


def fetch_diabetes130(data_dir: str, force: bool = False) -> dict:
    raw = os.path.join(data_dir, "diabetes130.zip")
    info = download_file(DIABETES_URL, raw, force=force)
    if not info["skipped"] or not os.path.exists(os.path.join(data_dir, "diabetes130", "diabetic_data.csv")):
        extract_zip(raw, os.path.join(data_dir, "diabetes130"), members=["diabetic_data.csv", "IDS_mapping.csv"])
    target = os.path.join(data_dir, "diabetes130", "diabetic_data.csv")
    info.update({"dataset": "diabetes130", "rows_expected": 101_766, "extracted": target})
    _write_manifest(data_dir, "diabetes130", info)
    return info


def fetch_thyroid(data_dir: str, force: bool = False) -> dict:
    raw = os.path.join(data_dir, "thyroid.zip")
    info = download_file(THYROID_URL, raw, force=force)
    if not info["skipped"] or not os.path.isdir(os.path.join(data_dir, "thyroid")):
        extract_zip(raw, os.path.join(data_dir, "thyroid"))
    info.update({"dataset": "thyroid", "extracted": os.path.join(data_dir, "thyroid", "hypothyroid.data")})
    _write_manifest(data_dir, "thyroid", info)
    return info


def _fetch_one_psv(url: str, dest: str, force: bool, timeout: int) -> tuple[str, bool, int]:
    if os.path.exists(dest) and not force:
        return dest, True, os.path.getsize(dest)
    for attempt in range(1, 4):
        try:
            request = Request(url, headers={"User-Agent": _USER_AGENT})
            with urlopen(request, timeout=timeout) as response:
                payload = response.read()
            tmp = dest + ".part"
            with open(tmp, "wb") as handle:
                handle.write(payload)
            os.replace(tmp, dest)
            return dest, True, len(payload)
        except HTTPError as exc:
            if exc.code == 404:
                return dest, False, 0
            time.sleep(1.0 * attempt)
        except (URLError, TimeoutError, OSError):
            time.sleep(1.0 * attempt)
    return dest, False, 0


def fetch_sepsis2019(
    data_dir: str,
    max_patients: int = 2000,
    set_names: Sequence[str] = ("A",),
    force: bool = False,
    workers: int = 12,
) -> dict:
    """Fetch up to ``max_patients`` hourly records per set from PhysioNet.

    The server has no archive for the training data (one ``.psv`` per patient),
    so files are fetched individually. ``max_patients`` keeps a pilot run small;
    pass a larger value (40,336 covers A+B) for the full cohort.
    """
    results = []
    for set_name in set_names:
        target_dir = os.path.join(data_dir, "sepsis2019", f"training_set{set_name}")
        os.makedirs(target_dir, exist_ok=True)
        jobs = []
        for index in range(1, int(max_patients) + 1):
            patient = f"p{index:06d}.psv"
            jobs.append((SEPSIS_BASE.format(set_name=set_name, patient=f"p{index:06d}"), os.path.join(target_dir, patient)))
        fetched = 0
        with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
            futures = [pool.submit(_fetch_one_psv, url, dest, force, 60) for url, dest in jobs]
            for future in as_completed(futures):
                dest, ok, _size = future.result()
                if ok:
                    fetched += 1
        results.append({"set": set_name, "requested": int(max_patients), "available": fetched, "dir": target_dir})
    info = {
        "dataset": "sepsis2019",
        "sets": results,
        "license": SEPSIS_LICENSE,
        "fetched_at": _now(),
        "note": "individual .psv files; no archive on the server as of 2026-11-29",
    }
    _write_manifest(data_dir, "sepsis2019", info)
    return info


def fetch_ulb(data_dir: str, force: bool = False) -> dict:
    """Fetch the ULB credit-card file through OpenML dataset 1597."""
    target = os.path.join(data_dir, "creditcard.csv")
    if os.path.exists(target) and not force:
        return {"dataset": "ulb", "path": target, "bytes": os.path.getsize(target), "skipped": True}
    from src.utils.imports import optional_import

    pd = optional_import("pandas", purpose="saving the ULB file")
    sklearn_datasets = optional_import("sklearn.datasets", purpose="OpenML mirror of ULB")
    try:
        frame = sklearn_datasets.fetch_openml(data_id=1597, as_frame=True).frame
    except Exception as exc:  # network, OpenML outage, or a proxy failure
        raise RuntimeError(
            "could not fetch ULB from OpenML (dataset 1597): "
            f"{exc}. Download creditcard.csv from Kaggle (mlg-ulb/creditcardfraud) and place it at "
            f"{target}"
        ) from exc
    os.makedirs(data_dir, exist_ok=True)
    frame.to_csv(target, index=False)
    info = {"dataset": "ulb", "path": target, "bytes": os.path.getsize(target), "source": "openml:1597", "fetched_at": _now()}
    _write_manifest(data_dir, "ulb", info)
    return info


FETCHERS = {
    "ulb": fetch_ulb,
    "diabetes130": fetch_diabetes130,
    "thyroid": fetch_thyroid,
    "sepsis2019": fetch_sepsis2019,
}


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download the benchmark's public datasets into data/raw.")
    parser.add_argument("--dataset", action="append", choices=[*FETCHERS, "all"], help="dataset(s) to fetch; default all")
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--force", action="store_true", help="re-download even if the file exists")
    parser.add_argument("--max-patients", type=int, default=2000, help="sepsis2019: patients per set")
    parser.add_argument("--sets", default="A", help="sepsis2019: comma-separated set names, e.g. A,B")
    parser.add_argument("--workers", type=int, default=12, help="sepsis2019: parallel downloads")
    parser.add_argument("--dry-run", action="store_true", help="print the URLs that would be fetched")
    args = parser.parse_args(list(argv) if argv is not None else None)

    requested = args.dataset or ["all"]
    names = list(FETCHERS) if "all" in requested else [n for n in requested if n in FETCHERS]
    failures = 0
    for name in names:
        print(f"[{name}] ...", flush=True)
        try:
            if args.dry_run:
                print(f"  would fetch into {args.data_dir}: {name}")
                continue
            if name == "sepsis2019":
                info = fetch_sepsis2019(
                    args.data_dir,
                    max_patients=args.max_patients,
                    set_names=[s.strip() for s in args.sets.split(",") if s.strip()],
                    force=args.force,
                    workers=args.workers,
                )
            else:
                info = FETCHERS[name](args.data_dir, force=args.force)
            print(f"  ok: {json.dumps(info, ensure_ascii=False, default=str)}", flush=True)
        except Exception as exc:
            failures += 1
            print(f"  FAILED: {exc}", file=sys.stderr, flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
