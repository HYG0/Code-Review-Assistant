"""Build the offline v2 feature matrices for the Hurdle model (stage T2.5).

Every row of ``data/processed/dataset.parquet`` is passed through **the same
pipeline as the online service**:

.. code-block:: text

    raw bytes -> analyzer.decode_source(bytes)
              -> analyzer.analyze_with_tree(bytes)   # Report + ast tree
              -> ml.features.extract_features_catalog(source, tree, report)

* ``source_column == "ai"``     -> features of the record's ``AICode``;
* ``source_column == "human"``  -> features of the original ``HumanCode`` text,
  resolved deterministically by the first raw record whose normalized HumanCode
  hash equals the dataset ``hc_norm_hash`` (the dataset keys are not trusted for
  this lookup; only the hash is).  The dedup-normalized text is *never* used for
  feature extraction -- only ``decode_source(raw_bytes)`` -- so the offline
  vector matches the online one for the same file bytes.

The extractor never sees labels, the other authorship version of the file or any
model; the output contains only ``(part, row, source_column)`` keys and the
feature columns.  NaN means "cannot be computed" and is preserved in parquet.

Outputs (``data/processed/``):

* ``features_v2.parquet``      -- keys + exactly ``FEATURE_NAMES`` (43), float64;
* ``features_catalog.parquet`` -- keys + ``CATALOG_FEATURE_NAMES`` (60) for
  ablations; the 43-column v2 matrix is its documented subset;
* ``features_summary.json``    -- counts, timing, NaN shares, parity check,
  failures, cache stats.

The work is parallelised over the eight raw CSV parts with
``ProcessPoolExecutor`` (default ``min(8, cpu_count)`` workers) and cached per
part in ``data/processed/.features_cache/`` so reruns are idempotent: unchanged
parts are not recomputed.

Usage
-----
::

    python -m training.prepare_features
    python -m training.prepare_features --workers 4 --force
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import multiprocessing
import os
import pickle
import re
import sys
import tempfile
import time
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from code_review_assistant.analyzer import analyze_with_tree, decode_source
from code_review_assistant.ml.features import extract_features_catalog
from code_review_assistant.ml.schema import (
    CATALOG_FEATURE_NAMES,
    FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    schema_hash,
)
from training import config
from training.prepare_dataset import content_hash

csv.field_size_limit(sys.maxsize)

KEY_COLUMNS = ("part", "row", "source_column")
PIPELINE_VERSION = config.FEATURES_PIPELINE_VERSION
PART_RE = re.compile(r"HybridCodeAuthorship_part_(\d+)\.csv$")
SOURCE_COLUMNS = ("ai", "human")


# ---------------------------------------------------------------------------
# The one extraction pipeline (offline must be identical to online)
# ---------------------------------------------------------------------------
def extract_feature_vectors(content: bytes) -> tuple[list[float], list[float], float]:
    """Run the exact online pipeline on raw file bytes.

    Returns ``(v2_vector, catalog_vector, seconds)`` where ``v2_vector`` follows
    ``FEATURE_NAMES`` and ``catalog_vector`` follows ``CATALOG_FEATURE_NAMES``.
    ``decode_source`` is called on the raw bytes, exactly like the worker does;
    the dedup-normalized dataset text is never passed to the extractor.
    """
    started = time.perf_counter()
    report, tree = analyze_with_tree(content)
    source = decode_source(content)
    catalog = extract_features_catalog(source, tree, report)
    v2 = [float(catalog[name]) for name in FEATURE_NAMES]
    catalog_values = [float(catalog[name]) for name in CATALOG_FEATURE_NAMES]
    return v2, catalog_values, time.perf_counter() - started


# ---------------------------------------------------------------------------
# Raw source loading
# ---------------------------------------------------------------------------
def _iter_raw_part(raw_dir: Path, part: int) -> Any:
    path = raw_dir / f"HybridCodeAuthorship_part_{part}.csv"
    if not path.is_file():
        raise FileNotFoundError(
            f"raw part {part} not found: {path}; run `python -m training.download_dataset`"
        )
    handle = path.open("r", encoding="utf-8", newline="")
    reader = csv.DictReader(handle)
    return handle, reader


def _sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def load_sources(
    raw_dir: Path, dataset: pd.DataFrame
) -> tuple[dict[int, list[dict[str, Any]]], dict[str, bytes], dict[str, Any]]:
    """Resolve raw bytes for every dataset row, grouped by raw CSV part.

    ``ai`` rows are looked up by their ``(part, row)`` keys.  ``human`` rows are
    resolved by the normalized HumanCode hash: the first raw record (scanning
    parts in order, rows in order) with a matching hash wins.  Features are
    always computed from the resolved raw text, not from the dedup-normalized
    dataset content.
    """
    ai_needed: dict[tuple[int, int], list[int]] = {}
    human_hashes: set[str] = set()
    for index, row in dataset.iterrows():
        source_column = row["source_column"]
        if source_column == "ai":
            ai_needed.setdefault((int(row["part"]), int(row["row"])), []).append(int(index))
        elif source_column == "human":
            human_hashes.add(str(row["hc_norm_hash"]))
        else:
            raise ValueError(f"unexpected source_column {source_column!r} at row {index}")

    parts = sorted(
        int(PART_RE.search(path.name).group(1))  # type: ignore[union-attr]
        for path in raw_dir.glob("HybridCodeAuthorship_part_*.csv")
    )
    if not parts:
        raise FileNotFoundError(
            f"no HybridCodeAuthorship_part_*.csv files under {raw_dir}; "
            "run `python -m training.download_dataset` first"
        )

    tasks_by_part: dict[int, list[dict[str, Any]]] = {part: [] for part in parts}
    human_sources: dict[str, tuple[int, int, bytes]] = {}
    ai_found: set[tuple[int, int]] = set()
    stats = {
        "raw_records_scanned": 0,
        "ai_keys_missing": 0,
        "human_hashes_missing": 0,
        "human_representative_mismatch": 0,
    }
    for part in parts:
        handle, reader = _iter_raw_part(raw_dir, part)
        try:
            for row_index, raw in enumerate(reader):
                stats["raw_records_scanned"] += 1
                key = (part, row_index)
                for dataset_index in ai_needed.get(key, []):
                    ai_found.add(key)
                    tasks_by_part[part].append(
                        {
                            "dataset_index": dataset_index,
                            "part": part,
                            "row": row_index,
                            "source_column": "ai",
                            "content": raw["AICode"].encode("utf-8", "surrogatepass"),
                            "error": None,
                        }
                    )
                human_code = raw["HumanCode"]
                human_hash = content_hash(human_code)
                if human_hash in human_hashes and human_hash not in human_sources:
                    human_sources[human_hash] = (
                        part,
                        row_index,
                        human_code.encode("utf-8", "surrogatepass"),
                    )
        finally:
            handle.close()
    stats["ai_keys_missing"] = len(set(ai_needed) - ai_found)

    for index, row in dataset[dataset["source_column"] == "human"].iterrows():
        human_hash = str(row["hc_norm_hash"])
        resolved = human_sources.get(human_hash)
        if resolved is None:
            stats["human_hashes_missing"] += 1
            continue
        source_part, source_row, content = resolved
        if (int(row["part"]), int(row["row"])) != (source_part, source_row):
            # Dataset keys are diagnostic only; the hash-based source wins.
            stats["human_representative_mismatch"] += 1
        tasks_by_part[source_part].append(
            {
                "dataset_index": int(index),
                "part": source_part,
                "row": source_row,
                "source_column": "human",
                "content": content,
                "error": None,
            }
        )
    return tasks_by_part, human_sources, stats


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------
def _process_bundle(bundle: dict[str, Any]) -> dict[str, Any]:
    part = bundle["part"]
    tasks = bundle["tasks"]
    v2 = np.full((len(tasks), len(FEATURE_NAMES)), np.nan, dtype=np.float64)
    catalog = np.full((len(tasks), len(CATALOG_FEATURE_NAMES)), np.nan, dtype=np.float64)
    dataset_indices: list[int] = []
    failures: list[dict[str, Any]] = []
    worker_seconds = 0.0
    for position, task in enumerate(tasks):
        dataset_indices.append(int(task["dataset_index"]))
        if task.get("error"):
            failures.append(
                {
                    "dataset_index": int(task["dataset_index"]),
                    "part": int(task["part"]),
                    "row": int(task["row"]),
                    "source_column": task["source_column"],
                    "error": str(task["error"]),
                }
            )
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                v2_row, catalog_row, elapsed = extract_feature_vectors(task["content"])
        except Exception as exc:  # noqa: BLE001 - record and continue
            failures.append(
                {
                    "dataset_index": int(task["dataset_index"]),
                    "part": int(task["part"]),
                    "row": int(task["row"]),
                    "source_column": task["source_column"],
                    "error": f"{type(exc).__name__}: {exc}"[:400],
                }
            )
            continue
        v2[position] = v2_row
        catalog[position] = catalog_row
        worker_seconds += elapsed
    return {
        "part": part,
        "dataset_indices": dataset_indices,
        "v2": v2,
        "catalog": catalog,
        "failures": failures,
        "worker_seconds": worker_seconds,
        "wall_seconds": bundle.get("wall_seconds"),
    }


# ---------------------------------------------------------------------------
# Cache helpers
# ---------------------------------------------------------------------------
def _bundle_fingerprint(part: int, tasks: list[dict[str, Any]], dataset_sha: str) -> str:
    digest = hashlib.sha256()
    digest.update(FEATURE_SCHEMA_VERSION.encode())
    digest.update(b"\0")
    digest.update(PIPELINE_VERSION.encode())
    digest.update(b"\0")
    digest.update(dataset_sha.encode())
    digest.update(b"\0")
    digest.update(str(part).encode())
    for task in sorted(
        tasks, key=lambda item: (item["dataset_index"], item["source_column"])
    ):
        digest.update(f"{task['dataset_index']}|{task['source_column']}|".encode())
        if task.get("error"):
            digest.update(str(task["error"]).encode())
        else:
            digest.update(_sha256_bytes(task["content"]).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def _cache_path(cache_dir: Path, part: int, fingerprint: str) -> Path:
    return cache_dir / f"part_{part}_{fingerprint[:24]}.pkl"


def _load_cache(path: Path, fingerprint: str) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        with path.open("rb") as handle:
            payload = pickle.load(handle)
    except (OSError, pickle.UnpicklingError):
        return None
    if payload.get("fingerprint") != fingerprint:
        return None
    return payload


def _save_cache(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
        Path(tmp_name).replace(path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


# ---------------------------------------------------------------------------
# Main build
# ---------------------------------------------------------------------------
def load_dataset(dataset_path: Path) -> pd.DataFrame:
    if not dataset_path.is_file():
        raise FileNotFoundError(
            f"dataset parquet not found: {dataset_path}; run `python -m training.prepare_dataset`"
        )
    dataset = pd.read_parquet(dataset_path)
    missing = [column for column in KEY_COLUMNS if column not in dataset.columns]
    if missing:
        raise ValueError(f"dataset is missing key columns: {missing}")
    if dataset["source_column"].isin(SOURCE_COLUMNS).all() is False:
        bad = sorted(set(dataset["source_column"]) - set(SOURCE_COLUMNS))
        raise ValueError(f"unexpected source_column values: {bad}")
    duplicated = int(dataset.duplicated(subset=list(KEY_COLUMNS)).sum())
    if duplicated:
        raise ValueError(f"{duplicated} duplicate keys in dataset")
    if dataset["source_column"].eq("human").any():
        if "hc_norm_hash" not in dataset.columns:
            raise ValueError("dataset is missing hc_norm_hash for human rows")
        human = dataset[dataset["source_column"] == "human"]
        if human["hc_norm_hash"].isna().any():
            raise ValueError("human rows have empty hc_norm_hash")
    return dataset


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if math.isnan(float(value)) else float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if value is None or isinstance(value, (str, int, bool)):
        return value
    return str(value)


def _nan_statistics(
    frame: pd.DataFrame, feature_names: tuple[str, ...], dataset: pd.DataFrame
) -> dict[str, Any]:
    overall = {name: float(frame[name].isna().mean()) for name in feature_names}
    by_source: dict[str, dict[str, float]] = {}
    for source_column in SOURCE_COLUMNS:
        mask = (dataset["source_column"] == source_column).to_numpy()
        subset = frame.loc[mask, list(feature_names)]
        if len(subset):
            by_source[source_column] = {
                name: float(subset[name].isna().mean()) for name in feature_names
            }
    features_with_nan = {name: share for name, share in overall.items() if share > 0}
    return {
        "overall": overall,
        "by_source_column": by_source,
        "features_with_nan": features_with_nan,
        "n_features_with_nan": len(features_with_nan),
        "max_nan_share": max(overall.values()) if overall else 0.0,
        "rows_with_any_nan": int(frame[list(feature_names)].isna().any(axis=1).sum()),
        "rows_all_nan": int(frame[list(feature_names)].isna().all(axis=1).sum()),
    }


def build_feature_matrix(
    *,
    dataset_path: Path = config.DATASET_PARQUET,
    raw_dir: Path = config.DATA_RAW,
    output_dir: Path = config.DATA_PROCESSED,
    workers: int = config.DEFAULT_FEATURE_WORKERS,
    force: bool = False,
    cache_dir: Path | None = None,
    parity_sample: int = 64,
) -> dict[str, Any]:
    """Build the v2 and catalog feature matrices and write all artifacts."""
    started = time.perf_counter()
    dataset_path = Path(dataset_path)
    raw_dir = Path(raw_dir)
    output_dir = Path(output_dir)
    cache_dir = Path(cache_dir) if cache_dir is not None else output_dir / ".features_cache"
    dataset = load_dataset(dataset_path)
    dataset_sha = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    print(f"[features] dataset rows: {len(dataset)}", flush=True)

    tasks_by_part, human_sources, source_stats = load_sources(raw_dir, dataset)
    print(
        f"[features] raw records scanned: {source_stats['raw_records_scanned']}; "
        f"parts: {sorted(tasks_by_part)}; human sources: {len(human_sources)}",
        flush=True,
    )
    if source_stats["ai_keys_missing"]:
        print(
            f"[features] WARNING: {source_stats['ai_keys_missing']} AI keys not found",
            flush=True,
        )

    # ---- plan bundles, fingerprints and cache hits ----
    bundles: dict[int, dict[str, Any]] = {}
    fingerprints: dict[int, str] = {}
    for part, tasks in tasks_by_part.items():
        if not tasks:
            continue
        fingerprint = _bundle_fingerprint(part, tasks, dataset_sha)
        fingerprints[part] = fingerprint
        bundles[part] = {
            "part": part,
            "tasks": tasks,
            "cache_path": _cache_path(cache_dir, part, fingerprint),
            "fingerprint": fingerprint,
        }

    results: dict[int, dict[str, Any]] = {}
    reused_parts: list[int] = []
    computed_parts: list[int] = []
    parity_contents: list[tuple[int, bytes]] = []

    # Deterministic parity sample: spread over parts, always include human rows.
    if parity_sample > 0:
        per_part = max(1, parity_sample // max(1, len(bundles)))
        for part, bundle in bundles.items():
            tasks = bundle["tasks"]
            parity_contents.append((tasks[0]["dataset_index"], tasks[0]["content"]))
            human_tasks = [task for task in tasks if task["source_column"] == "human"]
            if human_tasks:
                parity_contents.append(
                    (human_tasks[0]["dataset_index"], human_tasks[0]["content"])
                )
            for task in tasks[1:per_part]:
                parity_contents.append((task["dataset_index"], task["content"]))
        parity_contents = parity_contents[:parity_sample]

    to_compute: list[dict[str, Any]] = []
    for part, bundle in bundles.items():
        cached = None if force else _load_cache(bundle["cache_path"], bundle["fingerprint"])
        if cached is not None:
            results[part] = cached
            reused_parts.append(part)
        else:
            to_compute.append(bundle)

    if to_compute:
        workers = max(1, min(int(workers), len(to_compute)))
        if workers > 0 and os.cpu_count() and os.cpu_count() > 1:
            try:
                mp_context = multiprocessing.get_context("fork")
            except ValueError:  # pragma: no cover - non-fork platforms
                mp_context = None
        else:  # pragma: no cover - defensive
            mp_context = None
        print(
            f"[features] extracting {sum(len(b['tasks']) for b in to_compute)} rows "
            f"in {len(to_compute)} parts with {workers} worker(s)",
            flush=True,
        )
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp_context) as pool:
            futures = {}
            for bundle in to_compute:
                bundle["wall_seconds"] = time.perf_counter()
                future = pool.submit(_process_bundle, bundle)
                futures[future] = bundle["part"]
            for future in as_completed(futures):
                part = futures[future]
                result = future.result()
                result["fingerprint"] = fingerprints[part]
                result["cache_path"] = bundles[part]["cache_path"]
                results[part] = result
                computed_parts.append(part)
                _save_cache(
                    bundles[part]["cache_path"],
                    {
                        "fingerprint": fingerprints[part],
                        "part": part,
                        "dataset_indices": result["dataset_indices"],
                        "v2": result["v2"],
                        "catalog": result["catalog"],
                        "failures": result["failures"],
                        "worker_seconds": result["worker_seconds"],
                    },
                )
                minutes = result["worker_seconds"] / 60
                print(
                    f"[features] part {part}: {len(result['dataset_indices'])} rows, "
                    f"worker {minutes:.2f} min, failures {len(result['failures'])}",
                    flush=True,
                )

    # ---- assemble matrices in dataset order ----
    row_count = len(dataset)
    v2_matrix = np.full((row_count, len(FEATURE_NAMES)), np.nan, dtype=np.float64)
    catalog_matrix = np.full(
        (row_count, len(CATALOG_FEATURE_NAMES)), np.nan, dtype=np.float64
    )
    failures: list[dict[str, Any]] = []
    covered_indices: set[int] = set()
    worker_seconds = 0.0
    part_timing: dict[str, Any] = {}
    for part, result in results.items():
        indices = np.asarray(result["dataset_indices"], dtype=np.int64)
        if len(indices):
            valid = (indices >= 0) & (indices < row_count)
            v2_matrix[indices[valid]] = result["v2"][valid]
            catalog_matrix[indices[valid]] = result["catalog"][valid]
            covered_indices.update(int(index) for index in indices[valid])
        failures.extend(result.get("failures", []))
        worker_seconds += float(result.get("worker_seconds", 0.0))
        part_timing[str(part)] = {
            "rows": int(len(result["dataset_indices"])),
            "worker_seconds": float(result.get("worker_seconds", 0.0)),
            "failures": int(len(result.get("failures", []))),
        }
    # dataset rows that could not be mapped to any raw source at all
    for missing_index in range(row_count):
        if missing_index in covered_indices:
            continue
        missing_row = dataset.iloc[missing_index]
        failures.append(
            {
                "dataset_index": missing_index,
                "part": int(missing_row["part"]),
                "row": int(missing_row["row"]),
                "source_column": str(missing_row["source_column"]),
                "error": "no raw source mapped (missing AI key or HumanCode hash)",
            }
        )
    failures.sort(key=lambda item: item["dataset_index"])

    keys = dataset[list(KEY_COLUMNS)].reset_index(drop=True)
    features_v2 = pd.concat(
        [keys, pd.DataFrame(v2_matrix, columns=list(FEATURE_NAMES))], axis=1
    )
    features_catalog = pd.concat(
        [keys, pd.DataFrame(catalog_matrix, columns=list(CATALOG_FEATURE_NAMES))],
        axis=1,
    )

    # ---- offline/online parity check on the recorded raw bytes ----
    parity_mismatches: list[dict[str, Any]] = []
    parity_checked = 0
    for dataset_index, content in parity_contents:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                direct_v2, _, _ = extract_feature_vectors(content)
        except Exception as exc:  # noqa: BLE001
            parity_mismatches.append(
                {
                    "dataset_index": int(dataset_index),
                    "error": f"{type(exc).__name__}: {exc}"[:400],
                }
            )
            continue
        stored = v2_matrix[dataset_index]
        direct = np.asarray(direct_v2, dtype=np.float64)
        identical = np.array_equal(stored, direct, equal_nan=True)
        if not identical:
            parity_mismatches.append(
                {
                    "dataset_index": int(dataset_index),
                    "max_abs_diff": float(
                        np.nanmax(np.abs(stored - direct))
                        if not np.isnan(stored).all()
                        else float("nan")
                    ),
                }
            )
        parity_checked += 1

    # ---- write artifacts ----
    output_dir.mkdir(parents=True, exist_ok=True)
    v2_path = output_dir / config.FEATURES_V2_PARQUET.name
    catalog_path = output_dir / config.FEATURES_CATALOG_PARQUET.name
    summary_path = output_dir / config.FEATURES_SUMMARY.name
    features_v2.to_parquet(v2_path, index=False)
    features_catalog.to_parquet(catalog_path, index=False)
    total_seconds = time.perf_counter() - started
    processed_rows = int(np.isfinite(v2_matrix).any(axis=1).sum())
    extraction_rows = row_count - len(failures)
    total_extract_seconds = worker_seconds
    summary = {
        "dataset_version": (
            json.loads((output_dir / config.DATASET_SUMMARY.name).read_text(encoding="utf-8")).get(
                "dataset_version"
            )
            if (output_dir / config.DATASET_SUMMARY.name).is_file()
            else None
        ),
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_schema_hash": schema_hash(),
        "pipeline_version": PIPELINE_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "counts": {
            "dataset_rows": int(row_count),
            "rows_in_output": int(len(features_v2)),
            "rows_with_features": processed_rows,
            "rows_failed": int(len(failures)),
            "by_source_column": {
                str(source): int(count)
                for source, count in dataset["source_column"].value_counts().items()
            },
            "human_sources_resolved": int(len(human_sources)),
            "ai_keys_missing": int(source_stats["ai_keys_missing"]),
            "human_hashes_missing": int(source_stats["human_hashes_missing"]),
            "human_representative_key_mismatch": int(
                source_stats["human_representative_mismatch"]
            ),
            "keys_unique": bool(
                not features_v2.duplicated(subset=list(KEY_COLUMNS)).any()
            ),
        },
        "timing": {
            "total_seconds": float(total_seconds),
            "extraction_seconds": float(total_extract_seconds),
            "mean_ms_per_row": (
                float(total_extract_seconds * 1000.0 / extraction_rows)
                if extraction_rows
                else None
            ),
            "per_part": part_timing,
        },
        "nan": _nan_statistics(features_v2, FEATURE_NAMES, dataset),
        "parity": {
            "checked_rows": int(parity_checked),
            "mismatches": parity_mismatches,
            "ok": len(parity_mismatches) == 0 and parity_checked > 0,
            "method": (
                "raw bytes -> analyze_with_tree -> decode_source -> "
                "extract_features_catalog; compare with assembled matrix (NaN-aware)"
            ),
        },
        "failures": failures,
        "cache": {
            "parts_reused": reused_parts,
            "parts_computed": computed_parts,
            "parts_reused_count": len(reused_parts),
            "parts_computed_count": len(computed_parts),
            "dir": str(cache_dir),
        },
        "artifacts": {
            "features_v2": str(v2_path),
            "features_v2_bytes": v2_path.stat().st_size,
            "features_catalog": str(catalog_path),
            "features_catalog_bytes": catalog_path.stat().st_size,
            "summary": str(summary_path),
            "v2_feature_names": list(FEATURE_NAMES),
            "catalog_feature_names": list(CATALOG_FEATURE_NAMES),
        },
    }
    summary_path.write_text(
        json.dumps(_jsonable(summary), indent=1, ensure_ascii=False), encoding="utf-8"
    )
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build offline v2 feature matrices using the online pipeline."
    )
    parser.add_argument("--dataset", type=Path, default=config.DATASET_PARQUET)
    parser.add_argument("--raw-dir", type=Path, default=config.DATA_RAW)
    parser.add_argument("--output-dir", type=Path, default=config.DATA_PROCESSED)
    parser.add_argument(
        "--workers", type=int, default=config.DEFAULT_FEATURE_WORKERS,
        help="worker processes (default min(8, cpu))",
    )
    parser.add_argument("--force", action="store_true", help="ignore the part cache")
    args = parser.parse_args(argv)
    summary = build_feature_matrix(
        dataset_path=args.dataset,
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        workers=args.workers,
        force=args.force,
    )
    counts = summary["counts"]
    timing = summary["timing"]
    nan = summary["nan"]
    print(
        f"[features] done: {counts['rows_in_output']} rows, "
        f"failed {counts['rows_failed']}, "
        f"total {timing['total_seconds']:.1f}s "
        f"(extraction {timing['extraction_seconds']:.1f}s, "
        f"{timing['mean_ms_per_row']:.1f} ms/file)",
        flush=True,
    )
    print(
        f"[features] NaN: {nan['n_features_with_nan']} features with NaN, "
        f"max share {nan['max_nan_share']:.4f}, rows with any NaN "
        f"{nan['rows_with_any_nan']}",
        flush=True,
    )
    print(
        f"[features] parity: {summary['parity']['checked_rows']} rows checked, "
        f"{len(summary['parity']['mismatches'])} mismatches; "
        f"cache reused {summary['cache']['parts_reused_count']}/"
        f"{summary['cache']['parts_reused_count'] + summary['cache']['parts_computed_count']} parts",
        flush=True,
    )
    print(
        f"[features] wrote {summary['artifacts']['features_v2']} "
        f"({summary['artifacts']['features_v2_bytes']} bytes) and "
        f"{summary['artifacts']['features_catalog']} "
        f"({summary['artifacts']['features_catalog_bytes']} bytes)",
        flush=True,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
