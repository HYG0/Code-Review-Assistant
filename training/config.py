"""Configuration for the HybridCodeAuthorship training data pipeline.

Single source of truth for filesystem locations, split parameters, dataset
versions and the admissibility limits shared with the online service.

``MIN_SIGNIFICANT_LINES`` / ``MAX_FILE_BYTES`` are re-exported from
:mod:`code_review_assistant.ml.schema` so offline (training) and online (worker)
code cannot drift apart.
"""

from __future__ import annotations

import os
from pathlib import Path

from code_review_assistant.ml.schema import (
    FEATURE_SCHEMA_VERSION,
    MAX_FILE_BYTES as _SCHEMA_MAX_FILE_BYTES,
    MIN_SIGNIFICANT_LINES as _SCHEMA_MIN_SIGNIFICANT_LINES,
)

# ---------------------------------------------------------------------------
# Filesystem layout
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
EXPERIMENTS = ROOT / "experiments"
EXPERIMENTS_SPLITS = EXPERIMENTS / "splits"

DATASET_PARQUET = DATA_PROCESSED / "dataset.parquet"
DATASET_SUMMARY = DATA_PROCESSED / "dataset_summary.json"

# Offline feature matrix (stage T2.5): one row per sample in dataset.parquet.
FEATURES_V2_PARQUET = DATA_PROCESSED / "features_v2.parquet"
FEATURES_CATALOG_PARQUET = DATA_PROCESSED / "features_catalog.parquet"
FEATURES_SUMMARY = DATA_PROCESSED / "features_summary.json"
FEATURES_CACHE_DIR = DATA_PROCESSED / ".features_cache"
FEATURES_PIPELINE_VERSION = "offline-features-v2.1"
DEFAULT_FEATURE_WORKERS = min(8, os.cpu_count() or 1)
SPLIT_MANIFEST = EXPERIMENTS_SPLITS / "split_v1.json"
METRICS_JSON = EXPERIMENTS / "metrics.json"

# ---------------------------------------------------------------------------
# Dataset download (CapitalOne-Research/c1-hybrid-code-authorship, Apache-2.0)
# ---------------------------------------------------------------------------
HCA_DATA_REPO_RAW = (
    "https://raw.githubusercontent.com/CapitalOne-Research/c1-hybrid-code-authorship"
    "/main/data"
)
HCA_PARTS = tuple(f"HybridCodeAuthorship_part_{index}.csv" for index in range(1, 9))

#: Expected byte size and git-blob sha1 of every part, pinned from the upstream
#: GitHub `data/` listing. Used for idempotent download + integrity checks.
HCA_PART_SIZES: dict[str, int] = {
    "HybridCodeAuthorship_part_1.csv": 83_066_763,
    "HybridCodeAuthorship_part_2.csv": 43_001_696,
    "HybridCodeAuthorship_part_3.csv": 38_689_099,
    "HybridCodeAuthorship_part_4.csv": 52_673_707,
    "HybridCodeAuthorship_part_5.csv": 37_129_877,
    "HybridCodeAuthorship_part_6.csv": 77_815_047,
    "HybridCodeAuthorship_part_7.csv": 40_626_247,
    "HybridCodeAuthorship_part_8.csv": 34_963_934,
}
HCA_PART_SHA1: dict[str, str] = {
    "HybridCodeAuthorship_part_1.csv": "96763267ca4e6705fe5f059ebf8ee561a4b73e09",
    "HybridCodeAuthorship_part_2.csv": "0e3272f4e25b796b3e94392675f3f6c7e8ab7719",
    "HybridCodeAuthorship_part_3.csv": "0783e146f51e48ac65ccc3fff9e39e4567a4263c",
    "HybridCodeAuthorship_part_4.csv": "e500d20b7a12c703d0f8f1c48c0b361a26228994",
    "HybridCodeAuthorship_part_5.csv": "a1c76149670357936154d6dbdf5605a1cbbf6239",
    "HybridCodeAuthorship_part_6.csv": "1fc1bb5e35ed96a7fc1d97bbae5fd65f4dec3077",
    "HybridCodeAuthorship_part_7.csv": "3610a75a43843521a37a46fde71a38dcc5f0e6ee",
    "HybridCodeAuthorship_part_8.csv": "28425696d60be4c7b9539f0a681a5c9968766223",
}

# ---------------------------------------------------------------------------
# Dataset / split parameters
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
SPLIT = (0.6, 0.2, 0.2)
SPLIT_NAMES = ("train", "val", "test")

#: Production admissibility limit and the size variants used in experiments.
MAX_FILE_BYTES = _SCHEMA_MAX_FILE_BYTES  # 100 KiB, mirrors service limit
SIZE_LIMIT_EXPERIMENTS = (30 * 1024, MAX_FILE_BYTES)

#: Mirrors `code_review_assistant.ml.schema.MIN_SIGNIFICANT_LINES` (10).
MIN_SIGNIFICANT_LINES = _SCHEMA_MIN_SIGNIFICANT_LINES

# ---------------------------------------------------------------------------
# Versions / artifact names
# ---------------------------------------------------------------------------
DATASET_VERSION = "hca-hurdle-v1"
SPLIT_VERSION = "split_v1"
FEATURE_SCHEMA_VERSION = FEATURE_SCHEMA_VERSION
SOURCE_COLUMNS = ("ai", "human")

__all__ = [
    "ROOT",
    "DATA_RAW",
    "DATA_PROCESSED",
    "MODELS",
    "EXPERIMENTS",
    "EXPERIMENTS_SPLITS",
    "DATASET_PARQUET",
    "DATASET_SUMMARY",
    "SPLIT_MANIFEST",
    "METRICS_JSON",
    "FEATURES_V2_PARQUET",
    "FEATURES_CATALOG_PARQUET",
    "FEATURES_SUMMARY",
    "FEATURES_CACHE_DIR",
    "FEATURES_PIPELINE_VERSION",
    "DEFAULT_FEATURE_WORKERS",
    "HCA_DATA_REPO_RAW",
    "HCA_PARTS",
    "HCA_PART_SIZES",
    "HCA_PART_SHA1",
    "RANDOM_STATE",
    "SPLIT",
    "SPLIT_NAMES",
    "MAX_FILE_BYTES",
    "SIZE_LIMIT_EXPERIMENTS",
    "MIN_SIGNIFICANT_LINES",
    "DATASET_VERSION",
    "SPLIT_VERSION",
    "FEATURE_SCHEMA_VERSION",
    "SOURCE_COLUMNS",
]
