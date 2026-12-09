"""Build the HybridCodeAuthorship Hurdle-model training dataset.

The pipeline turns the eight raw CSV parts into one flat sample table:

* **V1** -- every HybridCodeAuthorship record (``source_column="ai"``).  Targets
  are recomputed from the line labels, never from the published
  ``AILineProportion``::

      has_ai   = int(n_ai > 0)
      ai_ratio = n_ai / n_lines          # all lines, trivial included
      ai_ratio_nontrivial = n_ai_nontrivial / n_nontrivial   # reference only

* **V2_no_dup** -- V1 plus unique, admissible original ``HumanCode`` samples
  (``source_column="human"``, ``has_ai=0``, ``ai_ratio=0``).  Human rows are
  deduplicated by a normalized-content sha256; a human row whose content
  duplicates the ``AICode`` of an existing zero-AI record is *not* added (it
  would double-count an already present negative).

Admissibility mirrors the online service: valid Python 3.12 (``ast.parse`` +
``compile``), size <= ``MAX_FILE_BYTES`` (100 KiB; 30 KiB is kept as an
experiment flag) and ``count_significant_lines(source) >= MIN_SIGNIFICANT_LINES``
from :mod:`code_review_assistant.ml.features`.  The dataset ``Triviality``
column is *not* used for admissibility -- only the shared offline/online
function is.

A deterministic 60/20/20 split is assigned per DSU connected component built
from ``repo``, ``RecordId``, normalized HumanCode hash and normalized AICode
hash, so the same group ids/split serve both the classifier and the
conditional regressor.  Raw source code is never written to the outputs.

Usage
-----
::

    python -m training.prepare_dataset
    python -m training.prepare_dataset --raw-dir data/raw --output-dir data/processed
"""

from __future__ import annotations

import argparse
import ast
import csv
import fcntl
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

import pandas as pd

from code_review_assistant.analyzer import decode_source
from code_review_assistant.ml.features import count_significant_lines
from code_review_assistant.ml.schema import FEATURE_SCHEMA_VERSION
from training import config

csv.field_size_limit(sys.maxsize)

URL_REPO_RE = re.compile(r"github\.com/([^/]+/[^/]+)/blob/")
PART_RE = re.compile(r"HybridCodeAuthorship_part_(\d+)\.csv$")

REQUIRED_COLUMNS = frozenset(
    {
        "ModelId",
        "RecordId",
        "Language",
        "GitHubUrl",
        "HumanCode",
        "HumanCodeTier",
        "AICode",
        "AICodeTier",
        "AICodeLines",
        "LineNumber",
        "Attribution",
        "Triviality",
        "AILineProportion",
    }
)
ATTRIBUTION_VALUES = frozenset({"AI", "Human"})
TRIVIALITY_VALUES = frozenset({"Trivial", "Nontrivial"})


class DatasetValidationError(ValueError):
    """Raised when a raw record violates the documented dataset structure."""


# ---------------------------------------------------------------------------
# Content normalization / hashes
# ---------------------------------------------------------------------------
def normalize_content(source: str) -> str:
    """Canonical form used for deduplication and DSU grouping.

    The transformation is intentionally simple and deterministic: CRLF/CR line
    endings become LF, trailing whitespace is stripped from every line and
    leading/trailing blank lines are dropped.  Indentation is preserved (it is
    semantic in Python) and the content itself is never modified in any other
    way.  The same function is applied to ``AICode`` and ``HumanCode``.
    """
    text = source.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in text.split("\n")]
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)


def content_hash(source: str) -> str:
    """sha256 hex digest of the normalized content (never stores the code)."""
    normalized = normalize_content(source)
    return hashlib.sha256(normalized.encode("utf-8", "surrogatepass")).hexdigest()


def repo_from_url(url: str) -> str | None:
    """Extract ``owner/repo`` from a GitHub blob URL, or ``None``."""
    match = URL_REPO_RE.search(url or "")
    return f"{match.group(1)}" if match else None


# ---------------------------------------------------------------------------
# Source admissibility (shared online/offline rules)
# ---------------------------------------------------------------------------
def python_312_ok(source: str) -> bool:
    """Validate source with the Python 3.12 grammar *and* compile it."""
    if not source:
        return False
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ast.parse(source, filename="<hca>", feature_version=(3, 12))
            compile(source, "<hca>", "exec")
    except (SyntaxError, ValueError, TypeError, MemoryError, OverflowError):
        return False
    return True


def source_size_bytes(source: str) -> int:
    return len(source.encode("utf-8", "surrogatepass"))


def online_source(source: str) -> str:
    """Reproduce the online path: text -> upload bytes -> ``decode_source``.

    The worker decodes the uploaded bytes with
    :func:`code_review_assistant.analyzer.decode_source` (encoding detection +
    CRLF normalisation) and then runs the shared feature/significance helpers on
    that decoded text.  The dataset builder must do the same, otherwise the
    offline significance/parse verdict could differ from the online one for
    files with non-LF line endings.
    """
    return decode_source(source.encode("utf-8", "surrogatepass"))


def assess_source(source: str, *, max_file_bytes: int) -> dict[str, Any]:
    """Compute all admissibility flags for one source string."""
    raw_bytes = source.encode("utf-8", "surrogatepass")
    size_bytes = len(raw_bytes)
    decoded = decode_source(raw_bytes)  # identical to the online path
    parse_ok = python_312_ok(decoded)
    significant = count_significant_lines(decoded)
    size_ok = size_bytes <= max_file_bytes
    sig_ok = significant >= config.MIN_SIGNIFICANT_LINES
    size_ok_30k = size_bytes <= config.SIZE_LIMIT_EXPERIMENTS[0]
    return {
        "py312_ok": bool(parse_ok),
        "size_bytes": size_bytes,
        "size_chars": len(source),
        "significant_lines": int(significant),
        "size_ok": bool(size_ok),
        "size_ok_30k": bool(size_ok_30k),
        "sig_lines_ok": bool(sig_ok),
        "admissible": bool(parse_ok and size_ok and sig_ok),
        "admissible_30k": bool(parse_ok and size_ok_30k and sig_ok),
    }


# ---------------------------------------------------------------------------
# Raw parsing / target computation
# ---------------------------------------------------------------------------
def parse_list_field(value: str, field_name: str, context: str) -> list[Any]:
    try:
        parsed = ast.literal_eval(value)
    except (ValueError, SyntaxError) as exc:  # malformed Python literal
        raise DatasetValidationError(
            f"{context}: cannot parse {field_name!r} as a Python literal: {exc}"
        ) from exc
    if not isinstance(parsed, list):
        raise DatasetValidationError(
            f"{context}: {field_name!r} is {type(parsed).__name__}, expected list"
        )
    return parsed


def compute_targets(
    attribution: list[str],
    triviality: list[str],
    n_lines: int | None = None,
) -> dict[str, Any]:
    """Recompute the targets from the per-line attribution labels.

    ``has_ai`` is the binary presence of at least one AI-attributed line and
    ``ai_ratio`` is the all-line AI fraction (the published ``AILineProportion``
    semantics).  The nontrivial-only fraction is kept as a reference value.
    """
    if n_lines is None:
        n_lines = len(attribution)
    if not (len(attribution) == len(triviality) == n_lines):
        raise DatasetValidationError("attribution/triviality length mismatch")
    n_ai = sum(1 for label in attribution if label == "AI")
    n_ai_nontrivial = sum(
        1
        for label, trivial in zip(attribution, triviality)
        if label == "AI" and trivial == "Nontrivial"
    )
    n_trivial = sum(1 for trivial in triviality if trivial == "Trivial")
    n_nontrivial = n_lines - n_trivial
    return {
        "has_ai": int(n_ai > 0),
        "n_ai": n_ai,
        "n_ai_nontrivial": n_ai_nontrivial,
        "n_trivial": n_trivial,
        "n_nontrivial": n_nontrivial,
        "ai_ratio": n_ai / n_lines if n_lines else math.nan,
        "ai_ratio_nontrivial": (
            n_ai_nontrivial / n_nontrivial if n_nontrivial else math.nan
        ),
    }


@dataclass
class ParsedRecord:
    """One validated HCA record; source code is intentionally not retained."""

    part: int
    row: int
    ModelId: str
    RecordId: str
    Language: str
    GitHubUrl: str
    repo: str | None
    n_lines: int
    n_ai: int
    n_ai_trivial: int
    n_ai_nontrivial: int
    n_trivial: int
    n_nontrivial: int
    has_ai: int
    ai_ratio: float
    ai_ratio_nontrivial: float
    stored_ai_line_proportion: float
    target_mismatch_flag: int
    zero_provenance: str | None
    ai_norm_hash: str
    hc_norm_hash: str
    ai_bytes: int
    ai_chars: int
    hc_bytes: int
    hc_chars: int
    n_hc_lines: int
    py312_ok: bool
    significant_lines: int
    size_ok: bool
    size_ok_30k: bool
    sig_lines_ok: bool
    admissible_100k: bool
    admissible_30k: bool


def _zero_provenance(
    aic_lines: list[str], human_code: str
) -> str:
    """Classify why an all-human record has has_ai == 0."""
    human_lines = human_code.splitlines()
    if aic_lines == human_lines:
        return "identical_lines"
    from collections import Counter

    aic_counter = Counter(line.strip() for line in aic_lines if line.strip())
    human_counter = Counter(line.strip() for line in human_lines if line.strip())
    if aic_counter == human_counter:
        return "whitespace_only_diff"
    return "content_lines_removed"


def parse_record(
    raw: dict[str, str], part: int, row: int
) -> tuple[ParsedRecord, str]:
    """Validate one raw CSV row and return ``(record, human_code)``."""
    context = f"part {part} row {row}"
    missing = REQUIRED_COLUMNS.difference(raw)
    if missing:
        raise DatasetValidationError(f"{context}: missing columns {sorted(missing)}")
    model_id = raw["ModelId"]
    record_id = raw["RecordId"]
    context = f"part {part} row {row} (ModelId={model_id!r}, RecordId={record_id!r})"
    human_code = raw["HumanCode"]
    ai_code = raw["AICode"]
    if not human_code:
        raise DatasetValidationError(f"{context}: empty HumanCode")
    if not ai_code:
        raise DatasetValidationError(f"{context}: empty AICode")

    aic_lines = parse_list_field(raw["AICodeLines"], "AICodeLines", context)
    line_numbers = parse_list_field(raw["LineNumber"], "LineNumber", context)
    attribution = parse_list_field(raw["Attribution"], "Attribution", context)
    triviality = parse_list_field(raw["Triviality"], "Triviality", context)
    n_lines = len(aic_lines)
    if not (n_lines == len(line_numbers) == len(attribution) == len(triviality)):
        raise DatasetValidationError(
            f"{context}: list lengths differ (AICodeLines={n_lines}, "
            f"LineNumber={len(line_numbers)}, Attribution={len(attribution)}, "
            f"Triviality={len(triviality)})"
        )
    if n_lines == 0:
        raise DatasetValidationError(f"{context}: empty line label lists")
    if line_numbers != list(range(1, n_lines + 1)):
        raise DatasetValidationError(f"{context}: LineNumber is not 1-based [1..n]")
    if aic_lines != ai_code.splitlines():
        raise DatasetValidationError(
            f"{context}: AICodeLines does not equal AICode.splitlines()"
        )
    invalid_attr = set(attribution) - ATTRIBUTION_VALUES
    if invalid_attr:
        raise DatasetValidationError(
            f"{context}: unexpected Attribution values {sorted(invalid_attr)}"
        )
    invalid_triv = set(triviality) - TRIVIALITY_VALUES
    if invalid_triv:
        raise DatasetValidationError(
            f"{context}: unexpected Triviality values {sorted(invalid_triv)}"
        )

    targets = compute_targets(attribution, triviality, n_lines)
    try:
        stored = float(raw["AILineProportion"])
    except (TypeError, ValueError) as exc:
        raise DatasetValidationError(
            f"{context}: AILineProportion is not a float: {raw['AILineProportion']!r}"
        ) from exc
    mismatch = int(abs(stored - targets["ai_ratio"]) >= 1e-9)
    zero_prov = (
        _zero_provenance(aic_lines, human_code) if targets["has_ai"] == 0 else None
    )
    ai_assessment = assess_source(ai_code, max_file_bytes=config.MAX_FILE_BYTES)

    record = ParsedRecord(
        part=part,
        row=row,
        ModelId=model_id,
        RecordId=record_id,
        Language=raw["Language"],
        GitHubUrl=raw["GitHubUrl"],
        repo=repo_from_url(raw["GitHubUrl"]),
        n_lines=n_lines,
        n_ai=targets["n_ai"],
        n_ai_trivial=targets["n_ai"] - targets["n_ai_nontrivial"],
        n_ai_nontrivial=targets["n_ai_nontrivial"],
        n_trivial=targets["n_trivial"],
        n_nontrivial=targets["n_nontrivial"],
        has_ai=targets["has_ai"],
        ai_ratio=targets["ai_ratio"],
        ai_ratio_nontrivial=targets["ai_ratio_nontrivial"],
        stored_ai_line_proportion=stored,
        target_mismatch_flag=mismatch,
        zero_provenance=zero_prov,
        ai_norm_hash=content_hash(ai_code),
        hc_norm_hash=content_hash(human_code),
        ai_bytes=ai_assessment["size_bytes"],
        ai_chars=ai_assessment["size_chars"],
        hc_bytes=source_size_bytes(human_code),
        hc_chars=len(human_code),
        n_hc_lines=len(human_code.splitlines()),
        py312_ok=ai_assessment["py312_ok"],
        significant_lines=ai_assessment["significant_lines"],
        size_ok=ai_assessment["size_ok"],
        size_ok_30k=ai_assessment["size_ok_30k"],
        sig_lines_ok=ai_assessment["sig_lines_ok"],
        admissible_100k=ai_assessment["admissible"],
        admissible_30k=ai_assessment["admissible_30k"],
    )
    return record, human_code


@dataclass
class HumanCandidate:
    """Unique original HumanCode content considered for V2_no_dup."""

    hc_norm_hash: str
    source_part: int
    source_row: int
    RecordId: str
    repo: str | None
    Language: str
    HumanCodeTier: str
    GitHubUrl: str
    hc_bytes: int
    hc_chars: int
    n_hc_lines: int
    py312_ok: bool
    significant_lines: int
    size_ok: bool
    size_ok_30k: bool
    sig_lines_ok: bool
    admissible_100k: bool
    admissible_30k: bool


def load_records(
    raw_dir: Path | str = config.DATA_RAW,
) -> tuple[list[ParsedRecord], dict[str, HumanCandidate]]:
    """Parse all raw CSV parts; return records and unique HumanCode candidates."""
    raw_dir = Path(raw_dir)
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"raw data directory not found: {raw_dir}")
    paths = sorted(
        path for path in raw_dir.glob("HybridCodeAuthorship_part_*.csv")
        if PART_RE.search(path.name)
    )
    if not paths:
        raise FileNotFoundError(
            f"no HybridCodeAuthorship_part_*.csv files under {raw_dir}; "
            "run `python -m training.download_dataset` first"
        )
    records: list[ParsedRecord] = []
    human_candidates: dict[str, HumanCandidate] = {}
    for path in paths:
        part = int(PART_RE.search(path.name).group(1))  # type: ignore[union-attr]
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row_index, raw in enumerate(reader):
                record, human_code = parse_record(raw, part, row_index)
                records.append(record)
                if record.hc_norm_hash in human_candidates:
                    continue
                human_assessment = assess_source(
                    human_code, max_file_bytes=config.MAX_FILE_BYTES
                )
                human_candidates[record.hc_norm_hash] = HumanCandidate(
                    hc_norm_hash=record.hc_norm_hash,
                    source_part=part,
                    source_row=row_index,
                    RecordId=record.RecordId,
                    repo=record.repo,
                    Language=record.Language,
                    HumanCodeTier=raw["HumanCodeTier"],
                    GitHubUrl=record.GitHubUrl,
                    hc_bytes=human_assessment["size_bytes"],
                    hc_chars=human_assessment["size_chars"],
                    n_hc_lines=len(human_code.splitlines()),
                    py312_ok=human_assessment["py312_ok"],
                    significant_lines=human_assessment["significant_lines"],
                    size_ok=human_assessment["size_ok"],
                    size_ok_30k=human_assessment["size_ok_30k"],
                    sig_lines_ok=human_assessment["sig_lines_ok"],
                    admissible_100k=human_assessment["admissible"],
                    admissible_30k=human_assessment["admissible_30k"],
                )
    return records, human_candidates


# ---------------------------------------------------------------------------
# DSU grouping and split assignment
# ---------------------------------------------------------------------------
class _DSU:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, item: int) -> int:
        parent = self.parent
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(self, left: int, right: int) -> bool:
        root_left, root_right = self.find(left), self.find(right)
        if root_left == root_right:
            return False
        if self.rank[root_left] < self.rank[root_right]:
            root_left, root_right = root_right, root_left
        self.parent[root_right] = root_left
        if self.rank[root_left] == self.rank[root_right]:
            self.rank[root_left] += 1
        return True

    def n_components(self) -> int:
        return len({self.find(index) for index in range(len(self.parent))})


def build_groups(samples: list[dict[str, Any]]) -> tuple[list[int], dict[str, int]]:
    """DSU closure over repo / RecordId / HumanCode hash / AICode hash.

    Returns ``(group_ids, stats)`` where ``group_ids[i]`` is the compact group
    id of ``samples[i]`` (ids assigned by first appearance, deterministic) and
    ``stats`` contains merge counters.
    """
    size = len(samples)
    dsu = _DSU(size)
    by_record: dict[str, list[int]] = {}
    by_repo: dict[str, list[int]] = {}
    by_hc: dict[str, list[int]] = {}
    by_ai: dict[str, list[int]] = {}
    for index, sample in enumerate(samples):
        if sample["in_v1"]:
            by_record.setdefault(sample["RecordId"], []).append(index)
            if sample["repo"]:
                by_repo.setdefault(sample["repo"], []).append(index)
        if sample["hc_norm_hash"]:
            by_hc.setdefault(sample["hc_norm_hash"], []).append(index)
        if sample["ai_norm_hash"]:
            by_ai.setdefault(sample["ai_norm_hash"], []).append(index)

    merges = {"recordid": 0, "repo": 0, "hc_hash": 0, "ai_hash": 0}
    for key, indices in (
        ("recordid", by_record),
        ("repo", by_repo),
        ("hc_hash", by_hc),
        ("ai_hash", by_ai),
    ):
        for indices_for_key in indices.values():
            for other in indices_for_key[1:]:
                if dsu.union(indices_for_key[0], other):
                    merges[key] += 1

    root_to_group: dict[int, int] = {}
    group_ids: list[int] = []
    for index in range(size):
        root = dsu.find(index)
        group_id = root_to_group.get(root)
        if group_id is None:
            group_id = len(root_to_group)
            root_to_group[root] = group_id
        group_ids.append(group_id)
    stats = {
        "n_components": len(root_to_group),
        "merges": merges,
        "n_components_recordid_only": _count_components(
            (sample["RecordId"] for sample in samples if sample["in_v1"])
        ),
    }
    return group_ids, stats


def _count_components(keys: Iterable[str]) -> int:
    return len(set(keys))


def assign_group_split(
    group_sizes: dict[int, int],
    group_positives: dict[int, int],
    *,
    fractions: tuple[float, float, float] = config.SPLIT,
    seed: int = config.RANDOM_STATE,
) -> dict[int, str]:
    """Deterministic 60/20/20 group-level split.

    Groups are processed largest-first (ties broken reproducibly by a
    ``numpy.random.default_rng(seed)`` draw in group-id order).  Each group goes
    to the split with the largest relative deficit of both sample count and
    positive count, which keeps the split fractions and the ``has_ai``
    prevalence close to the global values.  No randomness affects the outcome
    once the input group ids are fixed, so the split is reproducible.
    """
    import numpy as np

    total = sum(group_sizes.values())
    total_pos = sum(group_positives.values())
    if total == 0:
        raise ValueError("cannot split an empty dataset")
    rng = np.random.default_rng(seed)
    tie_break = {group_id: float(rng.random()) for group_id in sorted(group_sizes)}
    order = sorted(group_sizes, key=lambda group_id: (-group_sizes[group_id], tie_break[group_id]))
    names = config.SPLIT_NAMES
    counts = dict.fromkeys(names, 0)
    positives = dict.fromkeys(names, 0)
    assignment: dict[int, str] = {}
    for group_id in order:
        size = group_sizes[group_id]
        positive = group_positives.get(group_id, 0)
        best_split = names[0]
        best_score = -math.inf
        for name, fraction in zip(names, fractions):
            target_count = fraction * total
            target_positive = fraction * total_pos
            count_deficit = (target_count - counts[name]) / target_count if target_count else 0.0
            if target_positive:
                positive_deficit = (
                    target_positive - positives[name]
                ) / target_positive
            else:
                positive_deficit = 0.0
            score = count_deficit + 0.5 * positive_deficit
            if score > best_score:
                best_score = score
                best_split = name
        assignment[group_id] = best_split
        counts[best_split] += size
        positives[best_split] += positive
    return assignment


# ---------------------------------------------------------------------------
# Dataset assembly
# ---------------------------------------------------------------------------
@dataclass
class BuildResult:
    samples: pd.DataFrame
    summary: dict[str, Any]
    manifest: dict[str, Any]


def _quantiles(values: Iterable[float]) -> dict[str, float]:
    cleaned = sorted(value for value in values if value is not None and not math.isnan(value))
    if not cleaned:
        return {}
    import numpy as np

    array = np.asarray(cleaned, dtype=float)
    qs = np.quantile(array, [0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0])
    return {
        "n": int(array.size),
        "mean": float(array.mean()),
        "std": float(array.std()),
        **{
            f"q{int(q * 100):02d}": float(value)
            for q, value in zip([0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0], qs)
        },
    }


def _split_statistics(samples: pd.DataFrame) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for split in config.SPLIT_NAMES:
        subset = samples[samples["split"] == split]
        result[split] = {
            "n": int(len(subset)),
            "n_pos": int(subset["has_ai"].sum()),
            "n_neg": int(len(subset) - subset["has_ai"].sum()),
            "pos_rate": float(subset["has_ai"].mean()) if len(subset) else None,
            "n_groups": int(subset["group_id"].nunique()),
            "share": float(len(subset) / len(samples)) if len(samples) else None,
        }
    return result


def build_dataset(
    records: list[ParsedRecord],
    human_candidates: dict[str, HumanCandidate],
    *,
    size_limits: tuple[int, int] = config.SIZE_LIMIT_EXPERIMENTS,
    random_state: int = config.RANDOM_STATE,
) -> BuildResult:
    """Build V1 + V2_no_dup samples, DSU groups and the shared split."""
    if not records:
        raise DatasetValidationError("no raw records loaded")
    size_30k, size_100k = size_limits
    if size_100k < size_30k:
        raise ValueError("size_limits must be (smaller, larger)")

    zero_ai_hashes = {record.ai_norm_hash for record in records if record.has_ai == 0}

    samples: list[dict[str, Any]] = []
    for record in records:
        samples.append(
            {
                "part": record.part,
                "row": record.row,
                "ModelId": record.ModelId,
                "RecordId": record.RecordId,
                "repo": record.repo,
                "Language": record.Language,
                "source_column": "ai",
                "in_v1": 1,
                "in_v2_no_dup": 1,
                "has_ai": record.has_ai,
                "ai_ratio": record.ai_ratio,
                "ai_ratio_nontrivial": record.ai_ratio_nontrivial,
                "n_lines": record.n_lines,
                "n_ai": record.n_ai,
                "n_ai_trivial": record.n_ai_trivial,
                "n_ai_nontrivial": record.n_ai_nontrivial,
                "n_trivial": record.n_trivial,
                "n_nontrivial": record.n_nontrivial,
                "stored_ai_line_proportion": record.stored_ai_line_proportion,
                "target_mismatch_flag": record.target_mismatch_flag,
                "size_bytes": record.ai_bytes,
                "size_chars": record.ai_chars,
                "n_significant_lines": record.significant_lines,
                "ai_bytes": record.ai_bytes,
                "hc_bytes": record.hc_bytes,
                "py312_ok": int(record.py312_ok),
                "size_ok_100k": int(record.size_ok),
                "size_ok_30k": int(record.size_ok_30k),
                "sig_lines_ok": int(record.sig_lines_ok),
                "admissible_100k": int(record.admissible_100k),
                "admissible_30k": int(record.admissible_30k),
                "hc_norm_hash": record.hc_norm_hash,
                "ai_norm_hash": record.ai_norm_hash,
                "zero_provenance": record.zero_provenance,
                "provenance": "ai_variant",
            }
        )

    # ---- V2_no_dup: unique admissible HumanCode rows, no zero-AI duplicates
    human_excluded = {"parse_3_12_fail": 0, "size_gt_100KiB": 0, "sig_lt_10": 0, "dup_with_zero_ai": 0}
    human_added = 0
    for candidate in human_candidates.values():
        if not candidate.py312_ok:
            human_excluded["parse_3_12_fail"] += 1
            continue
        if not candidate.size_ok:
            human_excluded["size_gt_100KiB"] += 1
            continue
        if not candidate.sig_lines_ok:
            human_excluded["sig_lt_10"] += 1
            continue
        if candidate.hc_norm_hash in zero_ai_hashes:
            human_excluded["dup_with_zero_ai"] += 1
            continue
        human_added += 1
        samples.append(
            {
                "part": candidate.source_part,
                "row": candidate.source_row,
                "ModelId": None,
                "RecordId": candidate.RecordId,
                "repo": candidate.repo,
                "Language": candidate.Language,
                "source_column": "human",
                "in_v1": 0,
                "in_v2_no_dup": 1,
                "has_ai": 0,
                "ai_ratio": 0.0,
                "ai_ratio_nontrivial": math.nan,
                "n_lines": candidate.n_hc_lines,
                "n_ai": 0,
                "n_ai_trivial": 0,
                "n_ai_nontrivial": 0,
                "n_trivial": 0,
                "n_nontrivial": 0,
                "stored_ai_line_proportion": math.nan,
                "target_mismatch_flag": 0,
                "size_bytes": candidate.hc_bytes,
                "size_chars": candidate.hc_chars,
                "n_significant_lines": candidate.significant_lines,
                "ai_bytes": math.nan,
                "hc_bytes": candidate.hc_bytes,
                "py312_ok": int(candidate.py312_ok),
                "size_ok_100k": int(candidate.size_ok),
                "size_ok_30k": int(candidate.size_ok_30k),
                "sig_lines_ok": int(candidate.sig_lines_ok),
                "admissible_100k": int(candidate.admissible_100k),
                "admissible_30k": int(candidate.admissible_30k),
                "hc_norm_hash": candidate.hc_norm_hash,
                "ai_norm_hash": None,
                "zero_provenance": "human_original",
                "provenance": "human_original",
            }
        )

    group_ids, group_stats = build_groups(samples)
    for sample, group_id in zip(samples, group_ids):
        sample["group_id"] = group_id
    sizes: dict[int, int] = {}
    positives: dict[int, int] = {}
    for sample in samples:
        group = sample["group_id"]
        sizes[group] = sizes.get(group, 0) + 1
        positives[group] = positives.get(group, 0) + int(sample["has_ai"])
    assignment = assign_group_split(sizes, positives, seed=random_state)
    for sample in samples:
        sample["group_id"] = int(sample["group_id"])
        sample["group_size"] = int(sizes[sample["group_id"]])
        sample["split"] = assignment[sample["group_id"]]

    dataframe = pd.DataFrame(samples)
    dataframe = dataframe.sort_values(
        ["in_v1", "part", "row", "source_column"], ascending=[False, True, True, True],
        kind="stable",
    ).reset_index(drop=True)
    key_duplicates = int(
        dataframe.duplicated(subset=["part", "row", "ModelId", "RecordId"]).sum()
    )
    if key_duplicates:
        raise DatasetValidationError(
            f"{key_duplicates} duplicate sample keys (part, row, ModelId, RecordId)"
        )
    if dataframe["group_id"].isna().any():
        raise DatasetValidationError("group_id contains missing values")
    # every group must live in exactly one split
    group_splits = dataframe.groupby("group_id")["split"].nunique()
    if int((group_splits > 1).sum()):
        raise DatasetValidationError("split leakage: a group spans multiple splits")

    # ---- summaries --------------------------------------------------------
    v1 = dataframe[dataframe["in_v1"] == 1]
    v1_adm_100k = v1[v1["admissible_100k"] == 1]
    v1_adm_30k = v1[v1["admissible_30k"] == 1]
    human_rows = dataframe[dataframe["source_column"] == "human"]
    negatives_before_human = int((v1["has_ai"] == 0).sum())
    positives_v1 = int(v1["has_ai"].sum())

    def balance(subset: pd.DataFrame) -> dict[str, Any]:
        positives = int(subset["has_ai"].sum())
        return {
            "n": int(len(subset)),
            "n_pos": positives,
            "n_neg": int(len(subset) - positives),
            "pos_rate": float(positives / len(subset)) if len(subset) else None,
        }

    positive_ratios = v1.loc[v1["has_ai"] == 1, "ai_ratio"]
    model_balance = {
        str(model): balance(group) for model, group in v1.groupby("ModelId")
    }
    filter_steps = [
        ("V1 base", v1),
        ("+ py312_ok", v1[v1["py312_ok"] == 1]),
        ("+ size<=100KiB", v1[(v1["py312_ok"] == 1) & (v1["size_ok_100k"] == 1)]),
        (
            "+ sig_lines>=MIN (100KiB)",
            v1[v1["admissible_100k"] == 1],
        ),
        (
            "+ sig_lines>=MIN (30KiB)",
            v1[v1["admissible_30k"] == 1],
        ),
    ]
    summary = {
        "dataset_version": config.DATASET_VERSION,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": {
            "raw_dir": str(config.DATA_RAW),
            "parts": len({record.part for record in records}),
            "raw_records": len(records),
            "validation": {
                "list_alignment_errors": 0,
                "line_number_errors": 0,
                "splitlines_errors": 0,
                "list_parse_errors": 0,
                "target_mismatch_rows": int(v1["target_mismatch_flag"].sum()),
            },
        },
        "config": {
            "random_state": random_state,
            "split": list(config.SPLIT),
            "max_file_bytes": size_100k,
            "size_limit_experiments": [size_30k, size_100k],
            "min_significant_lines": config.MIN_SIGNIFICANT_LINES,
        },
        "counts": {
            "v1_rows": int(len(v1)),
            "v1_admissible_100k": int(len(v1_adm_100k)),
            "v1_admissible_30k": int(len(v1_adm_30k)),
            "v2_rows": int(len(dataframe)),
            "v2_human_rows_added": int(len(human_rows)),
            "unique_human_codes": int(len(human_candidates)),
            "human_excluded": human_excluded,
            "positives_v1": positives_v1,
            "negatives_v1": negatives_before_human,
        },
        "targets": {
            "v1_has_ai": balance(v1),
            "v2_has_ai": balance(dataframe),
            "v1_admissible_100k_has_ai": balance(v1_adm_100k),
            "positive_ai_ratio": _quantiles(positive_ratios),
            "positive_ai_ratio_nontrivial": _quantiles(
                v1.loc[v1["has_ai"] == 1, "ai_ratio_nontrivial"]
            ),
        },
        "filters": [{"step": step, **balance(subset)} for step, subset in filter_steps],
        "by_model": model_balance,
        "split": {
            "v1": _split_statistics(v1),
            "v2": _split_statistics(dataframe),
        },
        "groups": {
            "n_groups": int(dataframe["group_id"].nunique()),
            "components_recordid_only": group_stats["n_components_recordid_only"],
            "merges": group_stats["merges"],
            "max_group_size": int(dataframe.groupby("group_id").size().max()),
            "mean_group_size": float(dataframe.groupby("group_id").size().mean()),
            "split_leakage_groups": 0,
        },
        "sizes": {
            "size_bytes_quantiles_v1": _quantiles(v1["size_bytes"]),
            "human_rows_size_bytes_quantiles": _quantiles(human_rows["size_bytes"]),
        },
    }

    manifest_payload = {
        "split_version": config.SPLIT_VERSION,
        "dataset_version": config.DATASET_VERSION,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "algorithm": (
            "DSU(repo, RecordId, normalized HumanCode sha256, normalized AICode sha256); "
            "deterministic greedy 60/20/20 by group, balancing sample count and has_ai positives"
        ),
        "seed": random_state,
        "fractions": dict(zip(config.SPLIT_NAMES, config.SPLIT)),
        "keys": ["repo", "RecordId", "hc_norm_hash", "ai_norm_hash"],
        "row_count": int(len(dataframe)),
        "group_count": int(dataframe["group_id"].nunique()),
        "groups": {str(group_id): split for group_id, split in sorted(assignment.items())},
        "statistics": {
            "v1": _split_statistics(v1),
            "v2": _split_statistics(dataframe),
        },
    }
    manifest_sha = hashlib.sha256(
        json.dumps(manifest_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    manifest = {**manifest_payload, "sha256": manifest_sha}
    summary["split"]["manifest_sha256"] = manifest_sha
    summary["split"]["manifest_path"] = str(config.SPLIT_MANIFEST)
    summary["row_count"] = int(len(dataframe))
    return BuildResult(samples=dataframe, summary=summary, manifest=manifest)


# ---------------------------------------------------------------------------
# Artifact writing
# ---------------------------------------------------------------------------
def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        Path(tmp_name).replace(path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def _atomic_write_json(path: Path, payload: Any) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=1, ensure_ascii=False, sort_keys=False))


def append_metrics_section(path: Path, section: dict[str, Any]) -> None:
    """Append/update the ``dataset`` section of ``metrics.json`` safely.

    The file is shared with other pipeline stages: existing keys are preserved
    and each write appends one entry to ``history`` (append-only convention).
    A ``flock`` on a sibling lock file serialises concurrent writers.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(path.suffix + ".lock")
    with lock_path.open("w", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            if path.is_file():
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    data = {"_legacy_non_json": path.read_text(encoding="utf-8")}
            else:
                data = {}
            if not isinstance(data, dict):
                data = {"_legacy": data}
            history = data.get("history")
            if not isinstance(history, list):
                history = []
            history.append(
                {
                    "stage": "dataset",
                    "timestamp": section.get("generated_at"),
                    "dataset_version": section.get("dataset_version"),
                    "row_count": section.get("row_count"),
                    "split_sha256": section.get("split", {}).get("manifest_sha256"),
                }
            )
            data["history"] = history
            data["dataset"] = section
            _atomic_write_json(path, data)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def write_outputs(
    result: BuildResult,
    *,
    dataset_path: Path = config.DATASET_PARQUET,
    summary_path: Path = config.DATASET_SUMMARY,
    manifest_path: Path = config.SPLIT_MANIFEST,
    metrics_path: Path = config.METRICS_JSON,
) -> dict[str, Any]:
    """Persist parquet dataset, summary, split manifest and metrics section."""
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    result.samples.to_parquet(dataset_path, index=False)
    _atomic_write_json(manifest_path, result.manifest)
    summary = dict(result.summary)
    summary["split"] = dict(summary.get("split", {}))
    summary["split"]["manifest_path"] = str(manifest_path)
    summary["artifacts"] = {
        "dataset": str(dataset_path),
        "summary": str(summary_path),
        "split_manifest": str(manifest_path),
        "dataset_bytes": dataset_path.stat().st_size,
    }
    _atomic_write_json(summary_path, summary)
    metrics_section = {
        "dataset_version": summary["dataset_version"],
        "feature_schema_version": summary["feature_schema_version"],
        "generated_at": summary["generated_at"],
        "row_count": summary["row_count"],
        "v1_rows": summary["counts"]["v1_rows"],
        "v2_human_rows_added": summary["counts"]["v2_human_rows_added"],
        "split": {
            "manifest_sha256": summary["split"]["manifest_sha256"],
            "statistics": summary["split"],
        },
        "artifacts": summary["artifacts"],
    }
    append_metrics_section(metrics_path, metrics_section)
    return summary


def load_raw_dataset(raw_dir: Path | str = config.DATA_RAW) -> BuildResult:
    """Convenience: load raw parts and build the dataset in one call."""
    records, human_candidates = load_records(raw_dir)
    return build_dataset(records, human_candidates)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build the HCA Hurdle-model dataset (V1 + V2_no_dup) with a shared split."
    )
    parser.add_argument("--raw-dir", type=Path, default=config.DATA_RAW)
    parser.add_argument("--output-dir", type=Path, default=config.DATA_PROCESSED)
    parser.add_argument(
        "--dataset-name", default=config.DATASET_PARQUET.name, help="output parquet name"
    )
    args = parser.parse_args(argv)
    started = time.time()
    print(f"[prepare] raw dir: {args.raw_dir}", flush=True)
    result = load_raw_dataset(args.raw_dir)
    elapsed_load = time.time() - started
    print(f"[prepare] built dataset in {elapsed_load:.1f}s", flush=True)
    output_dataset = args.output_dir / args.dataset_name
    summary = write_outputs(
        result,
        dataset_path=output_dataset,
        summary_path=args.output_dir / config.DATASET_SUMMARY.name,
        manifest_path=config.SPLIT_MANIFEST,
        metrics_path=config.METRICS_JSON,
    )
    counts = summary["counts"]
    print(
        f"[prepare] V1 rows: {counts['v1_rows']} (admissible 100 KiB: "
        f"{counts['v1_admissible_100k']}); V2 rows: {counts['v2_rows']} "
        f"(+{counts['v2_human_rows_added']} human)",
        flush=True,
    )
    print(
        f"[prepare] targets V1: pos {summary['targets']['v1_has_ai']['n_pos']} / "
        f"{counts['v1_rows']} ({summary['targets']['v1_has_ai']['pos_rate']:.4f}); "
        f"V2: pos {summary['targets']['v2_has_ai']['n_pos']} / "
        f"{counts['v2_rows']} ({summary['targets']['v2_has_ai']['pos_rate']:.4f})",
        flush=True,
    )
    for split in config.SPLIT_NAMES:
        stats = summary["split"]["v1"][split]
        print(
            f"[prepare] split {split}: {stats['n']} rows, "
            f"pos {stats['n_pos']} ({stats['pos_rate']:.4f}), {stats['n_groups']} groups",
            flush=True,
        )
    print(
        f"[prepare] groups: {summary['groups']['n_groups']} "
        f"(split leakage 0), manifest sha256: {summary['split']['manifest_sha256']}",
        flush=True,
    )
    print(
        f"[prepare] wrote {output_dataset} "
        f"({summary['artifacts']['dataset_bytes']} bytes), "
        f"{args.output_dir / config.DATASET_SUMMARY.name}",
        flush=True,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
