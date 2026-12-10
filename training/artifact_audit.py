"""Audit HCA comment artifacts (Goal 1) and negative-label bias (Goal 2, Q12).

Motivation
----------
The strongest offline signal came from comment-based features (val classifier
AUC 0.703 / conditional-regressor MAE improvement 18.3%).  The HCA pipeline
rewrites files with an LLM that was explicitly asked to leave "summary"
comments around replaced code, so comment features could be exploiting
synthetic pipeline markers rather than transferable authorship style.  This
auditor quantifies, on the raw CSVs:

* comment/marker statistics for ``AICode`` vs ``HumanCode`` (per record, per
  source and per LLM), using a fixed list of pipeline-style marker patterns;
* how many ``AICode`` comment lines are AI- vs Human-attributed (line labels),
  i.e. how many comments the LLM actually emitted;
* whether markers occur only in ``AICode`` (introduced by the pipeline);

and for Q12 negative-label bias:

* ``generation_skip_suspect`` -- a per-sample flag for negatives that likely
  come from a generation skip/failure rather than a "true" mixed-authorship
  negative: large untouched files (>30/100 KiB with zero provenance
  ``identical_lines``/``whitespace_only_diff``), truncated outputs
  (``content_lines_removed``), and all-model-negative RecordIds.

Outputs
-------
* ``data/processed/artifact_flags.parquet`` -- one row per ``dataset.parquet``
  sample (keys ``part,row,source_column`` + numeric marker counts/flags and
  Q12 flags); no raw code is written.
* ``.research/artifact_audit.md`` -- human-readable report with real numbers
  (written by the analyst from the printed summary; the script prints all
  numbers needed for it).

Usage
-----
::

    python -m training.artifact_audit
    python -m training.artifact_audit --dataset data/processed/dataset.parquet
"""

from __future__ import annotations

import argparse
import ast
import csv
import io
import json
import re
import sys
import tokenize
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from training import config

csv.field_size_limit(sys.maxsize)

KEY_COLUMNS = ("part", "row", "source_column")
PART_RE = re.compile(r"HybridCodeAuthorship_part_(\d+)\.csv$")

#: Fixed pipeline-style marker patterns (case-insensitive).  Names are stable:
#: they are also the suffix of the ``n_<pattern>`` count columns.
MARKER_PATTERNS: dict[str, re.Pattern[str]] = {
    "generate_code": re.compile(r"generate\s+code", re.IGNORECASE),
    "here_is": re.compile(r"\bhere(?:'s|’s|\s+is|\s+are)\b", re.IGNORECASE),
    "explanation": re.compile(r"\bexplanation\b", re.IGNORECASE),
    "without_comments": re.compile(r"without\s+comments?", re.IGNORECASE),
    "summary": re.compile(r"\bsummary\b", re.IGNORECASE),
    "code_here": re.compile(r"\bcode\s+here\b", re.IGNORECASE),
    "apology": re.compile(r"\bapolog(?:y|ies|ize|ise|etic)\b", re.IGNORECASE),
    "note_colon": re.compile(r"^\s*(?:#+\s*)?note\s*:", re.IGNORECASE),
    "the_following": re.compile(r"\bthe\s+following\b", re.IGNORECASE),
    "markdown_fence": re.compile(r"```"),
    "language_name": re.compile(
        r"^\s*(?:#+\s*)?(?:python3?|java|c\+\+|cpp|javascript|typescript|js|go|"
        r"golang|rust|ruby|php|c#|csharp)\s*$",
        re.IGNORECASE,
    ),
    "as_an_ai": re.compile(r"\bas an ai\b|\bas a language model\b", re.IGNORECASE),
    "certainly": re.compile(r"^\s*(?:#+\s*)?certainly\b", re.IGNORECASE),
    "sure_here": re.compile(r"^\s*(?:#+\s*)?sure\b", re.IGNORECASE),
    "template_intro": re.compile(
        r"^\s*(?:#+\s*)?(?:here'?s|this is|below is|i have|i've)\b", re.IGNORECASE
    ),
}

#: Size buckets (upper bound in bytes, exclusive except the last): same as the
#: exploratory EDA size buckets so audit counts are comparable.
SIZE_BUCKETS: tuple[tuple[float, int], ...] = (
    (1 * 1024, 0),
    (2 * 1024, 1),
    (5 * 1024, 2),
    (10 * 1024, 3),
    (30 * 1024, 4),
    (100 * 1024, 5),
    (float("inf"), 6),
)
SIZE_BUCKET_LABELS = (
    "<=1KiB",
    "1-2KiB",
    "2-5KiB",
    "5-10KiB",
    "10-30KiB",
    "30-100KiB",
    ">100KiB",
)


@dataclass
class CommentStats:
    """Comment/marker statistics for one source string."""

    comment_count: int = 0
    comment_chars: int = 0
    marker_total: int = 0
    has_marker: int = 0
    pattern_counts: dict[str, int] = field(default_factory=dict)
    first_comment_text: str | None = None

    def as_columns(self, prefix: str) -> dict[str, Any]:
        columns = {
            f"{prefix}comment_count": self.comment_count,
            f"{prefix}comment_chars": self.comment_chars,
            f"{prefix}marker_total": self.marker_total,
            f"{prefix}has_marker": self.has_marker,
        }
        for name in MARKER_PATTERNS:
            columns[f"{prefix}n_{name}"] = self.pattern_counts.get(name, 0)
        return columns


def extract_comment_lines(source: str) -> list[tuple[int, str]]:
    """Return ``(line_number, comment_text)`` for every comment line.

    Comments are detected with :mod:`tokenize` so ``#`` characters inside
    strings are not confused with comments.  On tokenizer failure a documented
    line-based fallback is used (lines whose first non-space char is ``#``).
    """
    if not source:
        return []
    comments: list[tuple[int, str]] = []
    try:
        tokens = tokenize.generate_tokens(io.StringIO(source).readline)
        for token in tokens:
            if token.type == tokenize.COMMENT:
                comments.append((int(token.start[0]), token.string))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        comments = []  # discard partial tokenize results before the fallback
        for number, line in enumerate(source.splitlines(), start=1):
            stripped = line.lstrip()
            if stripped.startswith("#"):
                comments.append((number, stripped))
    return comments


def marker_counts(text: str) -> dict[str, int]:
    """Count every marker pattern in one comment text."""
    counts: dict[str, int] = {}
    for name, pattern in MARKER_PATTERNS.items():
        found = len(pattern.findall(text))
        if found:
            counts[name] = found
    return counts


def scan_source(source: str) -> CommentStats:
    """Scan all comments of one source string for markers."""
    comments = extract_comment_lines(source)
    stats = CommentStats(comment_count=len(comments))
    for _, text in comments:
        stats.comment_chars += len(text)
        counts = marker_counts(text)
        if counts:
            stats.marker_total += sum(counts.values())
            for name, found in counts.items():
                stats.pattern_counts[name] = stats.pattern_counts.get(name, 0) + found
    stats.has_marker = int(stats.marker_total > 0)
    if comments:
        stats.first_comment_text = comments[0][1].strip()[:120]
    return stats


# ---------------------------------------------------------------------------
# Goal 2: negative-label bias (Q12)
# ---------------------------------------------------------------------------
def zero_provenance_flags(ai_code: str, human_code: str) -> dict[str, int]:
    """Classify a record whose AICode has no AI-labelled lines.

    Mirrors the dataset builder rules so the audit is self-contained:

    * ``zero_identical_lines``      -- AICode lines equal HumanCode lines;
    * ``zero_whitespace_only``      -- same non-blank lines, only blank/edge
      whitespace differences;
    * ``zero_content_removed``      -- non-blank HumanCode lines are missing from
      AICode (truncation/pipeline failure);
    * ``zero_but_differs``          -- any of the above two non-identical cases.
    """
    ai_lines = ai_code.splitlines()
    human_lines = human_code.splitlines()
    if ai_lines == human_lines:
        return {
            "zero_identical_lines": 1,
            "zero_whitespace_only": 0,
            "zero_content_removed": 0,
            "zero_but_differs": 0,
        }
    from collections import Counter

    ai_counter = Counter(line.strip() for line in ai_lines if line.strip())
    human_counter = Counter(line.strip() for line in human_lines if line.strip())
    if ai_counter == human_counter:
        return {
            "zero_identical_lines": 0,
            "zero_whitespace_only": 1,
            "zero_content_removed": 0,
            "zero_but_differs": 1,
        }
    return {
        "zero_identical_lines": 0,
        "zero_whitespace_only": 0,
        "zero_content_removed": 1,
        "zero_but_differs": 1,
    }


def size_bucket(size_bytes: int) -> int:
    for upper_bound, bucket in SIZE_BUCKETS:
        if size_bytes <= upper_bound:
            return bucket
    return SIZE_BUCKETS[-1][1]


#: Criteria for ``generation_skip_suspect`` (documented + materialised as
#: component flags so training can choose a stricter/looser sensitivity set):
#:
#: generation_skip_suspect = negative AND
#:   ( size > 100 KiB                       # essentially all such rows are negative
#:     OR size > 30 KiB                     # large files were mostly skipped
#:     OR zero_content_removed              # truncated/reduced output, no AI label
#:     OR recordid_all_negative )           # every model version is negative
#:
#: Human-original V2 rows are *not* suspects (they are clean human sources).
def generation_skip_flags(row: pd.Series) -> dict[str, int]:
    is_negative = int(row["has_ai"] == 0 and row["source_column"] == "ai")
    size = int(row["size_bytes"])
    size_gt_30k = int(size > 30 * 1024)
    size_gt_100k = int(size > 100 * 1024)
    zero_identical = int(row.get("zero_identical_lines", 0) or 0)
    zero_whitespace = int(row.get("zero_whitespace_only", 0) or 0)
    zero_removed = int(row.get("zero_content_removed", 0) or 0)
    zero_but_differs = int(row.get("zero_but_differs", 0) or 0)
    recordid_all_negative = int(row.get("recordid_all_negative", 0) or 0)
    group_all_negative = int(row.get("group_all_negative", 0) or 0)
    suspect = int(
        is_negative
        and (
            size_gt_100k
            or size_gt_30k
            or zero_removed
            or recordid_all_negative
        )
    )
    strict = int(
        is_negative
        and (
            size_gt_100k
            or (size_gt_30k and (zero_identical or zero_whitespace))
            or zero_removed
            or recordid_all_negative
        )
    )
    return {
        "is_negative": is_negative,
        "size_bucket": size_bucket(size),
        "size_gt_30k": size_gt_30k,
        "size_gt_100k": size_gt_100k,
        "zero_identical_lines": zero_identical,
        "zero_whitespace_only": zero_whitespace,
        "zero_content_removed": zero_removed,
        "zero_but_differs": zero_but_differs,
        "recordid_all_negative": recordid_all_negative,
        "group_all_negative": group_all_negative,
        "generation_skip_suspect": suspect,
        "generation_skip_strict": strict,
    }


# ---------------------------------------------------------------------------
# Raw scanning
# ---------------------------------------------------------------------------
@dataclass
class RecordAudit:
    part: int
    row: int
    ModelId: str
    RecordId: str
    ai_stats: CommentStats
    human_stats: CommentStats
    ai_comment_lines_ai: int | None = None
    ai_comment_lines_human: int | None = None
    ai_marker_lines_ai: int | None = None
    ai_marker_lines_human: int | None = None
    zero_flags: dict[str, int] = field(default_factory=dict)


def _comment_attribution(
    ai_code: str, attribution: list[str]
) -> tuple[int, int, int, int]:
    comments = extract_comment_lines(ai_code)
    lines_ai = lines_human = markers_ai = markers_human = 0
    for line_number, text in comments:
        label = attribution[line_number - 1] if 0 < line_number <= len(attribution) else "Human"
        if label == "AI":
            lines_ai += 1
        else:
            lines_human += 1
        if marker_counts(text):
            if label == "AI":
                markers_ai += 1
            else:
                markers_human += 1
    return lines_ai, lines_human, markers_ai, markers_human


def scan_raw_records(
    raw_dir: Path, dataset_keys: set[tuple[int, int]]
) -> dict[tuple[int, int], RecordAudit]:
    """Scan raw parts, keeping only rows referenced by the dataset."""
    raw_dir = Path(raw_dir)
    paths = sorted(
        path for path in raw_dir.glob("HybridCodeAuthorship_part_*.csv") if PART_RE.search(path.name)
    )
    if not paths:
        raise FileNotFoundError(
            f"no HybridCodeAuthorship_part_*.csv files under {raw_dir}"
        )
    audits: dict[tuple[int, int], RecordAudit] = {}
    for path in paths:
        part = int(PART_RE.search(path.name).group(1))  # type: ignore[union-attr]
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row_index, raw in enumerate(reader):
                key = (part, row_index)
                if key not in dataset_keys:
                    continue
                ai_code = raw["AICode"]
                human_code = raw["HumanCode"]
                ai_stats = scan_source(ai_code)
                human_stats = scan_source(human_code)
                try:
                    attribution = ast.literal_eval(raw["Attribution"])
                except (ValueError, SyntaxError):
                    attribution = []
                lines_ai, lines_human, markers_ai, markers_human = _comment_attribution(
                    ai_code, attribution
                )
                audits[key] = RecordAudit(
                    part=part,
                    row=row_index,
                    ModelId=raw["ModelId"],
                    RecordId=raw["RecordId"],
                    ai_stats=ai_stats,
                    human_stats=human_stats,
                    ai_comment_lines_ai=lines_ai,
                    ai_comment_lines_human=lines_human,
                    ai_marker_lines_ai=markers_ai,
                    ai_marker_lines_human=markers_human,
                    zero_flags=zero_provenance_flags(ai_code, human_code),
                )
    return audits


# ---------------------------------------------------------------------------
# Build artifact flags table
# ---------------------------------------------------------------------------
def build_artifact_flags(
    *,
    dataset_path: Path = config.DATASET_PARQUET,
    raw_dir: Path = config.DATA_RAW,
    output_path: Path = config.DATA_PROCESSED / "artifact_flags.parquet",
) -> dict[str, Any]:
    """Compute marker flags and Q12 exclusion flags; write the parquet table."""
    dataset = pd.read_parquet(dataset_path)
    missing = [column for column in KEY_COLUMNS if column not in dataset.columns]
    if missing:
        raise ValueError(f"dataset is missing key columns: {missing}")
    required = {
        "has_ai",
        "ModelId",
        "RecordId",
        "size_bytes",
        "zero_provenance",
        "group_id",
        "source_column",
    }
    missing_required = required - set(dataset.columns)
    if missing_required:
        raise ValueError(f"dataset is missing columns: {sorted(missing_required)}")
    dataset_keys = {(int(part), int(row)) for part, row in dataset[["part", "row"]].itertuples(index=False)}
    print(f"[audit] dataset rows: {len(dataset)}; scanning raw parts: {len(dataset_keys)} keys", flush=True)
    audits = scan_raw_records(Path(raw_dir), dataset_keys)
    missing_keys = dataset_keys - set(audits)
    if missing_keys:
        print(f"[audit] WARNING: {len(missing_keys)} dataset keys not found in raw CSVs", flush=True)

    # Q12: label-bias context computed on HCA (ai) rows only.
    ai_rows = dataset[dataset["source_column"] == "ai"]
    recordid_all_negative = set(
        ai_rows.groupby("RecordId")["has_ai"].sum().loc[lambda totals: totals == 0].index
    )
    group_all_negative = set(
        ai_rows.groupby("group_id")["has_ai"].sum().loc[lambda totals: totals == 0].index
    )
    print(
        f"[audit] all-model-negative RecordIds: {len(recordid_all_negative)}; "
        f"all-negative groups: {len(group_all_negative)}",
        flush=True,
    )

    rows: list[dict[str, Any]] = []
    provenance_mismatches = 0
    marker_comparison = {"only_ai": 0, "only_human": 0, "both": 0, "neither": 0}
    for record in dataset.itertuples(index=False):
        key = (int(record.part), int(record.row))
        audit = audits.get(key)
        if audit is None:
            raise ValueError(f"raw record missing for dataset key {key}")
        if record.source_column == "ai":
            stats = audit.ai_stats
            ai_marker = int(stats.has_marker)
            human_marker = int(audit.human_stats.has_marker)
            if ai_marker and human_marker:
                marker_comparison["both"] += 1
            elif ai_marker:
                marker_comparison["only_ai"] += 1
            elif human_marker:
                marker_comparison["only_human"] += 1
            else:
                marker_comparison["neither"] += 1
            comment_lines_ai = audit.ai_comment_lines_ai or 0
            comment_lines_human = audit.ai_comment_lines_human or 0
            marker_lines_ai = audit.ai_marker_lines_ai or 0
            marker_lines_human = audit.ai_marker_lines_human or 0
            comment_total = comment_lines_ai + comment_lines_human
            marker_total = marker_lines_ai + marker_lines_human
            base = {
                "part": int(record.part),
                "row": int(record.row),
                "source_column": "ai",
                **stats.as_columns(""),
                "comment_lines_ai": comment_lines_ai,
                "comment_lines_human": comment_lines_human,
                "marker_lines_ai": marker_lines_ai,
                "marker_lines_human": marker_lines_human,
                "comment_ai_share": (
                    comment_lines_ai / comment_total if comment_total else float("nan")
                ),
                "marker_ai_share": marker_lines_ai / marker_total if marker_total else float("nan"),
            }
            zero_flags = dict(audit.zero_flags)
            base.update(zero_flags)
            # cross-check the independent recomputation against dataset provenance
            if int(record.has_ai) == 0 and record.zero_provenance:
                expected_removed = int(record.zero_provenance == "content_lines_removed")
                expected_whitespace = int(record.zero_provenance == "whitespace_only_diff")
                expected_identical = int(record.zero_provenance == "identical_lines")
                if (
                    zero_flags.get("zero_content_removed", 0) != expected_removed
                    or zero_flags.get("zero_whitespace_only", 0) != expected_whitespace
                    or zero_flags.get("zero_identical_lines", 0) != expected_identical
                ):
                    provenance_mismatches += 1
            base["recordid_all_negative"] = int(record.RecordId in recordid_all_negative)
            base["group_all_negative"] = int(record.group_id in group_all_negative)
            base["has_ai"] = int(record.has_ai)
            base["size_bytes"] = int(record.size_bytes)
            base.update(generation_skip_flags(pd.Series(base)))
            base.pop("has_ai", None)
            rows.append(base)
        else:
            stats = audit.human_stats
            rows.append(
                {
                    "part": int(record.part),
                    "row": int(record.row),
                    "source_column": "human",
                    **stats.as_columns(""),
                    "comment_lines_ai": 0,
                    "comment_lines_human": 0,
                    "marker_lines_ai": 0,
                    "marker_lines_human": 0,
                    "comment_ai_share": float("nan"),
                    "marker_ai_share": float("nan"),
                    "is_negative": 1,
                    "size_bucket": size_bucket(int(record.size_bytes)),
                    "size_gt_30k": int(record.size_bytes > 30 * 1024),
                    "size_gt_100k": int(record.size_bytes > 100 * 1024),
                    "zero_identical_lines": 0,
                    "zero_whitespace_only": 0,
                    "zero_content_removed": 0,
                    "zero_but_differs": 0,
                    "recordid_all_negative": 0,
                    "group_all_negative": 0,
                    "generation_skip_suspect": 0,
                    "generation_skip_strict": 0,
                }
            )
    flags = pd.DataFrame(rows)
    expected_keys = dataset[list(KEY_COLUMNS)].reset_index(drop=True)
    actual_keys = flags[list(KEY_COLUMNS)].reset_index(drop=True)
    if not expected_keys.equals(actual_keys):
        raise ValueError("artifact flags keys do not align with dataset keys")
    if len(flags) != len(dataset):
        raise ValueError("artifact flags row count differs from dataset")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    flags.to_parquet(output_path, index=False)
    print(f"[audit] wrote {output_path} ({output_path.stat().st_size} bytes)", flush=True)
    summary = summarise_flags(dataset, flags, output_path)
    summary["markers"]["ai_vs_human_marker_presence"] = marker_comparison
    summary["audit_diagnostics"] = {
        "provenance_recompute_mismatches": int(provenance_mismatches),
        "dataset_keys_missing_from_raw": int(len(missing_keys)),
    }
    return summary


# ---------------------------------------------------------------------------
# Summary (numbers for the report)
# ---------------------------------------------------------------------------
def _share(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else float("nan")


def summarise_flags(
    dataset: pd.DataFrame, flags: pd.DataFrame, output_path: Path
) -> dict[str, Any]:
    context_columns = [
        column
        for column in ("has_ai", "ModelId", "group_id", "RecordId")
        if column in dataset.columns
    ]
    merged = flags.merge(
        dataset[list(KEY_COLUMNS) + context_columns],
        on=list(KEY_COLUMNS),
        how="left",
        validate="one_to_one",
    )
    ai = merged[merged["source_column"] == "ai"]
    human = merged[merged["source_column"] == "human"]
    ai_markers = ai[ai["has_marker"] == 1]
    human_markers = human[human["has_marker"] == 1]
    comment_total_ai = int(ai["comment_count"].sum())
    comment_total_human = int(human["comment_count"].sum())
    marker_total_ai = int(ai["marker_total"].sum())
    marker_total_human = int(human["marker_total"].sum())
    lines_ai = int(ai["comment_lines_ai"].sum())
    lines_human = int(ai["comment_lines_human"].sum())
    marker_lines_ai = int(ai["marker_lines_ai"].sum())
    marker_lines_human = int(ai["marker_lines_human"].sum())
    per_pattern = {
        name: {
            "ai_occurrences": int(ai[f"n_{name}"].sum()),
            "human_occurrences": int(human[f"n_{name}"].sum()),
            "ai_records": int((ai[f"n_{name}"] > 0).sum()),
        }
        for name in MARKER_PATTERNS
    }
    # per LLM (ai rows only)
    per_model: dict[str, Any] = {}
    for model_id, subset in ai.groupby("ModelId"):
        model_comments = int(subset["comment_count"].sum())
        model_markers = int(subset["marker_total"].sum())
        per_model[str(model_id)] = {
            "rows": int(len(subset)),
            "comment_lines": model_comments,
            "marker_comments": model_markers,
            "marker_comment_share": _share(model_markers, model_comments),
            "rows_with_marker": int((subset["has_marker"] == 1).sum()),
            "rows_with_marker_share": _share(int((subset["has_marker"] == 1).sum()), len(subset)),
            "comment_ai_share": _share(
                int(subset["comment_lines_ai"].sum()),
                int(subset["comment_lines_ai"].sum() + subset["comment_lines_human"].sum()),
            ),
        }
    negative = ai[ai["is_negative"] == 1]
    suspects = ai[ai["generation_skip_suspect"] == 1]
    strict_suspects = ai[ai["generation_skip_strict"] == 1]
    negative_count = int((ai["is_negative"] == 1).sum())
    summary = {
        "counts": {
            "dataset_rows": int(len(flags)),
            "ai_rows": int(len(ai)),
            "human_rows": int(len(human)),
        },
        "comments": {
            "ai_comment_lines_total": comment_total_ai,
            "ai_comment_lines_ai_attributed": lines_ai,
            "ai_comment_lines_human_attributed": lines_human,
            "ai_comment_ai_share": _share(lines_ai, lines_ai + lines_human),
            "human_comment_lines_total_dataset_rows": comment_total_human,
            "ai_marker_occurrences": marker_total_ai,
            "human_marker_occurrences": marker_total_human,
            "ai_marker_comment_line_share": _share(marker_total_ai, comment_total_ai),
            "human_marker_comment_line_share": _share(marker_total_human, comment_total_human),
        },
        "markers": {
            "ai_rows_with_any_marker": int(len(ai_markers)),
            "ai_rows_with_any_marker_share": _share(len(ai_markers), len(ai)),
            "human_rows_with_any_marker": int(len(human_markers)),
            "human_rows_with_any_marker_share": _share(len(human_markers), len(human)),
            "markers_ai_attributed": marker_lines_ai,
            "markers_human_attributed": marker_lines_human,
            "marker_ai_share": _share(marker_lines_ai, marker_lines_ai + marker_lines_human),
            "per_pattern": per_pattern,
            "per_model": per_model,
        },
        "q12": {
            "negative_rows_ai": negative_count,
            "generation_skip_suspect": int(len(suspects)),
            "generation_skip_suspect_share_of_negatives": _share(
                len(suspects), negative_count
            ),
            "generation_skip_strict": int(len(strict_suspects)),
            "by_reason": {
                "size_gt_100k": int((suspects["size_gt_100k"] == 1).sum()),
                "size_gt_30k": int((suspects["size_gt_30k"] == 1).sum()),
                "zero_content_removed": int((suspects["zero_content_removed"] == 1).sum()),
                "recordid_all_negative": int((suspects["recordid_all_negative"] == 1).sum()),
            },
            "by_size_bucket": {},
            "by_model": {
                str(model): {
                    "negative": int((subset["is_negative"] == 1).sum()),
                    "suspect": int((subset["generation_skip_suspect"] == 1).sum()),
                }
                for model, subset in ai.groupby("ModelId")
            },
            "all_negative_recordids": int(
                ai.groupby("RecordId")["has_ai"].sum().loc[lambda sums: sums == 0].shape[0]
            ) if "has_ai" in ai.columns else None,
            "all_negative_groups": int(
                dataset[dataset["source_column"] == "ai"]
                .groupby("group_id")["has_ai"]
                .sum()
                .loc[lambda sums: sums == 0]
                .shape[0]
            ) if "has_ai" in dataset.columns else None,
        },
        "artifacts": {"flags": str(output_path), "bytes": output_path.stat().st_size},
    }
    # size bucket table: negatives/suspects per bucket
    size_table: dict[str, Any] = {}
    for bucket, label in enumerate(SIZE_BUCKET_LABELS):
        subset = ai[ai["size_bucket"] == bucket]
        size_table[label] = {
            "rows": int(len(subset)),
            "negative": int((subset["is_negative"] == 1).sum()),
            "suspect": int((subset["generation_skip_suspect"] == 1).sum()),
            "marker_rows": int((subset["has_marker"] == 1).sum()),
        }
    summary["q12"]["by_size_bucket"] = size_table
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit HCA comment artifacts and negative-label bias (Q12)."
    )
    parser.add_argument("--dataset", type=Path, default=config.DATASET_PARQUET)
    parser.add_argument("--raw-dir", type=Path, default=config.DATA_RAW)
    parser.add_argument(
        "--output",
        type=Path,
        default=config.DATA_PROCESSED / "artifact_flags.parquet",
    )
    args = parser.parse_args(argv)
    summary = build_artifact_flags(
        dataset_path=args.dataset, raw_dir=args.raw_dir, output_path=args.output
    )
    print(json.dumps(summary, indent=1, ensure_ascii=False, default=lambda value: None))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
