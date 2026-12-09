"""Validation checks: near-duplicate leakage, 3.12/3.14 feature parity, eval populations.

Three independent checks are implemented here (module is importable without
``numpy``/``pandas`` so the same code can run inside the Python 3.12 parity
environment, where only the runtime requirements are installed):

1. **Near-duplicate leakage across splits.**  Every dataset row is normalised in
   two ways -- (a) whitespace/case-normalised token sequence, (b) token sequence
   with comments and docstrings stripped -- then represented as 5-token shingles.
   MinHash (64 permutations) + LSH banding (16 bands x 4 rows) finds candidate
   pairs; exact Jaccard is computed for the candidates.  We report cross-split
   pairs at Jaccard >= 0.8 / >= 0.6 for train-val / train-test / val-test (raw
   examples are printed as sha256 hashes only) and materialise per-row
   ``near_dup_flag`` / ``near_dup_flag_08`` / ``near_dup_max_cross_jaccard``.

2. **Python 3.12 vs 3.14 feature parity.**  ``analyzer.analyze_with_tree`` +
   ``ml.features.extract_features_catalog`` are computed for a deterministic
   sample of raw files in both interpreters (3.12 via ``.research/py312-venv``)
   and compared per feature, NaN-aware, tolerance 1e-9.

3. **Final eligible populations.**  ``data/processed/eval_population.parquet``
   with keys ``(part,row,source_column)``, ``split``, target ``has_ai`` and flags
   ``population_full`` / ``population_admissible`` / ``population_clean`` (plus
   ``features_nan`` and the near-duplicate flags); counts and prevalence per
   split are printed and used for the headline/supplementary recommendation.

Usage
-----
::

    python -m training.leakage_checks                 # run all three checks
    python -m training.leakage_checks --only near-dup
    python -m training.leakage_checks --parity-dump out.json --parity-keys keys.json
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import io
import json
import math
import re
import subprocess
import sys
import tokenize
from pathlib import Path
from typing import Any

from code_review_assistant.analyzer import analyze_with_tree, decode_source
from code_review_assistant.ml.features import extract_features_catalog
from code_review_assistant.ml.schema import FEATURE_NAMES, FEATURE_SCHEMA_VERSION
from training import config

csv.field_size_limit(sys.maxsize)

KEY_COLUMNS = ("part", "row", "source_column")
PART_RE = re.compile(r"HybridCodeAuthorship_part_(\d+)\.csv$")

SEED = 42
SHINGLE_SIZE = 5
N_PERM = 64
BANDS = 16
ROWS_PER_BAND = 4
assert BANDS * ROWS_PER_BAND == N_PERM
MOD = (1 << 31) - 1  # Mersenne prime; token/shingle hashes fit into 31 bits
JACCARD_THRESHOLDS = (0.8, 0.6)
NEAR_DUP_FLAG_THRESHOLD = 0.6
NATIVE_PARITY_TOLERANCE = 1e-9
PARITY_VENV = Path(".research/py312-venv/bin/python")

#: Normalisation variants documented in the report.
VARIANTS = ("ws", "code")

_WS_TOKEN_RE = re.compile(r"[A-Za-z_]\w*|\d+|[^\sA-Za-z0-9_]")
_TOKEN_HASH_CACHE: dict[str, int] = {}
_A: Any = None
_B: Any = None


# ---------------------------------------------------------------------------
# Source collection
# ---------------------------------------------------------------------------
def _iter_raw_part(raw_dir: Path, part: int):
    path = raw_dir / f"HybridCodeAuthorship_part_{part}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"raw part {part} not found: {path}")
    return path.open("r", encoding="utf-8", newline="")


def load_dataset_sources(dataset, raw_dir: Path) -> dict[tuple[int, int, str], str]:
    """Map dataset keys ``(part,row,source_column)`` to raw source text in one pass.

    ``ai`` rows use the raw ``AICode`` of their ``(part, row)``; ``human`` rows use
    the raw ``HumanCode`` of the same record (the dataset keys point at the
    representative raw record of that HumanCode, verified in prepare_features).
    """
    raw_dir = Path(raw_dir)
    ai_needed = {
        (int(row["part"]), int(row["row"]))
        for _, row in dataset[dataset["source_column"] == "ai"].iterrows()
    }
    human_needed = {
        (int(row["part"]), int(row["row"]))
        for _, row in dataset[dataset["source_column"] == "human"].iterrows()
    }
    needed = ai_needed | human_needed
    paths = sorted(
        path for path in raw_dir.glob("HybridCodeAuthorship_part_*.csv") if PART_RE.search(path.name)
    )
    if not paths:
        raise FileNotFoundError(f"no HybridCodeAuthorship_part_*.csv files under {raw_dir}")
    ai_sources: dict[tuple[int, int], str] = {}
    human_sources: dict[tuple[int, int], str] = {}
    for path in paths:
        part = int(PART_RE.search(path.name).group(1))  # type: ignore[union-attr]
        with path.open("r", encoding="utf-8", newline="") as handle:
            for row_index, raw in enumerate(csv.DictReader(handle)):
                key = (part, row_index)
                if key not in needed:
                    continue
                if key in ai_needed:
                    ai_sources[key] = raw["AICode"]
                if key in human_needed:
                    human_sources[key] = raw["HumanCode"]
    result: dict[tuple[int, int, str], str] = {}
    for record in dataset.itertuples(index=False):
        key = (int(record.part), int(record.row), str(record.source_column))
        if record.source_column == "ai":
            result[key] = ai_sources[(int(record.part), int(record.row))]
        else:
            result[key] = human_sources[(int(record.part), int(record.row))]
    return result


# ---------------------------------------------------------------------------
# Normalisation, shingles, MinHash, LSH
# ---------------------------------------------------------------------------
def _docstring_line_numbers(tree: ast.AST) -> set[int]:
    lines: set[int] = set()
    for node in ast.walk(tree):
        if not isinstance(
            node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            continue
        body = getattr(node, "body", None)
        if not body:
            continue
        first = body[0]
        if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
            value = first.value.value
            if isinstance(value, str):
                start = getattr(first.value, "lineno", None)
                end = getattr(first.value, "end_lineno", start)
                if start is not None:
                    lines.update(range(start, (end or start) + 1))
    return lines


def _code_tokens(source: str) -> list[str]:
    """Token sequence with comments and docstrings stripped (variant ``code``)."""
    doc_lines: set[int] = set()
    import warnings

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse(source, feature_version=(3, 12))
        doc_lines = _docstring_line_numbers(tree)
    except (SyntaxError, ValueError, TypeError):
        doc_lines = set()
    tokens: list[str] = []
    try:
        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            if token.type in (
                tokenize.COMMENT,
                tokenize.NL,
                tokenize.NEWLINE,
                tokenize.INDENT,
                tokenize.DEDENT,
                tokenize.ENCODING,
                tokenize.ENDMARKER,
            ):
                continue
            if token.type == tokenize.STRING and token.start[0] in doc_lines:
                continue
            tokens.append(f"{token.type}:{token.string}")
    except (tokenize.TokenError, IndentationError, SyntaxError):
        tokens = []
        for line_number, line in enumerate(source.splitlines(), start=1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            tokens.extend(_WS_TOKEN_RE.findall(stripped.lower()))
    return tokens


def variant_tokens(source: str) -> dict[str, list[str]]:
    """Both normalisation variants: whitespace/case and comment/docstring-free."""
    return {
        "ws": _WS_TOKEN_RE.findall(source.lower()),
        "code": _code_tokens(source),
    }


def _token_hash(token: str) -> int:
    value = _TOKEN_HASH_CACHE.get(token)
    if value is None:
        value = int.from_bytes(
            hashlib.blake2b(token.encode("utf-8", "surrogatepass"), digest_size=8,
                            person=b"hca-tok").digest(),
            "little",
        )
        _TOKEN_HASH_CACHE[token] = value
    return value


def shingle_hashes(tokens: list[str]) -> Any:
    """Hash the 5-token shingles of a token sequence (31-bit, sorted, unique)."""
    import numpy as np

    count = len(tokens)
    if count == 0:
        return np.empty(0, dtype=np.uint32)
    hashes = np.fromiter((_token_hash(token) for token in tokens), dtype=np.uint64, count=count)
    hashes &= np.uint64((1 << 63) - 1)
    if count < SHINGLE_SIZE:
        value = 0
        for token_hash in hashes.tolist():
            value = (value * 1_000_003 + int(token_hash)) % MOD
        return np.asarray([value], dtype=np.uint32)
    window = count - SHINGLE_SIZE + 1
    rolling = np.zeros(window, dtype=np.uint64)
    for offset in range(SHINGLE_SIZE):
        rolling = (
            rolling * np.uint64(1_000_003) + hashes[offset : offset + window]
        ) & np.uint64(0xFFFFFFFFFFFFFFFF)
    rolling = rolling % np.uint64(MOD)
    return np.unique(rolling.astype(np.uint32))


def _minhash_coefficients() -> tuple[Any, Any]:
    global _A, _B
    import numpy as np

    if _A is None:
        rng = np.random.default_rng(SEED)
        _A = rng.integers(1, MOD, size=N_PERM, dtype=np.uint64)
        _B = rng.integers(0, MOD, size=N_PERM, dtype=np.uint64)
    return _A, _B


def minhash_signature(shingles: Any) -> Any:
    """64-permutation MinHash signature of a shingle-hash array."""
    import numpy as np

    if len(shingles) == 0:
        return np.zeros(N_PERM, dtype=np.uint64)
    a, b = _minhash_coefficients()
    values = (a[:, None] * shingles[None, :].astype(np.uint64) + b[:, None]) % np.uint64(MOD)
    return values.min(axis=1).astype(np.uint64)


def lsh_candidate_pairs(signatures: Any, *, max_bucket: int = 4096) -> set[tuple[int, int]]:
    """LSH banding over MinHash signatures -> candidate doc pairs."""
    buckets: dict[tuple[int, ...], list[int]] = {}
    n_docs = signatures.shape[0]
    for doc in range(n_docs):
        for band in range(BANDS):
            start = band * ROWS_PER_BAND
            key = (band,) + tuple(int(value) for value in signatures[doc, start : start + ROWS_PER_BAND])
            buckets.setdefault(key, []).append(doc)
    pairs: set[tuple[int, int]] = set()
    largest = max((len(docs) for docs in buckets.values()), default=0)
    for docs in buckets.values():
        if len(docs) < 2:
            continue
        if len(docs) > max_bucket:
            # pathological boilerplate bucket: compare cross-split pairs only
            docs = docs[:max_bucket]
        for left in range(len(docs)):
            for right in range(left + 1, len(docs)):
                pairs.add((docs[left], docs[right]))
    return pairs, largest


def jaccard(left: Any, right: Any) -> float:
    """Jaccard similarity between two sorted unique shingle arrays."""
    import numpy as np

    if len(left) == 0 and len(right) == 0:
        return 1.0
    if len(left) == 0 or len(right) == 0:
        return 0.0
    intersection = int(np.intersect1d(left, right, assume_unique=True).size)
    union = int(len(left) + len(right) - intersection)
    return intersection / union if union else 0.0


# ---------------------------------------------------------------------------
# Near-duplicate analysis
# ---------------------------------------------------------------------------
def analyze_near_duplicates(
    dataset,
    sources: dict[tuple[int, int, str], str],
    *,
    thresholds: tuple[float, ...] = JACCARD_THRESHOLDS,
) -> dict[str, Any]:
    """Run both normalisations over the dataset, find cross-split near-dups."""
    import numpy as np

    keys = [(int(r.part), int(r.row), str(r.source_column)) for r in dataset.itertuples(index=False)]
    splits = [str(value) for value in dataset["split"]]
    doc_hashes = [hashlib.sha256(sources[key].encode("utf-8", "surrogatepass")).hexdigest()[:16] for key in keys]

    shingles: dict[str, list[Any]] = {variant: [] for variant in VARIANTS}
    signatures: dict[str, Any] = {}
    tokens_by_key = {key: variant_tokens(sources[key]) for key in keys}
    for variant in VARIANTS:
        arrays = [shingle_hashes(tokens_by_key[key][variant]) for key in keys]
        shingles[variant] = arrays
        signatures[variant] = np.stack([minhash_signature(array) for array in arrays])
    del tokens_by_key

    min_threshold = min(thresholds)
    pair_best: dict[tuple[int, int], float] = {}
    variant_stats: dict[str, Any] = {}
    candidate_counts: dict[str, int] = {}
    for variant in VARIANTS:
        candidates, largest_bucket = lsh_candidate_pairs(signatures[variant])
        candidate_counts[variant] = len(candidates)
        split_pair_counts = {threshold: {} for threshold in thresholds}
        jaccard_values: list[float] = []
        for left, right in candidates:
            if splits[left] == splits[right]:
                continue
            similarity = jaccard(shingles[variant][left], shingles[variant][right])
            if similarity < min_threshold:
                continue
            pair = (min(left, right), max(left, right))
            pair_best[pair] = max(pair_best.get(pair, 0.0), similarity)
            pair_split = tuple(sorted((splits[left], splits[right])))
            for threshold in thresholds:
                if similarity >= threshold:
                    key = f"{pair_split[0]}|{pair_split[1]}"
                    split_pair_counts[threshold][key] = split_pair_counts[threshold].get(key, 0) + 1
            jaccard_values.append(similarity)
        variant_stats[variant] = {
            "candidate_pairs": len(candidates),
            "largest_bucket": largest_bucket,
            "cross_split_pairs_ge_thresholds": {
                str(threshold): split_pair_counts[threshold] for threshold in thresholds
            },
            "n_pairs_ge_min_threshold": len(jaccard_values),
            "max_jaccard": max(jaccard_values) if jaccard_values else 0.0,
        }

    # combined flags per row (any variant)
    max_per_row = np.zeros(len(keys), dtype=np.float64)
    for (left, right), similarity in pair_best.items():
        max_per_row[left] = max(max_per_row[left], similarity)
        max_per_row[right] = max(max_per_row[right], similarity)
    flag06 = (max_per_row >= NEAR_DUP_FLAG_THRESHOLD).astype(int)
    flag08 = (max_per_row >= 0.8).astype(int)
    cross_split_pairs = {
        str(threshold): {
            f"{a}|{b}": int(
                sum(
                    1
                    for pair, similarity in pair_best.items()
                    if similarity >= threshold
                    and {splits[pair[0]], splits[pair[1]]} == {a, b}
                )
            )
            for a in config.SPLIT_NAMES
            for b in config.SPLIT_NAMES
            if a < b
        }
        for threshold in thresholds
    }
    # row-level exposure, per split pair and direction
    split_pair_rows: dict[str, Any] = {}
    for left_name, right_name in (("train", "val"), ("train", "test"), ("val", "test")):
        for threshold in thresholds:
            left_rows: set[int] = set()
            right_rows: set[int] = set()
            for (left, right), similarity in pair_best.items():
                if similarity < threshold:
                    continue
                if {splits[left], splits[right]} != {left_name, right_name}:
                    continue
                if splits[left] == left_name:
                    left_rows.add(left)
                    right_rows.add(right)
                else:
                    left_rows.add(right)
                    right_rows.add(left)
            split_pair_rows[f"{left_name}|{right_name}"] = {
                **split_pair_rows.get(f"{left_name}|{right_name}", {}),
                f">={threshold}": {
                    "rows_left": len(left_rows),
                    "rows_right": len(right_rows),
                    "pairs": int(
                        sum(
                            1
                            for (left, right), similarity in pair_best.items()
                            if similarity >= threshold
                            and {splits[left], splits[right]} == {left_name, right_name}
                        )
                    ),
                },
            }
    row_exposure = {}
    for name in config.SPLIT_NAMES:
        row_exposure[name] = {
            "rows_total": int(sum(1 for split in splits if split == name)),
            "rows_with_any_cross_split_near_dup": int(
                sum(1 for index, split in enumerate(splits) if split == name and flag06[index])
            ),
            "rows_with_any_cross_split_near_dup_08": int(
                sum(1 for index, split in enumerate(splits) if split == name and flag08[index])
            ),
        }
    examples = []
    for (left, right), similarity in sorted(pair_best.items(), key=lambda item: -item[1])[:10]:
        examples.append(
            {
                "similarity": round(float(similarity), 4),
                "split_pair": f"{splits[left]}|{splits[right]}",
                "doc_hash_left": doc_hashes[left],
                "doc_hash_right": doc_hashes[right],
            }
        )
    return {
        "n_rows": len(keys),
        "variants": {
            "ws": "lowercase + whitespace/comment-agnostic token sequence",
            "code": "token sequence with COMMENT tokens and docstrings removed",
        },
        "minhash_permutations": N_PERM,
        "lsh_bands": BANDS,
        "lsh_rows_per_band": ROWS_PER_BAND,
        "shingle_size": SHINGLE_SIZE,
        "candidate_pairs": candidate_counts,
        "variant_stats": variant_stats,
        "combined_cross_split_pairs": cross_split_pairs,
        "rows_with_cross_split_near_dup": int(flag06.sum()),
        "rows_with_cross_split_near_dup_08": int(flag08.sum()),
        "row_exposure_by_split": row_exposure,
        "split_pair_row_rows": split_pair_rows,
        "examples_top_pairs": examples,
        "flags": {
            "near_dup_flag": flag06,
            "near_dup_flag_08": flag08,
            "near_dup_max_cross_jaccard": max_per_row,
            "keys": keys,
        },
    }


# ---------------------------------------------------------------------------
# Feature parity (3.12 vs 3.14)
# ---------------------------------------------------------------------------
def select_parity_keys(dataset, limit: int = 64) -> list[list[int | str]]:
    """Deterministic evenly-spread sample of dataset keys (mix of ai/human)."""
    keys = sorted(
        (int(r.part), int(r.row), str(r.source_column)) for r in dataset.itertuples(index=False)
    )
    if len(keys) <= limit:
        return [[part, row, column] for part, row, column in keys]
    indices = sorted({round(index * (len(keys) - 1) / (limit - 1)) for index in range(limit)})
    return [[keys[index][0], keys[index][1], keys[index][2]] for index in indices]


def parity_dump(raw_dir: Path, keys: list[list[Any]], output_path: Path) -> None:
    """Compute 60 catalog features for ``keys`` and write them as JSON (3.12/3.14)."""
    raw_dir = Path(raw_dir)
    needed_by_part: dict[int, dict[int, str]] = {}
    rows: list[dict[str, Any]] = []
    wanted: dict[tuple[int, int], list[tuple[str, int]]] = {}
    for index, (part, row, source_column) in enumerate(keys):
        wanted.setdefault((int(part), int(row)), []).append((str(source_column), index))
    parts = sorted({part for part, _ in wanted})
    for part in parts:
        handle = _iter_raw_part(raw_dir, part)
        with handle:
            reader = csv.DictReader(handle)
            for row_index, raw in enumerate(reader):
                entries = wanted.get((part, row_index))
                if not entries:
                    continue
                for source_column, index in entries:
                    text = raw["AICode"] if source_column == "ai" else raw["HumanCode"]
                    content = text.encode("utf-8", "surrogatepass")
                    entry: dict[str, Any] = {
                        "key": [part, row_index, source_column],
                        "error": None,
                    }
                    try:
                        import warnings

                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            report, tree = analyze_with_tree(content)
                            source = decode_source(content)
                            catalog = extract_features_catalog(source, tree, report)
                        entry["values"] = [float(catalog[name]) for name in FEATURE_NAMES]
                    except Exception as exc:  # noqa: BLE001 - parity must record failures
                        entry["error"] = f"{type(exc).__name__}: {exc}"[:300]
                        entry["values"] = [None] * len(FEATURE_NAMES)
                    rows.append(entry)
    rows.sort(key=lambda item: item["key"])
    payload = {
        "python_version": sys.version.split()[0],
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_names": list(FEATURE_NAMES),
        "rows": rows,
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"[parity] dumped {len(rows)} rows to {output_path} ({sys.version.split()[0]})", flush=True)


def compare_parity(
    dump_a: dict[str, Any],
    dump_b: dict[str, Any],
    *,
    tolerance: float = NATIVE_PARITY_TOLERANCE,
) -> dict[str, Any]:
    """NaN-aware per-feature comparison of two parity dumps."""
    names = dump_a.get("feature_names") or dump_b.get("feature_names")
    rows_a = {(tuple(row["key"])): row for row in dump_a.get("rows", [])}
    rows_b = {(tuple(row["key"])): row for row in dump_b.get("rows", [])}
    only_a = sorted(set(rows_a) - set(rows_b))
    only_b = sorted(set(rows_b) - set(rows_a))
    feature_mismatches: dict[str, int] = {name: 0 for name in names}
    feature_max_diff: dict[str, float] = {name: 0.0 for name in names}
    feature_compared: dict[str, int] = {name: 0 for name in names}
    mismatch_details: list[dict[str, Any]] = []
    row_error_mismatches: list[dict[str, Any]] = []
    compared_rows = 0
    for key in sorted(set(rows_a) & set(rows_b)):
        row_a, row_b = rows_a[key], rows_b[key]
        compared_rows += 1
        if row_a.get("error") or row_b.get("error"):
            error_a = row_a.get("error")
            error_b = row_b.get("error")
            if error_a != error_b:
                row_error_mismatches.append(
                    {"key": list(key), "python_a_error": error_a, "python_b_error": error_b}
                )
            continue
        for index, name in enumerate(names):
            value_a = row_a["values"][index]
            value_b = row_b["values"][index]
            feature_compared[name] += 1
            if value_a is None or value_b is None:
                feature_mismatches[name] += 1
                mismatch_details.append(
                    {"key": list(key), "feature": name, "a": value_a, "b": value_b}
                )
                continue
            both_nan = math.isnan(value_a) and math.isnan(value_b)
            if both_nan:
                continue
            if math.isnan(value_a) != math.isnan(value_b):
                feature_mismatches[name] += 1
                mismatch_details.append(
                    {"key": list(key), "feature": name, "a": value_a, "b": value_b}
                )
                continue
            diff = abs(value_a - value_b)
            feature_max_diff[name] = max(feature_max_diff[name], diff)
            if diff > tolerance:
                feature_mismatches[name] += 1
                if len(mismatch_details) < 200:
                    mismatch_details.append(
                        {"key": list(key), "feature": name, "a": value_a, "b": value_b, "diff": diff}
                    )
    total_mismatches = int(sum(feature_mismatches.values())) + len(row_error_mismatches)
    return {
        "python_a": dump_a.get("python_version"),
        "python_b": dump_b.get("python_version"),
        "tolerance": tolerance,
        "rows_compared": compared_rows,
        "rows_only_a": [list(key) for key in only_a],
        "rows_only_b": [list(key) for key in only_b],
        "features_compared": len(names),
        "features_with_mismatch": {
            name: count for name, count in feature_mismatches.items() if count
        },
        "mismatch_count": total_mismatches,
        "row_error_mismatches": row_error_mismatches,
        "max_abs_diff_per_feature": {
            name: diff for name, diff in feature_max_diff.items() if diff > 0
        },
        "max_abs_diff": max(feature_max_diff.values(), default=0.0),
        "mismatch_details_sample": mismatch_details[:20],
        "ok": total_mismatches == 0 and not only_a and not only_b,
    }


def run_parity_check(
    dataset,
    raw_dir: Path,
    *,
    limit: int = 64,
    py312_python: Path = PARITY_VENV,
    output_dir: Path = config.EXPERIMENTS,
) -> dict[str, Any]:
    """Compute features in the current interpreter and in the 3.12 venv; compare."""
    py312_python = Path(py312_python)
    if not py312_python.is_file():
        return {"status": "OPEN", "reason": f"python 3.12 interpreter not found: {py312_python}"}
    keys = select_parity_keys(dataset, limit=limit)
    # Always include the rows that failed feature extraction (NaN policy parity).
    failures_path = config.DATA_PROCESSED / "features_summary.json"
    if failures_path.is_file():
        try:
            failures = json.loads(failures_path.read_text(encoding="utf-8")).get("failures", [])
        except (OSError, json.JSONDecodeError):
            failures = []
        known = {tuple(key) for key in keys}
        for failure in failures:
            key = [int(failure["part"]), int(failure["row"]), str(failure["source_column"])]
            if tuple(key) not in known:
                keys.append(key)
                known.add(tuple(key))
    work_dir = Path(output_dir) / "parity"
    work_dir.mkdir(parents=True, exist_ok=True)
    keys_path = work_dir / "parity_keys.json"
    keys_path.write_text(json.dumps(keys), encoding="utf-8")
    dump_314 = work_dir / "features_py314.json"
    dump_312 = work_dir / "features_py312.json"
    parity_dump(raw_dir, keys, dump_314)
    root = Path(__file__).resolve().parents[1]
    env = dict(**__import__("os").environ)
    env["PYTHONPATH"] = str(root) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    command = [
        str(py312_python),
        "-m",
        "training.leakage_checks",
        "--parity-dump",
        str(dump_312),
        "--parity-keys",
        str(keys_path),
    ]
    completed = subprocess.run(command, cwd=root, env=env, capture_output=True, text=True)
    if completed.returncode != 0:
        return {
            "status": "OPEN",
            "reason": "python 3.12 parity dump failed",
            "returncode": completed.returncode,
            "stdout": completed.stdout[-1000:],
            "stderr": completed.stderr[-2000:],
        }
    result = compare_parity(
        json.loads(dump_314.read_text(encoding="utf-8")),
        json.loads(dump_312.read_text(encoding="utf-8")),
    )
    result["status"] = "ok" if result["ok"] else "mismatch"
    result["command"] = " ".join(command)
    return result


# ---------------------------------------------------------------------------
# Final evaluation populations
# ---------------------------------------------------------------------------
def _prevalence(frame) -> dict[str, Any]:
    positive = int(frame["has_ai"].sum())
    return {
        "n": int(len(frame)),
        "n_pos": positive,
        "n_neg": int(len(frame) - positive),
        "pos_rate": float(positive / len(frame)) if len(frame) else None,
    }


def build_eval_population(
    *,
    dataset_path: Path = config.DATASET_PARQUET,
    flags_path: Path = config.DATA_PROCESSED / "artifact_flags.parquet",
    features_path: Path = config.DATA_PROCESSED / "features_v2.parquet",
    near_dup_result: dict[str, Any] | None = None,
    output_path: Path = config.DATA_PROCESSED / "eval_population.parquet",
) -> dict[str, Any]:
    import numpy as np
    import pandas as pd

    dataset = pd.read_parquet(dataset_path)
    flags = pd.read_parquet(flags_path)
    features = pd.read_parquet(features_path)
    merge_keys = list(KEY_COLUMNS)
    flags_small = flags[merge_keys + ["generation_skip_suspect", "is_negative"]].copy()
    feature_nan = (
        features[merge_keys + list(FEATURE_NAMES)]
        .set_index(merge_keys)
        .isna()
        .all(axis=1)
        .rename("features_nan")
        .reset_index()
    )
    frame = dataset[merge_keys + ["split", "has_ai", "admissible_100k", "admissible_30k",
                                  "size_ok_100k", "size_ok_30k", "py312_ok", "sig_lines_ok",
                                  "ModelId", "size_bytes"]].copy()
    frame = frame.merge(flags_small, on=merge_keys, how="left", validate="one_to_one")
    frame = frame.merge(feature_nan, on=merge_keys, how="left", validate="one_to_one")
    frame["generation_skip_suspect"] = frame["generation_skip_suspect"].fillna(0).astype(int)
    frame["is_negative"] = frame["is_negative"].fillna(0).astype(int)
    frame["features_nan"] = frame["features_nan"].fillna(False).astype(int)
    frame["population_full"] = 1
    frame["population_admissible"] = frame["admissible_100k"].astype(int)
    frame["population_clean"] = (
        (frame["population_admissible"] == 1) & (frame["generation_skip_suspect"] == 0)
    ).astype(int)
    frame["population_clean_available"] = (
        (frame["population_clean"] == 1) & (frame["features_nan"] == 0)
    ).astype(int)
    if near_dup_result is not None:
        flag_keys = [tuple(key) for key in near_dup_result["flags"]["keys"]]
        mapping = {
            key: index for index, key in enumerate(flag_keys)
        }
        max_values = near_dup_result["flags"]["near_dup_max_cross_jaccard"]
        frame["near_dup_flag"] = [
            int(near_dup_result["flags"]["near_dup_flag"][mapping[(int(r.part), int(r.row), str(r.source_column))]])
            for r in frame.itertuples(index=False)
        ]
        frame["near_dup_flag_08"] = [
            int(near_dup_result["flags"]["near_dup_flag_08"][mapping[(int(r.part), int(r.row), str(r.source_column))]])
            for r in frame.itertuples(index=False)
        ]
        frame["near_dup_max_cross_jaccard"] = [
            float(max_values[mapping[(int(r.part), int(r.row), str(r.source_column))]])
            for r in frame.itertuples(index=False)
        ]
    else:
        frame["near_dup_flag"] = 0
        frame["near_dup_flag_08"] = 0
        frame["near_dup_max_cross_jaccard"] = 0.0
    columns = merge_keys + [
        "split",
        "has_ai",
        "ModelId",
        "size_bytes",
        "population_full",
        "population_admissible",
        "population_clean",
        "population_clean_available",
        "features_nan",
        "generation_skip_suspect",
        "near_dup_flag",
        "near_dup_flag_08",
        "near_dup_max_cross_jaccard",
        "admissible_100k",
        "admissible_30k",
    ]
    output = frame[columns].copy()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_parquet(output_path, index=False)
    stats: dict[str, Any] = {}
    for population in (
        "population_full",
        "population_admissible",
        "population_clean",
        "population_clean_available",
    ):
        subset = output[output[population] == 1]
        stats[population] = {
            "overall": _prevalence(subset),
            "by_split": {
                split: _prevalence(subset[subset["split"] == split])
                for split in config.SPLIT_NAMES
            },
            "features_nan_rows": int(subset["features_nan"].sum()),
            "near_dup_rows": int(subset["near_dup_flag"].sum()),
            "near_dup_rows_08": int(subset["near_dup_flag_08"].sum()),
            "generation_skip_suspect_rows": int(subset["generation_skip_suspect"].sum()),
        }
    inadmissible_by_split = {
        split: int(
            (
                (output["split"] == split)
                & (output["population_admissible"] == 0)
            ).sum()
        )
        for split in config.SPLIT_NAMES
    }
    nan_by_split = {
        split: int(((output["split"] == split) & (output["features_nan"] == 1)).sum())
        for split in config.SPLIT_NAMES
    }
    return {
        "artifact": str(output_path),
        "artifact_bytes": output_path.stat().st_size,
        "rows": int(len(output)),
        "columns": columns,
        "populations": stats,
        "inadmissible_rows_by_split": inadmissible_by_split,
        "features_nan_rows_by_split": nan_by_split,
        "near_dup_rows_total": int(output["near_dup_flag"].sum()),
        "recommendation": {
            "headline": "population_clean_available",
            "headline_reason": (
                "admissible (Python 3.12, <=100 KiB, >=10 significant lines), "
                "generation_skip_suspect excluded, analysable (no all-NaN feature row)"
            ),
            "supplementary": "population_full",
        },
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "tolist"):
        return [_jsonable(item) for item in value.tolist()]
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=("near-dup", "populations", "parity"), default=None)
    parser.add_argument("--parity-dump", type=Path, default=None)
    parser.add_argument("--parity-keys", type=Path, default=None)
    parser.add_argument("--parity-limit", type=int, default=64)
    parser.add_argument("--py312-python", type=Path, default=PARITY_VENV)
    parser.add_argument("--dataset", type=Path, default=config.DATASET_PARQUET)
    parser.add_argument("--raw-dir", type=Path, default=config.DATA_RAW)
    parser.add_argument("--output-dir", type=Path, default=config.DATA_PROCESSED)
    parser.add_argument("--report-dir", type=Path, default=config.ROOT / ".research")
    args = parser.parse_args(argv)
    if args.parity_dump:
        if not args.parity_keys:
            parser.error("--parity-dump requires --parity-keys")
        keys = json.loads(Path(args.parity_keys).read_text(encoding="utf-8"))
        parity_dump(Path(args.raw_dir), keys, args.parity_dump)
        return 0

    import pandas as pd

    dataset = pd.read_parquet(args.dataset)
    near_dup_result = None
    if args.only in (None, "near-dup"):
        sources = load_dataset_sources(dataset, args.raw_dir)
        near_dup_result = analyze_near_duplicates(dataset, sources)
        summary_path = Path(args.report_dir) / "near_dup_summary.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        serializable = {
            key: value for key, value in near_dup_result.items() if key != "flags"
        }
        summary_path.write_text(
            json.dumps(_jsonable(serializable), indent=1, ensure_ascii=False), encoding="utf-8"
        )
        print(
            f"[near-dup] rows={near_dup_result['n_rows']} "
            f"cross-split pairs >=0.6: {near_dup_result['combined_cross_split_pairs']['0.6']}; "
            f">=0.8: {near_dup_result['combined_cross_split_pairs']['0.8']}",
            flush=True,
        )
    if args.only in (None, "populations"):
        population = build_eval_population(
            dataset_path=args.dataset,
            near_dup_result=near_dup_result,
            output_path=Path(args.output_dir) / "eval_population.parquet",
        )
        (Path(args.report_dir) / "eval_population_summary.json").write_text(
            json.dumps(_jsonable(population), indent=1, ensure_ascii=False), encoding="utf-8"
        )
        print(json.dumps(_jsonable(population["populations"]), indent=1)[:4000], flush=True)
    if args.only in (None, "parity"):
        parity = run_parity_check(
            dataset,
            args.raw_dir,
            limit=args.parity_limit,
            py312_python=args.py312_python,
            output_dir=Path(args.report_dir),
        )
        (Path(args.report_dir) / "parity_summary.json").write_text(
            json.dumps(_jsonable(parity), indent=1, ensure_ascii=False), encoding="utf-8"
        )
        print(json.dumps(_jsonable(parity), indent=1)[:3000], flush=True)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
