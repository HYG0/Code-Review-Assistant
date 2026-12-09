"""Feature schema v2 shared by the offline dataset builder, training and worker.

This module is the single source of truth for feature names, order, version and
missing-value semantics. It is stdlib-only and has no dependency on the analyzer,
so training scripts and the worker can import it independently.

Schema v2 (``hca-file-features-v2``) = 43 features:

* 37 v1 features (``.research/features.md`` section 7.2, unchanged order);
* 3 SemEval-inspired features (deterministic lexical approximation of
  SemEvalTask13-SubtaskA comment/text features);
* 3 new features from the v2 research (identifier entropy, function style
  homogeneity, comment/code lexical overlap).

The extractor also computes a 60-column ablation catalog
(``CATALOG_FEATURE_NAMES`` = recommended 43 + ``ABLATION_FEATURE_NAMES`` 17).
Only the 43 recommended columns are part of the production vector; extras are
used exclusively for offline ablations and must not be persisted as part of the
production dataset/model contract.

Missing-value policy (identical for every column, all ``float64``):

* ``float("nan")``  -- a feature cannot be computed. Deterministic triggers:
  syntax/compile error (``report.syntax_ok is False`` => ``tree is None``),
  missing analyzer metrics (``report.functions is None``), tokenizer failure
  (``tokenize.TokenError`` / ``IndentationError`` / ``SyntaxError``).
* ``0.0``           -- the feature is well defined but the population is empty:
  empty code, a valid file without functions/classes/comments/identifiers, or a
  ratio whose denominator is zero. Counters (``function_count``, ``loc``,
  ``token_count``, ``class_count`` ...) keep "empty" distinguishable from
  "unknown" because NaN is reserved for "unknown".
* JSON transport: NaN must be converted to ``null`` at the serialization
  boundary (``json.dumps`` would otherwise emit the invalid JSON token ``NaN``);
  the internal representation is always ``float``/NaN.

``MIN_SIGNIFICANT_LINES`` and ``MAX_FILE_BYTES`` mirror the service limits and are
used by consumers to decide whether a file has enough code for ML inference and
whether it fits the online upload limit. They are not features.
"""

from __future__ import annotations

import hashlib

FEATURE_SCHEMA_VERSION = "hca-file-features-v2"

# ---------------------------------------------------------------------------
# v1 block: 37 features, order fixed by .research/features.md section 7.2.
# ---------------------------------------------------------------------------
_V1_FEATURE_NAMES = (
    "maintainability_index",
    "style_violations_ratio",
    "function_count",
    "mean_complexity",
    "max_complexity",
    "std_complexity",
    "mean_function_length",
    "max_function_length",
    "std_function_length",
    "mean_nesting",
    "max_nesting",
    "std_nesting",
    "loc",
    "blank_line_ratio",
    "mean_line_length",
    "std_line_length",
    "max_line_length",
    "token_count",
    "token_diversity",
    "comment_ratio",
    "mean_identifier_length",
    "std_identifier_length",
    "snake_case_ratio",
    "camel_case_ratio",
    "docstring_ratio",
    "type_hint_ratio",
    "class_count",
    "import_count",
    "functions_per_line",
    "class_methods_ratio",
    "max_ast_depth",
    "mean_ast_depth",
    "if_frequency",
    "loop_frequency",
    "comprehension_frequency",
    "try_frequency",
    "call_frequency",
)

# ---------------------------------------------------------------------------
# SemEval-inspired block: deterministic Python-only approximations.
# ---------------------------------------------------------------------------
_SEMEVAL_FEATURE_NAMES = (
    "verb_ratio_comments",
    "comments_code_like_ratio_to_total",
    "comments_text_like_ratio_to_total",
)

# ---------------------------------------------------------------------------
# Additional features selected during experimentation.
# ---------------------------------------------------------------------------
_NEW_FEATURE_NAMES = (
    "identifier_entropy_norm",
    "function_style_homogeneity",
    "comment_code_overlap_ratio",
)

#: Production feature vector: exactly these 43 names, in this order.
FEATURE_NAMES: tuple[str, ...] = (
    _V1_FEATURE_NAMES + _SEMEVAL_FEATURE_NAMES + _NEW_FEATURE_NAMES
)

#: 17 extra columns computed only for offline ablation experiments.
ABLATION_FEATURE_NAMES: tuple[str, ...] = (
    "semeval_comment_ratio",
    "text_like_ratio",
    "token_entropy_bits",
    "token_entropy_norm",
    "identifier_entropy_bits",
    "ast_bigram_entropy_norm",
    "ast_ngram_repetition",
    "ast_shape_repetition",
    "ast_shape_entropy_norm",
    "redundant_comment_ratio",
    "defensive_check_frequency",
    "guard_if_ratio",
    "comments_code_like_ratio_comments",
    "comments_text_like_ratio_comments",
    "bucket_small",
    "bucket_medium",
    "bucket_large",
)

#: Full 60-column catalog: recommended vector + ablation extras.
CATALOG_FEATURE_NAMES: tuple[str, ...] = FEATURE_NAMES + ABLATION_FEATURE_NAMES

#: Name -> position in the production vector (43).
FEATURE_INDEX: dict[str, int] = {
    name: index for index, name in enumerate(FEATURE_NAMES)
}

#: Name -> position in the ablation catalog (60).
CATALOG_FEATURE_INDEX: dict[str, int] = {
    name: index for index, name in enumerate(CATALOG_FEATURE_NAMES)
}

#: All features are float64 (Python ``float``); counters are floats too.
FEATURE_DTYPE = "float64"

#: Dtype mapping for the ablation catalog (handy for parquet/pandas builders).
FEATURE_DTYPES: dict[str, str] = {
    name: FEATURE_DTYPE for name in CATALOG_FEATURE_NAMES
}

#: Files with fewer significant code lines are considered too short for ML.
MIN_SIGNIFICANT_LINES = 10

#: Online upload limit (must match code_review_assistant.service.MAX_FILE_BYTES).
MAX_FILE_BYTES = 100 * 1024


def schema_hash() -> str:
    """Stable sha256 over the schema version and the ordered production names.

    Format: ``sha256(f"{FEATURE_SCHEMA_VERSION}\\n" + "\\n".join(FEATURE_NAMES))``
    (UTF-8, hex digest). Store it next to models/datasets and verify on load so a
    silently reordered or re-versioned schema cannot be used with stale weights.
    """
    payload = FEATURE_SCHEMA_VERSION + "\n" + "\n".join(FEATURE_NAMES)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
