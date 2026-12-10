"""Shared deterministic feature extractor for the Hurdle Model (schema v2).

The extractor is used both offline (dataset builder / training) and online
(worker on user code). It is pure and stdlib-only apart from the analyzer data
classes: no model, no sklearn, no dataset labels, no network, no subprocess,
and it never re-parses the AST, re-runs Ruff or re-runs Radon. Inputs:

* ``source`` -- already decoded and newline-normalised text (``analyzer.decode_source``);
* ``tree``   -- the AST built by ``analyzer.analyze_with_tree`` for exactly this
  source, or ``None`` when the analyzer reported a syntax/compile error;
* ``report`` -- the matching ``analyzer.Report`` (Radon metrics and Ruff findings).

Two entry points:

* :func:`extract_features` -- production vector of 43 features in the exact
  ``schema.FEATURE_NAMES`` order;
* :func:`extract_features_catalog` -- 60-column ablation catalog (43 + 17 extras,
  see ``schema.ABLATION_FEATURE_NAMES``). Extras are for offline experiments only.

Missing values (see ``ml.schema``): ``float("nan")`` means "cannot be computed"
(syntax/compile error, missing analyzer metrics, tokenizer failure); ``0.0``
means "well defined but empty" (empty code, no functions/comments, zero
denominator). Structural counters keep "empty" distinguishable from "unknown".

``count_significant_lines`` is the shared offline/online definition of "line with
code": it counts physical lines on which at least one non-comment, non-layout
token starts. It does not use the dataset ``Triviality`` labels.
"""

from __future__ import annotations

import ast
import hashlib
import io
import keyword
import math
import re
import statistics
import tokenize
from dataclasses import dataclass

from ..analyzer import FUNCTIONS, Report
from .schema import CATALOG_FEATURE_NAMES, FEATURE_NAMES

# ---------------------------------------------------------------------------
# Token-like constants
# ---------------------------------------------------------------------------
#: Tokens that do not make a line "code": comments, layout and ENDMARKER.
_NON_CODE_TOKEN_TYPES = frozenset(
    {
        tokenize.COMMENT,
        tokenize.NL,
        tokenize.NEWLINE,
        tokenize.INDENT,
        tokenize.DEDENT,
        tokenize.ENDMARKER,
        tokenize.ENCODING,
    }
)

_DUNDER_RE = re.compile(r"^__.*__$")
_SNAKE_RE = re.compile(r"^[a-z_][a-z0-9_]*$")

_LOOP_NODES = (ast.For, ast.AsyncFor, ast.While)
_COMPREHENSION_NODES = (
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
)
_TRY_NODES = (ast.Try, getattr(ast, "TryStar", ast.Try))

# ---------------------------------------------------------------------------
# Deterministic lexical heuristics (variant A of .research/features_v2.md).
# They replace the reference project's learned text-vs-code classifier, spaCy
# POS tagging and tree-sitter comment parsing. No new dependencies.
# ---------------------------------------------------------------------------
_KEYWORD_START_RE = re.compile(
    r"^\s*(?:def|class|return|yield|if|elif|else|for|while|with|try|except|"
    r"finally|raise|assert|import|from|del|global|nonlocal|pass|break|"
    r"continue|async|await|lambda|match|case)\b"
)
_DECORATOR_RE = re.compile(r"^\s*@")
_ASSIGN_RE = re.compile(
    r"^\s*[A-Za-z_][\w.]*(?:\s*,\s*[A-Za-z_][\w.]*)*\s*"
    r"(?:=|\+=|-=|\*=|/=|//=|%=|\*\*=|&=|\|=|\^=|:=|->)\s*\S"
)
_CALL_RE = re.compile(r"[A-Za-z_][\w.]*\([^()]*\)\s*:?\s*$")
_OPERATOR_RE = re.compile(
    r"==|!=|:=|->|::|\+=|-=|\*=|/=|<=|>=|\*\*|//|<<|>>|\bin\b|\bis\b"
)
_CODE_PUNCT = set("=(){}[];<>")
_COMMENT_CODE_MARKER_RE = re.compile(
    r"==|!=|:=|->|::|\+=|-=|\*=|/=|\*\*|//|\b(?:is|in|not)\b\s*[=]?"
)

#: spaCy-free English verb approximation for short code comments.
_AUX_WORDS = frozenset(
    """is are was were be been being am has have had do does did will would
    could should may might must shall can cannot can't don't doesn't isn't
    aren't wasn't weren't haven't hasn't hadn't won't wouldn't couldn't
    shouldn't mustn't""".split()
)
_COMMON_VERBS = frozenset(
    """add adds added adding allow allows allowed allowing call calls called
    calling check checks checked checking compute computes computed computing
    configure configures configured configuring convert converts converted
    create creates created creating define defines defined defining delete
    deletes deleted deleting detect detects detected detecting enable enables
    enabled enabling ensure ensures ensured ensuring evaluate evaluates
    evaluated evaluating execute executes executed executing extract extracts
    extracted extracting fetch fetches fetched fetching filter filters
    filtered filtering find finds found finding generate generates generated
    generating get gets got getting give gives gave given giving handle
    handles handled handling initialize initializes initialized initializing
    insert inserts inserted inserting iterate iterates iterated iterating
    load loads loaded loading make makes made making map maps mapped mapping
    merge merges merged merging open opens opened opening parse parses parsed
    parsing pass passes passed passing perform performs performed performing
    print prints printed printing process processes processed processing
    provide provides provided providing read reads reading remove removes
    removed removing render renders rendered rendering replace replaces
    replaced replacing require requires required requiring reset resets
    reset resetting resolve resolves resolved resolving return returns
    returned returning run runs ran running save saves saved saving send
    sends sent sending set sets setting skip skips skipped skipping sort
    sorts sorted sorting split splits splitting start starts started starting
    stop stops stopped stopping store stores stored storing strip strips
    stripped stripping sum sums summed summing take takes took taken taking
    update updates updated updating use uses used using validate validates
    validated validating verify verifies verified verifying wrap wraps
    wrapped wrapping write writes wrote written writing""".split()
)
_VERB_SUFFIXES = ("ing", "ed")
_STOPWORDS = frozenset(
    """the a an and or but if then else of to in on at for with from by as is
    are was were be been being this that these those it its their there here
    we you they he she i not no nor so than too very can will would should
    could may might must have has had do does did done also only just such
    when where which who whom whose what how why all any both each few more
    most other some own same into over under again further once about above
    below between during before after while because until unless while""".split()
)
_ALPHA_SPLIT_RE = re.compile(r"[^A-Za-z]+")
_WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

_GUARD_CALLS = frozenset(
    {"isinstance", "issubclass", "hasattr", "getattr", "len", "type", "callable"}
)


# ---------------------------------------------------------------------------
# Small numeric helpers (population statistics are part of the schema contract:
# std uses ddof=0, so n<2 -> 0.0 and an empty population -> 0.0).
# ---------------------------------------------------------------------------
def _nan() -> float:
    return float("nan")


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _std(values: list[float]) -> float:
    # statistics.pstdev == population std (ddof=0), matching the the v1
    # prototype exactly; guarded so an empty/one-element population is 0.0.
    if len(values) < 2:
        return 0.0
    return statistics.pstdev(values)


def _max(values: list[float]) -> float:
    return max(values) if values else 0.0


def _entropy_bits(counter: dict[str, int]) -> float:
    total = sum(counter.values())
    if total <= 0:
        return 0.0
    entropy = 0.0
    for count in counter.values():
        probability = count / total
        entropy -= probability * math.log2(probability)
    return entropy


def _norm_entropy(bits: float, item_count: int) -> float:
    """Entropy normalised to [0, 1] by log2(n); n < 2 -> 0.0."""
    if item_count < 2:
        return 0.0
    return bits / math.log2(item_count)


def _cosine(left: list[float], right: list[float]) -> float:
    numerator = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return numerator / (left_norm * right_norm)


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------
def _loc(source: str) -> int:
    """Physical line count: ``\\n`` + last line without trailing newline."""
    if not source:
        return 0
    return source.count("\n") + (0 if source.endswith("\n") else 1)


def _physical_lines(source: str) -> list[str]:
    if not source:
        return []
    lines = source.split("\n")
    if source.endswith("\n"):
        lines = lines[:-1]
    return lines


def _line_stats(source: str) -> dict[str, float]:
    lines = _physical_lines(source)
    non_blank = [len(line) for line in lines if line.strip()]
    loc = len(lines)
    return {
        "loc": float(loc),
        "blank_line_ratio": (
            sum(1 for line in lines if not line.strip()) / loc if loc else 0.0
        ),
        "mean_line_length": _mean([float(value) for value in non_blank]),
        "std_line_length": _std([float(value) for value in non_blank]),
        "max_line_length": float(max(non_blank, default=0)),
    }


def _is_code_like_line(line: str) -> bool:
    """Deterministic lexical text-vs-code line heuristic."""
    stripped = line.strip()
    if not stripped:
        return False
    if stripped.startswith("#"):
        return _is_code_like_comment(stripped.lstrip("#").strip())
    if _KEYWORD_START_RE.match(stripped):
        return True
    if _DECORATOR_RE.match(stripped):
        return True
    if _ASSIGN_RE.match(stripped):
        return True
    if _CALL_RE.search(stripped):
        return True
    if _OPERATOR_RE.search(stripped):
        return True
    punctuation = sum(1 for char in stripped if char in _CODE_PUNCT)
    return punctuation >= 2 and punctuation / max(len(stripped), 1) >= 0.20


def _is_code_like_comment(text: str) -> bool:
    """Deterministic lexical code-like-vs-text-like comment heuristic."""
    stripped = text.strip()
    if not stripped:
        return False
    if _COMMENT_CODE_MARKER_RE.search(stripped):
        return True
    if _KEYWORD_START_RE.match(stripped):
        return True
    if _ASSIGN_RE.match(stripped):
        return True
    if _CALL_RE.search(stripped):
        return True
    punctuation = sum(1 for char in stripped if char in "=(){}[]<>;")
    return punctuation >= 2


def _verb_like(word: str) -> bool:
    lowered = word.lower()
    if lowered in _AUX_WORDS or lowered in _COMMON_VERBS:
        return True
    return lowered.endswith(_VERB_SUFFIXES) and len(lowered) > 3


def _alpha_words(text: str) -> list[str]:
    return [word for word in _ALPHA_SPLIT_RE.split(text) if word]


def _comment_words(text: str) -> list[str]:
    return [
        word.lower()
        for word in _WORD_RE.findall(text)
        if len(word) >= 3 and word.lower() not in _STOPWORDS
    ]


# ---------------------------------------------------------------------------
# Tokenizer scan (one pass shared by v1 token features, comment features and
# count_significant_lines-like statistics)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _Comment:
    text: str
    line: int
    full_line: bool


@dataclass(frozen=True)
class _TokenScan:
    significant: dict[str, int]  # significant token string -> count
    names: dict[str, int]  # lowercased non-keyword NAME tokens
    comment_lines: frozenset[int]
    comments: tuple[_Comment, ...]


def _scan_tokens(source: str) -> _TokenScan | None:
    """Tokenize the source once; None when the tokenizer rejects it."""
    lines = source.split("\n")
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return None
    significant: dict[str, int] = {}
    names: dict[str, int] = {}
    comment_lines: set[int] = set()
    comments: list[_Comment] = []
    for token in tokens:
        if token.type == tokenize.COMMENT:
            row = token.start[0]
            before = lines[row - 1][: token.start[1]] if row - 1 < len(lines) else ""
            comments.append(
                _Comment(
                    text=token.string[1:].strip(),
                    line=row,
                    full_line=before.strip() == "",
                )
            )
            comment_lines.add(row)
            continue
        if token.type in _NON_CODE_TOKEN_TYPES:
            continue
        significant[token.string] = significant.get(token.string, 0) + 1
        if token.type == tokenize.NAME and not keyword.iskeyword(token.string):
            lowered = token.string.lower()
            names[lowered] = names.get(lowered, 0) + 1
    return _TokenScan(
        significant=significant,
        names=names,
        comment_lines=frozenset(comment_lines),
        comments=tuple(comments),
    )


# ---------------------------------------------------------------------------
# AST scan (one main walk + one subtree walk per function)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _AstScan:
    features: dict[str, float]
    identifier_entropy_bits: float
    identifier_entropy_norm: float


def _all_args(arguments: ast.arguments) -> list[ast.arg]:
    result = [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs]
    if arguments.vararg is not None:
        result.append(arguments.vararg)
    if arguments.kwarg is not None:
        result.append(arguments.kwarg)
    return result


def _has_docstring(node: ast.AST) -> bool:
    body = getattr(node, "body", None)
    if not body:
        return False
    first = body[0]
    return (
        isinstance(first, ast.Expr)
        and isinstance(first.value, ast.Constant)
        and isinstance(first.value.value, str)
    )


def _count_name(
    name: str,
    counts: dict[str, int],
    lengths: list[float],
    name_counter: dict[str, int],
) -> None:
    if _DUNDER_RE.match(name):
        return  # __init__ and friends are meta-noise for naming statistics
    lengths.append(float(len(name)))
    name_counter[name] = name_counter.get(name, 0) + 1
    if _SNAKE_RE.match(name):
        counts["snake"] += 1
    elif name[0].islower() and any(char.isupper() for char in name) and "_" not in name:
        counts["camel"] += 1
    else:
        counts["other_names"] += 1  # PascalCase classes, ALL_CAPS, mixed forms


def _call_name(node: ast.Call) -> str:
    function = node.func
    if isinstance(function, ast.Name):
        return function.id
    if isinstance(function, ast.Attribute):
        return function.attr
    return ""


def _is_defensive_test(test: ast.expr) -> bool:
    """Heuristic: is an ``if`` test a defensive guard?"""
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        return isinstance(test.operand, (ast.Name, ast.Attribute, ast.Call))
    if isinstance(test, (ast.Name, ast.Attribute)):
        return True  # truthiness guards: `if items:`, `if self.value:`
    if isinstance(test, ast.BoolOp):
        return any(_is_defensive_test(value) for value in test.values)
    if isinstance(test, ast.Compare):
        for comparator in [test.left, *test.comparators]:
            if isinstance(comparator, ast.Constant) and (
                comparator.value is None
                or comparator.value in (0, 0.0, "", False, True)
            ):
                return True
            if isinstance(comparator, ast.UnaryOp) and isinstance(
                comparator.op, ast.USub
            ):
                return True
        if any(
            isinstance(operation, (ast.Is, ast.IsNot, ast.In, ast.NotIn))
            for operation in test.ops
        ):
            return True
        if any(
            isinstance(comparator, ast.Call) and _call_name(comparator) in _GUARD_CALLS
            for comparator in test.comparators
        ):
            return True
    if isinstance(test, ast.Call) and _call_name(test) in _GUARD_CALLS:
        return True
    return False


def _scan_ast(tree: ast.Module, report: Report) -> _AstScan:
    """Single pre-order walk plus per-function subtree scans (O(n) total)."""
    nodes: list[ast.AST] = []
    type_names: list[str] = []
    depth_sum = 0
    max_depth = 0
    stack: list[tuple[ast.AST, int]] = [(tree, 0)]
    while stack:
        node, depth = stack.pop()
        nodes.append(node)
        type_names.append(type(node).__name__)
        depth_sum += depth
        max_depth = max(max_depth, depth)
        stack.extend(
            reversed(
                [(child, depth + 1) for child in ast.iter_child_nodes(node)]
            )
        )
    node_count = max(len(nodes), 1)

    counts: dict[str, int] = {
        "class": 0,
        "import": 0,
        "if": 0,
        "loop": 0,
        "comprehension": 0,
        "try": 0,
        "call": 0,
        "docstring": 0,
        "functions": 0,
        "annotated_params": 0,
        "param_sites": 0,
        "annotated_returns": 0,
        "methods": 0,
        "snake": 0,
        "camel": 0,
        "other_names": 0,
    }
    identifier_lengths: list[float] = []
    name_counter: dict[str, int] = {}
    defensive_ifs = 0
    if_total = 0
    asserts = 0

    for node in nodes:
        if isinstance(node, ast.ClassDef):
            counts["class"] += 1
            if _has_docstring(node):
                counts["docstring"] += 1
            counts["methods"] += sum(
                1 for child in node.body if isinstance(child, FUNCTIONS)
            )
            _count_name(node.name, counts, identifier_lengths, name_counter)
        elif isinstance(node, FUNCTIONS):
            counts["functions"] += 1
            if _has_docstring(node):
                counts["docstring"] += 1
            arguments = _all_args(node.args)
            counts["param_sites"] += len(arguments)
            counts["annotated_params"] += sum(
                1 for argument in arguments if argument.annotation is not None
            )
            if node.returns is not None:
                counts["annotated_returns"] += 1
            # Name before arguments: matches the v2 prototype's counter
            # insertion order (float entropy sums are then bit-identical).
            _count_name(node.name, counts, identifier_lengths, name_counter)
            for argument in arguments:
                _count_name(
                    argument.arg, counts, identifier_lengths, name_counter
                )
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            counts["import"] += 1
        elif isinstance(node, ast.If):
            counts["if"] += 1
            if_total += 1
            if _is_defensive_test(node.test):
                defensive_ifs += 1
        elif isinstance(node, _LOOP_NODES):
            counts["loop"] += 1
        elif isinstance(node, _COMPREHENSION_NODES):
            counts["comprehension"] += 1
        elif isinstance(node, _TRY_NODES):
            counts["try"] += 1
        elif isinstance(node, ast.Call):
            counts["call"] += 1
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            _count_name(node.id, counts, identifier_lengths, name_counter)
        elif isinstance(node, ast.Assert):
            asserts += 1

    # ---- AST node-type bigrams (pre-order sequence) -----------------------
    bigram_counter: dict[str, int] = {}
    for left, right in zip(type_names, type_names[1:]):
        key = f"{left}>{right}"
        bigram_counter[key] = bigram_counter.get(key, 0) + 1
    n_bigrams = max(len(type_names) - 1, 0)
    bigram_bits = _entropy_bits(bigram_counter)
    unique_bigrams = len(bigram_counter)

    # ---- per-function structural shapes and style profiles ----------------
    functions = [node for node in nodes if isinstance(node, FUNCTIONS)]
    report_by_line = {item.line: item for item in (report.functions or [])}
    shape_counter: dict[str, int] = {}
    profiles: list[list[float]] = []
    for function in functions:
        fingerprint_parts: list[str] = []
        calls = ifs = loops = returns = 0
        function_stack: list[ast.AST] = list(
            reversed(list(ast.iter_child_nodes(function)))
        )
        while function_stack:
            node = function_stack.pop()
            fingerprint_parts.append(type(node).__name__)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                # Nested definitions have their own shape/style; do not merge.
                continue
            if isinstance(node, ast.Call):
                calls += 1
            elif isinstance(node, ast.If):
                ifs += 1
            elif isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
                loops += 1
            elif isinstance(node, ast.Return):
                returns += 1
            function_stack.extend(reversed(list(ast.iter_child_nodes(node))))
        signature = "|".join(fingerprint_parts).encode("utf-8")
        digest = hashlib.sha1(signature).hexdigest()
        shape_counter[digest] = shape_counter.get(digest, 0) + 1

        metrics = report_by_line.get(function.lineno)
        if metrics is not None:
            length = float(metrics.length)
            complexity = float(metrics.complexity)
        else:
            first_line = min(
                [function.lineno, *(d.lineno for d in function.decorator_list)]
            )
            length = float(function.end_lineno - first_line + 1)
            complexity = 1.0
        profiles.append(
            [
                math.log1p(length),
                math.log1p(complexity),
                math.log1p(calls),
                math.log1p(ifs),
                math.log1p(loops),
                math.log1p(returns),
            ]
        )

    function_count = len(functions)
    if function_count == 0:
        shape_repetition = 0.0
        shape_entropy_norm = 0.0
    elif function_count == 1:
        shape_repetition = 0.0
        shape_entropy_norm = 0.0
    else:
        shape_repetition = 1.0 - len(shape_counter) / function_count
        shape_entropy_norm = _norm_entropy(
            _entropy_bits(shape_counter), len(shape_counter)
        )

    if not profiles:
        style_homogeneity = 0.0
    elif len(profiles) == 1:
        style_homogeneity = 1.0
    else:
        dimensions = len(profiles[0])
        centroid = [
            sum(profile[dimension] for profile in profiles) / len(profiles)
            for dimension in range(dimensions)
        ]
        style_homogeneity = sum(
            _cosine(profile, centroid) for profile in profiles
        ) / len(profiles)

    denominator = max(node_count, 1)
    naming_total = counts["snake"] + counts["camel"] + counts["other_names"]
    functions_total = counts["functions"]
    docstring_sites = functions_total + counts["class"]
    hint_sites = counts["param_sites"] + functions_total

    identifier_bits = _entropy_bits(name_counter)
    identifier_total = sum(name_counter.values())

    return _AstScan(
        features={
            "class_count": float(counts["class"]),
            "import_count": float(counts["import"]),
            "class_methods_ratio": (
                counts["methods"] / functions_total if functions_total else 0.0
            ),
            "max_ast_depth": float(max_depth),
            "mean_ast_depth": depth_sum / denominator,
            "if_frequency": counts["if"] / denominator,
            "loop_frequency": counts["loop"] / denominator,
            "comprehension_frequency": counts["comprehension"] / denominator,
            "try_frequency": counts["try"] / denominator,
            "call_frequency": counts["call"] / denominator,
            "docstring_ratio": (
                counts["docstring"] / docstring_sites if docstring_sites else 0.0
            ),
            "type_hint_ratio": (
                (counts["annotated_params"] + counts["annotated_returns"])
                / hint_sites
                if hint_sites
                else 0.0
            ),
            "snake_case_ratio": (
                counts["snake"] / naming_total if naming_total else 0.0
            ),
            "camel_case_ratio": (
                counts["camel"] / naming_total if naming_total else 0.0
            ),
            "mean_identifier_length": _mean(identifier_lengths),
            "std_identifier_length": _std(identifier_lengths),
            # v2 ablation/new structural features
            "ast_bigram_entropy_norm": _norm_entropy(bigram_bits, unique_bigrams),
            "ast_ngram_repetition": (
                1.0 - unique_bigrams / n_bigrams if n_bigrams else 0.0
            ),
            "ast_shape_repetition": shape_repetition,
            "ast_shape_entropy_norm": shape_entropy_norm,
            "function_style_homogeneity": style_homogeneity,
            "defensive_check_frequency": (
                defensive_ifs + asserts
            )
            / denominator,
            "guard_if_ratio": defensive_ifs / if_total if if_total else 0.0,
        },
        identifier_entropy_bits=identifier_bits,
        identifier_entropy_norm=_norm_entropy(identifier_bits, identifier_total),
    )


# ---------------------------------------------------------------------------
# v1 report-derived aggregates (never re-run Ruff/Radon)
# ---------------------------------------------------------------------------
def _report_features(source: str, report: Report) -> dict[str, float]:
    functions = report.functions
    functions_known = functions is not None
    metrics = functions or []
    loc = float(_loc(source))

    complexities = [float(item.complexity) for item in metrics]
    lengths = [float(item.length) for item in metrics]
    nestings = [float(item.nesting) for item in metrics]

    features: dict[str, float] = {
        "maintainability_index": (
            float(report.maintainability)
            if report.maintainability is not None
            else _nan()
        ),
        "style_violations_ratio": (
            100.0 * len(report.findings) / max(loc, 1.0)
            if report.syntax_ok
            else _nan()
        ),
        "function_count": float(len(metrics)) if functions_known else _nan(),
    }
    for prefix, values in (
        ("complexity", complexities),
        ("function_length", lengths),
        ("nesting", nestings),
    ):
        if functions_known:
            features[f"mean_{prefix}"] = _mean(values)
            features[f"max_{prefix}"] = _max(values)
            features[f"std_{prefix}"] = _std(values)
        else:
            features[f"mean_{prefix}"] = _nan()
            features[f"max_{prefix}"] = _nan()
            features[f"std_{prefix}"] = _nan()
    return features


# ---------------------------------------------------------------------------
# Token-derived v1 features
# ---------------------------------------------------------------------------
def _token_features(
    scan: _TokenScan | None, loc: float
) -> dict[str, float]:
    if scan is None:
        return {
            "token_count": _nan(),
            "token_diversity": _nan(),
            "comment_ratio": _nan(),
        }
    count = sum(scan.significant.values())
    unique = len(scan.significant)
    return {
        "token_count": float(count),
        "token_diversity": (unique / count) if count else 0.0,
        "comment_ratio": len(scan.comment_lines) / loc if loc else 0.0,
    }


def _entropy_features(scan: _TokenScan | None) -> dict[str, float]:
    if scan is None:
        return {
            "token_entropy_bits": _nan(),
            "token_entropy_norm": _nan(),
        }
    count = sum(scan.significant.values())
    bits = _entropy_bits(scan.significant)
    return {
        "token_entropy_bits": bits,
        "token_entropy_norm": _norm_entropy(bits, count),
    }


# ---------------------------------------------------------------------------
# SemEval-inspired deterministic block + comment lexical features
# ---------------------------------------------------------------------------
def _semeval_features(
    scan: _TokenScan | None, loc: float, non_blank_lines: int
) -> dict[str, float]:
    total_lines = max(non_blank_lines, 1)
    if scan is None:
        return {
            "semeval_comment_ratio": _nan(),
            "verb_ratio_comments": _nan(),
            "comments_code_like_ratio_to_total": _nan(),
            "comments_text_like_ratio_to_total": _nan(),
            "comments_code_like_ratio_comments": _nan(),
            "comments_text_like_ratio_comments": _nan(),
        }
    comments_content = [comment.text for comment in scan.comments if comment.text]
    full_line_comments = sum(
        1 for comment in scan.comments if comment.full_line and comment.text
    )
    features: dict[str, float] = {
        "semeval_comment_ratio": full_line_comments / max(loc, 1.0),
    }
    comment_words = [
        word for text in comments_content for word in _alpha_words(text)
    ]
    features["verb_ratio_comments"] = (
        sum(1 for word in comment_words if _verb_like(word)) / len(comment_words)
        if comment_words
        else 0.0
    )
    if comments_content:
        code_like = sum(
            1 for text in comments_content if _is_code_like_comment(text)
        )
        text_like = len(comments_content) - code_like
        features["comments_code_like_ratio_to_total"] = code_like / total_lines
        features["comments_text_like_ratio_to_total"] = text_like / total_lines
        features["comments_code_like_ratio_comments"] = code_like / len(
            comments_content
        )
        features["comments_text_like_ratio_comments"] = text_like / len(
            comments_content
        )
    else:
        features["comments_code_like_ratio_to_total"] = 0.0
        features["comments_text_like_ratio_to_total"] = 0.0
        features["comments_code_like_ratio_comments"] = 0.0
        features["comments_text_like_ratio_comments"] = 0.0
    return features


def _text_like_ratio(source: str) -> float:
    lines = [line for line in _physical_lines(source) if line.strip()]
    total = max(len(lines), 1)
    text_like = sum(1 for line in lines if not _is_code_like_line(line))
    return text_like / total


def _comment_overlap_features(
    scan: _TokenScan | None,
) -> dict[str, float]:
    if scan is None:
        return {
            "comment_code_overlap_ratio": _nan(),
            "redundant_comment_ratio": _nan(),
        }
    comments_content = [comment.text for comment in scan.comments if comment.text]
    code_names = set(scan.names)
    comment_words = [
        word for text in comments_content for word in _alpha_words(text)
    ]
    if comment_words:
        overlap = sum(1 for word in comment_words if word in code_names)
        overlap_ratio = overlap / len(comment_words)
    else:
        overlap_ratio = 0.0
    if comments_content:
        redundant = 0
        for text in comments_content:
            words = _comment_words(text)
            if not words:
                continue
            hits = sum(1 for word in words if word in code_names)
            if hits / len(words) >= 0.5:
                redundant += 1
        redundant_ratio = redundant / len(comments_content)
    else:
        redundant_ratio = 0.0
    return {
        "comment_code_overlap_ratio": overlap_ratio,
        "redundant_comment_ratio": redundant_ratio,
    }


def _bucket_features(source: str, loc: float) -> dict[str, float]:
    """SemEval-style size buckets (ablation only); reference thresholds 20/70."""
    if not source.strip():
        return {"bucket_small": 0.0, "bucket_medium": 0.0, "bucket_large": 0.0}
    return {
        "bucket_small": 1.0 if loc < 20 else 0.0,
        "bucket_medium": 1.0 if 20 <= loc <= 70 else 0.0,
        "bucket_large": 1.0 if loc > 70 else 0.0,
    }


#: AST-derived columns that are NaN when the analyzer could not build a tree.
_AST_FEATURE_NAMES = (
    "mean_identifier_length",
    "std_identifier_length",
    "snake_case_ratio",
    "camel_case_ratio",
    "docstring_ratio",
    "type_hint_ratio",
    "class_count",
    "import_count",
    "class_methods_ratio",
    "max_ast_depth",
    "mean_ast_depth",
    "if_frequency",
    "loop_frequency",
    "comprehension_frequency",
    "try_frequency",
    "call_frequency",
    "ast_bigram_entropy_norm",
    "ast_ngram_repetition",
    "ast_shape_repetition",
    "ast_shape_entropy_norm",
    "function_style_homogeneity",
    "defensive_check_frequency",
    "guard_if_ratio",
    "identifier_entropy_bits",
    "identifier_entropy_norm",
)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def extract_features_catalog(
    source: str, tree: ast.Module | None, report: Report
) -> dict[str, float]:
    """Compute all 60 catalog features (43 production + 17 ablation extras).

    Preconditions: ``source`` is decoded/normalised text; ``tree`` is the AST
    from ``analyzer.analyze_with_tree(source_bytes)`` (None when
    ``report.syntax_ok is False``); ``report`` is that analyzer's ``Report``.
    Deterministic and side-effect free; uncomputable features are NaN.
    """
    features: dict[str, float] = {}
    features.update(_report_features(source, report))
    features.update(_line_stats(source))
    loc = features["loc"]
    non_blank_lines = sum(
        1 for line in _physical_lines(source) if line.strip()
    )

    scan = _scan_tokens(source)
    features.update(_token_features(scan, loc))
    features.update(_entropy_features(scan))
    features.update(_semeval_features(scan, loc, non_blank_lines))
    features.update(_comment_overlap_features(scan))
    features["text_like_ratio"] = _text_like_ratio(source)

    functions_known = report.functions is not None
    features["functions_per_line"] = (
        features["function_count"] / max(loc, 1.0) if functions_known else _nan()
    )

    if tree is None:
        for name in _AST_FEATURE_NAMES:
            features[name] = _nan()
    else:
        ast_scan = _scan_ast(tree, report)
        features.update(ast_scan.features)
        features["identifier_entropy_bits"] = ast_scan.identifier_entropy_bits
        features["identifier_entropy_norm"] = ast_scan.identifier_entropy_norm

    features.update(_bucket_features(source, loc))

    ordered = {name: float(features[name]) for name in CATALOG_FEATURE_NAMES}
    assert len(ordered) == len(CATALOG_FEATURE_NAMES), "duplicate catalog name"
    return ordered


def extract_features(
    source: str, tree: ast.Module | None, report: Report
) -> dict[str, float]:
    """Production v2 feature vector: 43 names in ``schema.FEATURE_NAMES`` order."""
    catalog = extract_features_catalog(source, tree, report)
    return {name: catalog[name] for name in FEATURE_NAMES}


# ---------------------------------------------------------------------------
# Shared "enough code" counter (offline/online identical definition)
# ---------------------------------------------------------------------------
def count_significant_lines(source: str) -> int:
    """Count physical lines that start with at least one code token.

    A line is significant when a token that is not a comment/layout token
    (COMMENT, NL, NEWLINE, INDENT, DEDENT, ENDMARKER, ENCODING) starts on it.
    Multiline strings count only their first physical line (the STRING token
    start); docstring body lines are therefore not significant by themselves.
    Comment-only and blank lines never count.

    If ``tokenize`` rejects the source (e.g. unterminated brackets), a
    deterministic line-based fallback is used: non-empty lines that do not
    start with ``#``. The fallback is only an approximation and is documented
    as such; offline and online callers pass the same decoded text, so the
    result is identical in both paths.
    """
    if not source:
        return 0
    try:
        tokens = tokenize.generate_tokens(io.StringIO(source).readline)
        return len(
            {
                token.start[0]
                for token in tokens
                if token.type not in _NON_CODE_TOKEN_TYPES
            }
        )
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return sum(
            1
            for line in _physical_lines(source)
            if line.strip() and not line.lstrip().startswith("#")
        )
