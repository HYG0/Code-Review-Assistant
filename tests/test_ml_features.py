"""Tests for the shared ML feature extractor (Feature Schema v2) and the
``analyzer.analyze_with_tree`` contract.

Run: ``python -m unittest discover -s tests -v`` from the project root.
"""

from __future__ import annotations

import ast
import math
import unittest
from pathlib import Path
from unittest.mock import patch

from code_review_assistant import analyzer
from code_review_assistant.analyzer import (
    InvalidSource,
    analyze,
    analyze_with_tree,
    decode_source,
)
from code_review_assistant.ml import schema
from code_review_assistant.ml.features import (
    count_significant_lines,
    extract_features,
    extract_features_catalog,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_LAB = PROJECT_ROOT / "examples" / "lab.py"

# ---------------------------------------------------------------------------
# Frozen contract: exact production feature order (schema v2).
# ---------------------------------------------------------------------------
EXPECTED_FEATURE_NAMES = (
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
    "verb_ratio_comments",
    "comments_code_like_ratio_to_total",
    "comments_text_like_ratio_to_total",
    "identifier_entropy_norm",
    "function_style_homogeneity",
    "comment_code_overlap_ratio",
)

SIMPLE_SOURCE = "def add(a, b):\n    return a + b\n"

RICH_SOURCE = (
    '"""Module docstring."""\n'
    "\nimport os\n\n\n"
    "class Greeter:\n"
    '    """Greet people."""\n\n'
    "    def greet(self, name: str) -> str:\n"
    '        """Return a greeting for name."""\n'
    "        # Build the greeting text\n"
    "        if not name:\n"
    '            return "hello"\n'
    '        return f"hello {name}"\n\n\n'
    "def process(values):\n"
    "    total = 0\n"
    "    for value in values:\n"
    "        if value is None:\n"
    "            continue\n"
    "        total += value\n"
    "    try:\n"
    "        return total / len(values)\n"
    "    except ZeroDivisionError:\n"
    "        return 0\n"
)


def _extract(source: str) -> tuple[dict[str, float], analyzer.Report, object]:
    content = source.encode("utf-8")
    report, tree = analyze_with_tree(content)
    features = extract_features(decode_source(content), tree, report)
    return features, report, tree


def _extract_catalog(source: str) -> dict[str, float]:
    content = source.encode("utf-8")
    report, tree = analyze_with_tree(content)
    return extract_features_catalog(decode_source(content), tree, report)


def _assert_float(testcase: unittest.TestCase, expected: float, actual: float) -> None:
    if math.isnan(expected):
        testcase.assertTrue(math.isnan(actual), f"expected NaN, got {actual!r}")
    else:
        testcase.assertAlmostEqual(actual, expected, places=12)


def _assert_features(
    testcase: unittest.TestCase,
    actual: dict[str, float],
    expected: dict[str, float],
) -> None:
    testcase.assertEqual(list(actual), list(expected))
    for name, value in expected.items():
        _assert_float(testcase, value, actual[name])


class TestSchema(unittest.TestCase):
    def test_version_and_limits(self) -> None:
        self.assertEqual(schema.FEATURE_SCHEMA_VERSION, "hca-file-features-v2")
        self.assertEqual(schema.MIN_SIGNIFICANT_LINES, 10)
        self.assertEqual(schema.MAX_FILE_BYTES, 100 * 1024)

    def test_feature_names_exact(self) -> None:
        self.assertIsInstance(schema.FEATURE_NAMES, tuple)
        self.assertEqual(schema.FEATURE_NAMES, EXPECTED_FEATURE_NAMES)
        self.assertEqual(len(schema.FEATURE_NAMES), 43)
        self.assertEqual(len(set(schema.FEATURE_NAMES)), 43)

    def test_ablation_and_catalog(self) -> None:
        self.assertEqual(len(schema.ABLATION_FEATURE_NAMES), 17)
        self.assertEqual(len(set(schema.ABLATION_FEATURE_NAMES)), 17)
        self.assertFalse(
            set(schema.FEATURE_NAMES) & set(schema.ABLATION_FEATURE_NAMES)
        )
        self.assertEqual(
            schema.CATALOG_FEATURE_NAMES,
            schema.FEATURE_NAMES + schema.ABLATION_FEATURE_NAMES,
        )
        self.assertEqual(len(schema.CATALOG_FEATURE_NAMES), 60)

    def test_dtypes_and_indexes(self) -> None:
        self.assertEqual(schema.FEATURE_DTYPE, "float64")
        self.assertEqual(
            set(schema.FEATURE_DTYPES),
            set(schema.CATALOG_FEATURE_NAMES),
        )
        self.assertEqual(
            schema.FEATURE_INDEX,
            {
                name: index
                for index, name in enumerate(schema.FEATURE_NAMES)
            },
        )
        self.assertEqual(len(schema.CATALOG_FEATURE_INDEX), 60)

    def test_schema_hash_is_stable(self) -> None:
        self.assertEqual(
            schema.schema_hash(),
            "a240d1a19c2b6b8d5152249593187718f9c56f2797f52fc660bc73bbec760f7b",
        )
        self.assertEqual(schema.schema_hash(), schema.schema_hash())


class TestAnalyzerContract(unittest.TestCase):
    def test_valid_source_returns_report_and_tree(self) -> None:
        content = EXAMPLES_LAB.read_bytes()
        report, tree = analyze_with_tree(content)
        self.assertIsInstance(tree, ast.Module)
        self.assertTrue(report.syntax_ok)
        self.assertIsNotNone(report.functions)
        self.assertIsNotNone(report.maintainability)
        self.assertEqual(report, analyze(content))

    def test_syntax_error_returns_none_tree(self) -> None:
        content = b"def broken(:\n"
        report, tree = analyze_with_tree(content)
        self.assertIsNone(tree)
        self.assertFalse(report.syntax_ok)
        self.assertIsNone(report.functions)
        self.assertIsNone(report.maintainability)
        self.assertEqual([finding.code for finding in report.findings], ["SYNTAX"])
        self.assertEqual(report, analyze(content))

    def test_invalid_source_raises_input_error(self) -> None:
        with self.assertRaises(InvalidSource):
            analyze_with_tree(b"\x80\x81 not utf-8")
        with self.assertRaises(InvalidSource):
            analyze(b"\x80\x81 not utf-8")

    def test_no_extra_ast_parse_in_refactor(self) -> None:
        """analyze_with_tree must not add an ast.parse compared with analyze.

        The analyzer already parses twice internally (its own ast.parse plus
        Radon's mi_visit internal parse); the refactor must not change the count.
        """
        content = EXAMPLES_LAB.read_bytes()
        real_parse = ast.parse
        calls: list[int] = []

        def counting_parse(*args, **kwargs):
            calls.append(1)
            return real_parse(*args, **kwargs)

        with patch("ast.parse", side_effect=counting_parse):
            report = analyze(content)
        analyze_calls = len(calls)
        calls.clear()
        with patch("ast.parse", side_effect=counting_parse):
            report_with_tree, tree = analyze_with_tree(content)
        analyze_with_tree_calls = len(calls)
        self.assertIsNotNone(tree)
        self.assertEqual(report, report_with_tree)
        self.assertEqual(analyze_calls, analyze_with_tree_calls)
        self.assertEqual(analyze_calls, 2)  # analyzer + Radon mi_visit


class TestReferenceValues(unittest.TestCase):
    def test_lab_py_golden_vector(self) -> None:
        features, report, tree = _extract(EXAMPLES_LAB.read_text())
        self.assertTrue(report.syntax_ok)
        _assert_features(
            self,
            features,
            {
                "maintainability_index": 59.3,
                "style_violations_ratio": 4.166666666666667,
                "function_count": 3.0,
                "mean_complexity": 2.0,
                "max_complexity": 3.0,
                "std_complexity": 0.816496580927726,
                "mean_function_length": 5.333333333333333,
                "max_function_length": 6.0,
                "std_function_length": 0.9428090415820634,
                "mean_nesting": 1.0,
                "max_nesting": 2.0,
                "std_nesting": 0.816496580927726,
                "loc": 24.0,
                "blank_line_ratio": 0.25,
                "mean_line_length": 22.666666666666668,
                "std_line_length": 7.26483157256779,
                "max_line_length": 36.0,
                "token_count": 97.0,
                "token_diversity": 0.41237113402061853,
                "comment_ratio": 0.0,
                "mean_identifier_length": 6.090909090909091,
                "std_identifier_length": 2.391444806902892,
                "snake_case_ratio": 0.9090909090909091,
                "camel_case_ratio": 0.0,
                "docstring_ratio": 0.0,
                "type_hint_ratio": 0.0,
                "class_count": 0.0,
                "import_count": 0.0,
                "functions_per_line": 0.125,
                "class_methods_ratio": 0.0,
                "max_ast_depth": 6.0,
                "mean_ast_depth": 3.6634615384615383,
                "if_frequency": 0.028846153846153848,
                "loop_frequency": 0.009615384615384616,
                "comprehension_frequency": 0.0,
                "try_frequency": 0.0,
                "call_frequency": 0.0673076923076923,
                "verb_ratio_comments": 0.0,
                "comments_code_like_ratio_to_total": 0.0,
                "comments_text_like_ratio_to_total": 0.0,
                "identifier_entropy_norm": 0.8948855177025865,
                "function_style_homogeneity": 0.926913541832589,
                "comment_code_overlap_ratio": 0.0,
            },
        )

    def test_simple_synthetic_golden(self) -> None:
        features, report, _tree = _extract(SIMPLE_SOURCE)
        self.assertTrue(report.syntax_ok)
        expected = {
            "maintainability_index": 88.6,
            "style_violations_ratio": 0.0,
            "function_count": 1.0,
            "mean_complexity": 1.0,
            "mean_function_length": 2.0,
            "mean_nesting": 0.0,
            "loc": 2.0,
            "token_count": 12.0,
            "token_diversity": 0.8333333333333334,
            "mean_identifier_length": 1.6666666666666667,
            "std_identifier_length": 0.9428090415820634,
            "snake_case_ratio": 1.0,
            "functions_per_line": 0.5,
            "max_ast_depth": 5.0,
            "identifier_entropy_norm": 1.0,
            "function_style_homogeneity": 1.0,
            "comment_code_overlap_ratio": 0.0,
        }
        for name, value in expected.items():
            _assert_float(self, value, features[name])

    def test_rich_synthetic_semantic_features(self) -> None:
        features, report, _tree = _extract(RICH_SOURCE)
        self.assertEqual([item.name for item in report.functions], ["greet", "process"])
        expected = {
            "function_count": 2.0,
            "class_count": 1.0,
            "import_count": 1.0,
            "class_methods_ratio": 0.5,
            "docstring_ratio": 0.6666666666666666,
            "type_hint_ratio": 0.4,
            "snake_case_ratio": 0.8888888888888888,
            "comment_ratio": 0.038461538461538464,
            "verb_ratio_comments": 0.25,
            "comments_code_like_ratio_to_total": 0.0,
            "comments_text_like_ratio_to_total": 0.05,
            "comment_code_overlap_ratio": 0.0,
            "max_nesting": 2.0,
            "try_frequency": 0.013888888888888888,
            "identifier_entropy_norm": 0.929896694047616,
            "function_style_homogeneity": 0.9866835394101621,
        }
        for name, value in expected.items():
            _assert_float(self, value, features[name])

    def test_catalog_contains_recommended_vector(self) -> None:
        catalog = _extract_catalog(EXAMPLES_LAB.read_text())
        self.assertEqual(list(catalog), list(schema.CATALOG_FEATURE_NAMES))
        content = EXAMPLES_LAB.read_bytes()
        report, tree = analyze_with_tree(content)
        recommended = extract_features(decode_source(content), tree, report)
        for name in schema.FEATURE_NAMES:
            _assert_float(self, recommended[name], catalog[name])
        self.assertAlmostEqual(catalog["bucket_small"], 0.0, places=12)
        self.assertAlmostEqual(catalog["bucket_medium"], 1.0, places=12)
        self.assertAlmostEqual(catalog["semeval_comment_ratio"], 0.0, places=12)


class TestMissingValues(unittest.TestCase):
    def test_empty_code_all_features_are_finite(self) -> None:
        features, report, tree = _extract("")
        self.assertTrue(report.syntax_ok)
        self.assertIsInstance(tree, ast.Module)
        self.assertFalse(any(math.isnan(value) for value in features.values()))
        self.assertEqual(features["maintainability_index"], 100.0)
        self.assertEqual(features["loc"], 0.0)
        self.assertEqual(features["function_count"], 0.0)
        self.assertEqual(features["token_count"], 0.0)
        self.assertEqual(features["blank_line_ratio"], 0.0)

    def test_whitespace_only_code_all_finite(self) -> None:
        features, _report, _tree = _extract("\n\n\n")
        self.assertFalse(any(math.isnan(value) for value in features.values()))
        self.assertEqual(features["loc"], 3.0)
        self.assertEqual(features["blank_line_ratio"], 1.0)

    def test_no_functions_or_classes_all_finite(self) -> None:
        features, _report, _tree = _extract("import os\n\nY = 2\n")
        self.assertFalse(any(math.isnan(value) for value in features.values()))
        self.assertEqual(features["function_count"], 0.0)
        self.assertEqual(features["class_count"], 0.0)
        self.assertEqual(features["functions_per_line"], 0.0)
        self.assertEqual(features["class_methods_ratio"], 0.0)
        self.assertEqual(features["class_count"] + features["import_count"], 1.0)

    def test_syntax_error_nan_rules(self) -> None:
        features, report, tree = _extract("def broken(:\n")
        self.assertFalse(report.syntax_ok)
        self.assertIsNone(tree)
        # report aggregates are unknown
        for name in (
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
            "functions_per_line",
        ):
            self.assertTrue(math.isnan(features[name]), name)
        # AST-derived features are unknown
        for name in (
            "class_count",
            "import_count",
            "max_ast_depth",
            "docstring_ratio",
            "identifier_entropy_norm",
            "function_style_homogeneity",
            "comment_code_overlap_ratio",
        ):
            self.assertTrue(math.isnan(features[name]), name)
        # tokenizer rejects this source -> token features are unknown
        self.assertTrue(math.isnan(features["token_count"]))
        self.assertTrue(math.isnan(features["comment_ratio"]))
        # text-only features stay computable
        self.assertEqual(features["loc"], 1.0)
        self.assertEqual(features["blank_line_ratio"], 0.0)
        self.assertAlmostEqual(features["mean_line_length"], 12.0, places=12)

    def test_tokenize_failure_nan_rules(self) -> None:
        features, report, tree = _extract("x = (1\n")
        self.assertFalse(report.syntax_ok)
        self.assertIsNone(tree)
        self.assertTrue(math.isnan(features["token_count"]))
        self.assertTrue(math.isnan(features["token_diversity"]))
        self.assertTrue(math.isnan(features["comment_ratio"]))
        self.assertEqual(features["loc"], 1.0)

    def test_compile_error_with_tokenizable_source(self) -> None:
        # `return 5` parses but fails compile(): tree is None, tokenizer works.
        features, report, tree = _extract("return 5\n")
        self.assertFalse(report.syntax_ok)
        self.assertIsNone(tree)
        self.assertEqual(features["token_count"], 2.0)
        self.assertEqual(features["comment_ratio"], 0.0)
        self.assertEqual(features["verb_ratio_comments"], 0.0)
        self.assertEqual(features["comments_text_like_ratio_to_total"], 0.0)
        self.assertEqual(features["comment_code_overlap_ratio"], 0.0)
        self.assertTrue(math.isnan(features["class_count"]))
        self.assertTrue(math.isnan(features["identifier_entropy_norm"]))

    def test_tree_none_with_valid_report_nan_only_for_ast_block(self) -> None:
        content = b"def add(a, b):\n    return a + b\n"
        report, tree = analyze_with_tree(content)
        self.assertIsNotNone(tree)
        features = extract_features(decode_source(content), None, report)
        self.assertTrue(math.isnan(features["class_count"]))
        self.assertTrue(math.isnan(features["identifier_entropy_norm"]))
        self.assertEqual(features["function_count"], 1.0)
        self.assertEqual(features["token_count"], 12.0)
        self.assertFalse(math.isnan(features["maintainability_index"]))


class TestDeterminism(unittest.TestCase):
    def test_same_input_same_output(self) -> None:
        source = RICH_SOURCE
        first, _report, _tree = _extract(source)
        second, _report2, _tree2 = _extract(source)
        self.assertEqual(list(first), list(second))
        for name in first:
            _assert_float(self, first[name], second[name])

    def test_repeated_extraction_same_report(self) -> None:
        content = EXAMPLES_LAB.read_bytes()
        report, tree = analyze_with_tree(content)
        source = decode_source(content)
        first = extract_features(source, tree, report)
        second = extract_features(source, tree, report)
        for name in first:
            _assert_float(self, first[name], second[name])


class TestCountSignificantLines(unittest.TestCase):
    def test_edge_cases(self) -> None:
        cases = {
            "": 0,
            "\n\n\n": 0,
            "# only a comment\n": 0,
            "   \n\t\n": 0,
            "x = 1\n": 1,
            "def f():\n    return 1\n": 2,
            "\n# comment\nx = 1\n\n# trailing\n": 1,
            "x = 1  # inline comment\n": 1,
        }
        for source, expected in cases.items():
            self.assertEqual(count_significant_lines(source), expected, repr(source))

    def test_multiline_string_counts_first_physical_line_only(self) -> None:
        source = '"""doc line one\ndoc line two\n"""\nx = 1\n'
        self.assertEqual(count_significant_lines(source), 2)

    def test_tokenize_failure_fallback(self) -> None:
        self.assertEqual(count_significant_lines("x = (1\n"), 1)
        self.assertEqual(count_significant_lines("# note\nx = (1\n"), 1)
        self.assertEqual(count_significant_lines("def f(:\n"), 1)

    def test_offline_online_equivalence_crlf(self) -> None:
        content = b"x = 1\r\n# comment\r\ny = 2\r\n"
        online = count_significant_lines(decode_source(content))
        offline = count_significant_lines(decode_source(content))
        self.assertEqual(online, offline)
        self.assertEqual(online, count_significant_lines("x = 1\n# comment\ny = 2\n"))
        self.assertEqual(online, 2)

    def test_deterministic_repeated_calls(self) -> None:
        source = RICH_SOURCE
        self.assertEqual(
            count_significant_lines(source), count_significant_lines(source)
        )


class TestNoHiddenWork(unittest.TestCase):
    def test_extractor_does_not_reparse_or_rerun_tools(self) -> None:
        content = EXAMPLES_LAB.read_bytes()
        report, tree = analyze_with_tree(content)
        source = decode_source(content)
        baseline = extract_features(source, tree, report)

        def _forbidden(*_args, **_kwargs):
            raise AssertionError(
                "extractor must not re-parse the AST or re-run Ruff/Radon"
            )

        with (
            patch("ast.parse", side_effect=_forbidden),
            patch("subprocess.run", side_effect=_forbidden),
            patch.object(analyzer, "cc_visit_ast", side_effect=_forbidden),
            patch.object(analyzer, "mi_visit", side_effect=_forbidden),
        ):
            isolated = extract_features(source, tree, report)
            isolated_catalog = extract_features_catalog(source, tree, report)
        for name in schema.FEATURE_NAMES:
            _assert_float(self, baseline[name], isolated[name])
            _assert_float(self, baseline[name], isolated_catalog[name])


if __name__ == "__main__":
    unittest.main()
