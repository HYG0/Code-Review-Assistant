"""Tests for the comment-artifact audit and Q12 negative-label bias flags."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from training import config
from training.artifact_audit import (
    KEY_COLUMNS,
    MARKER_PATTERNS,
    build_artifact_flags,
    extract_comment_lines,
    generation_skip_flags,
    marker_counts,
    scan_source,
    size_bucket,
    zero_provenance_flags,
)

RAW_FIELDS = ["ModelId", "RecordId", "AICode", "HumanCode", "Attribution"]


class MarkerPatternTests(unittest.TestCase):
    def test_each_pattern_matches_a_representative_comment(self):
        examples = {
            "generate_code": "# GENERATE CODE: placeholder",
            "here_is": "# here is the implementation",
            "explanation": "# Explanation: adds two numbers",
            "without_comments": "# rewritten without comments",
            "summary": "# summary of the replaced code",
            "code_here": "# code here",
            "apology": "# I apologize for the confusion",
            "note_colon": "# note: guard the empty case",
            "the_following": "# the following code replaces the block",
            "markdown_fence": "# ```python",
            "language_name": "# python",
            "as_an_ai": "# As an AI, I cannot run this",
            "certainly": "# Certainly, here is the fix",
            "sure_here": "# Sure, here is the code",
            "template_intro": "# Here's the code",
        }
        self.assertEqual(set(examples), set(MARKER_PATTERNS))
        for name, text in examples.items():
            counts = marker_counts(text)
            self.assertGreaterEqual(counts.get(name, 0), 1, f"{name!r} not matched in {text!r}")

    def test_pattern_names_are_stable_columns(self):
        for name in MARKER_PATTERNS:
            self.assertRegex(name, r"^[a-z][a-z0-9_]*$")

    def test_ordinary_comments_do_not_match(self):
        for text in (
            "# return the accumulated sum",
            "# this variable holds the result",
            "# end of function",
            "x = 1  # inline note to nobody",
        ):
            self.assertEqual(marker_counts(text), {}, text)


class CommentExtractionTests(unittest.TestCase):
    def test_comments_are_detected_with_line_numbers(self):
        source = 'value = "# not a comment"\n# real comment\nx = 1  # trailing\n'
        comments = extract_comment_lines(source)
        self.assertEqual([number for number, _ in comments], [2, 3])
        self.assertIn("real comment", comments[0][1])

    def test_scan_source_counts_comments_and_markers(self):
        source = "def f(x):\n    # Here is the value\n    return x\n# summary\n"
        stats = scan_source(source)
        self.assertEqual(stats.comment_count, 2)
        self.assertEqual(stats.marker_total, 2)
        self.assertEqual(stats.has_marker, 1)
        self.assertEqual(stats.pattern_counts["here_is"], 1)
        self.assertEqual(stats.pattern_counts["summary"], 1)

    def test_empty_source(self):
        stats = scan_source("")
        self.assertEqual(stats.comment_count, 0)
        self.assertEqual(stats.has_marker, 0)

    def test_broken_source_falls_back_to_line_scan(self):
        stats = scan_source("def broken(:\n    # here is a comment\n    pass\n")
        self.assertEqual(stats.comment_count, 1)
        self.assertEqual(stats.has_marker, 1)


class ZeroProvenanceTests(unittest.TestCase):
    def test_identical(self):
        flags = zero_provenance_flags("a = 1\nb = 2", "a = 1\nb = 2")
        self.assertEqual(flags["zero_identical_lines"], 1)
        self.assertEqual(flags["zero_but_differs"], 0)

    def test_whitespace_only(self):
        flags = zero_provenance_flags("a = 1\n   \nb = 2", "a = 1\n\nb = 2")
        self.assertEqual(flags["zero_whitespace_only"], 1)
        self.assertEqual(flags["zero_but_differs"], 1)

    def test_content_removed(self):
        flags = zero_provenance_flags("a = 1", "a = 1\nb = 2\nc = 3")
        self.assertEqual(flags["zero_content_removed"], 1)
        self.assertEqual(flags["zero_but_differs"], 1)


class SizeBucketTests(unittest.TestCase):
    def test_buckets(self):
        self.assertEqual(size_bucket(500), 0)
        self.assertEqual(size_bucket(1500), 1)
        self.assertEqual(size_bucket(4000), 2)
        self.assertEqual(size_bucket(8000), 3)
        self.assertEqual(size_bucket(20000), 4)
        self.assertEqual(size_bucket(50 * 1024), 5)
        self.assertEqual(size_bucket(200 * 1024), 6)


class ArtifactFlagsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.raw_dir = self.root / "raw"
        self.build_fixture()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    # -- fixture -----------------------------------------------------------
    def build_fixture(self) -> None:
        self.ai_markers = (
            "# Here is the implementation\n"
            "def add(a, b):\n"
            "    # Explanation: adds two numbers\n"
            "    return a + b\n"
            "# summary of the function\n"
        )
        self.human_plain = "def add(a, b):\n    return a + b\n"
        self.ai_no_marker = "def mul(a, b):\n    return a * b\n"
        self.human_marker = "# Here is the multiplication\ndef mul(a, b):\n    return a * b\n"
        self.big = "x = 1\n" * 6000  # > 30 KiB, identical human/ai
        self.human_subset = "def a():\n    return 1\n"
        self.human_larger = "def a():\n    return 1\n\n\ndef b():\n    return 2\n"
        self.ai_note = "def c(x):\n    # note: guard\n    if x:\n        return x\n    return 0\n"
        self.human_note = "def c(x):\n    if x:\n        return x\n    return 0\n"
        records = [
            {
                "ModelId": "gpt-oss-120b",
                "RecordId": "R0",
                "AICode": self.ai_markers,
                "HumanCode": self.human_plain,
                "Attribution": repr(["AI", "Human", "AI", "Human", "Human"]),
            },
            {
                "ModelId": "llama-3.3-70b",
                "RecordId": "R1",
                "AICode": self.ai_no_marker,
                "HumanCode": self.human_marker,
                "Attribution": repr(["Human", "Human"]),
            },
            {
                "ModelId": "gpt-oss-120b",
                "RecordId": "R2",
                "AICode": self.big,
                "HumanCode": self.big,
                "Attribution": repr(["Human"] * len(self.big.splitlines())),
            },
            {
                "ModelId": "llama-3.3-70b",
                "RecordId": "R2",
                "AICode": self.human_subset,
                "HumanCode": self.human_larger,
                "Attribution": repr(["Human"] * len(self.human_subset.splitlines())),
            },
            {
                "ModelId": "llama-4-scout",
                "RecordId": "R4",
                "AICode": self.ai_note,
                "HumanCode": self.human_note,
                "Attribution": repr(["Human", "AI", "Human", "Human", "Human"]),
            },
        ]
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        with (self.raw_dir / "HybridCodeAuthorship_part_1.csv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=RAW_FIELDS)
            writer.writeheader()
            writer.writerows(records)

        def size(text: str) -> int:
            return len(text.encode("utf-8"))

        rows = [
            {"part": 1, "row": 0, "source_column": "ai", "ModelId": "gpt-oss-120b",
             "RecordId": "R0", "has_ai": 1, "size_bytes": size(self.ai_markers),
             "zero_provenance": None, "group_id": 1},
            {"part": 1, "row": 1, "source_column": "ai", "ModelId": "llama-3.3-70b",
             "RecordId": "R1", "has_ai": 1, "size_bytes": size(self.ai_no_marker),
             "zero_provenance": None, "group_id": 2},
            {"part": 1, "row": 2, "source_column": "ai", "ModelId": "gpt-oss-120b",
             "RecordId": "R2", "has_ai": 0, "size_bytes": size(self.big),
             "zero_provenance": "identical_lines", "group_id": 99},
            {"part": 1, "row": 3, "source_column": "ai", "ModelId": "llama-3.3-70b",
             "RecordId": "R2", "has_ai": 0, "size_bytes": size(self.human_subset),
             "zero_provenance": "content_lines_removed", "group_id": 99},
            {"part": 1, "row": 4, "source_column": "ai", "ModelId": "llama-4-scout",
             "RecordId": "R4", "has_ai": 1, "size_bytes": size(self.ai_note),
             "zero_provenance": None, "group_id": 7},
            {"part": 1, "row": 0, "source_column": "human", "ModelId": None,
             "RecordId": "R0", "has_ai": 0, "size_bytes": size(self.human_plain),
             "zero_provenance": None, "group_id": 1},
        ]
        self.dataset = pd.DataFrame(rows)
        self.dataset_path = self.root / "dataset.parquet"
        self.dataset.to_parquet(self.dataset_path, index=False)
        self.output_path = self.root / "artifact_flags.parquet"

    def run_audit(self) -> pd.DataFrame:
        self.summary = build_artifact_flags(
            dataset_path=self.dataset_path,
            raw_dir=self.raw_dir,
            output_path=self.output_path,
        )
        return pd.read_parquet(self.output_path)

    # -- tests -------------------------------------------------------------
    def test_output_keys_align_with_dataset(self):
        flags = self.run_audit()
        self.assertEqual(len(flags), len(self.dataset))
        expected = self.dataset[list(KEY_COLUMNS)].reset_index(drop=True)
        actual = flags[list(KEY_COLUMNS)].reset_index(drop=True)
        pd.testing.assert_frame_equal(expected, actual)

    def test_comment_and_marker_flags(self):
        flags = self.run_audit()
        row0 = flags.iloc[0]
        self.assertEqual(int(row0["comment_count"]), 3)
        self.assertEqual(int(row0["marker_total"]), 3)
        self.assertEqual(int(row0["has_marker"]), 1)
        self.assertEqual(int(row0["n_here_is"]), 1)
        self.assertEqual(int(row0["n_explanation"]), 1)
        self.assertEqual(int(row0["n_summary"]), 1)
        self.assertEqual(int(row0["comment_lines_ai"]), 2)
        self.assertEqual(int(row0["comment_lines_human"]), 1)
        self.assertEqual(int(row0["marker_lines_ai"]), 2)
        self.assertEqual(int(row0["marker_lines_human"]), 1)
        self.assertAlmostEqual(float(row0["comment_ai_share"]), 2 / 3)
        row2 = flags.iloc[2]
        self.assertEqual(int(row2["comment_count"]), 0)
        self.assertEqual(int(row2["has_marker"]), 0)

    def test_human_rows_use_humancode_comments(self):
        flags = self.run_audit()
        human_row = flags[flags["source_column"] == "human"].iloc[0]
        self.assertEqual(int(human_row["comment_count"]), 0)
        self.assertEqual(int(human_row["has_marker"]), 0)
        self.assertEqual(int(human_row["generation_skip_suspect"]), 0)

    def test_marker_presence_ai_vs_human_comparison(self):
        self.run_audit()
        comparison = self.summary["markers"]["ai_vs_human_marker_presence"]
        self.assertEqual(comparison, {"only_ai": 2, "only_human": 1, "both": 0, "neither": 2})

    def test_q12_generation_skip_flags(self):
        flags = self.run_audit()
        large_negative = flags.iloc[2]
        self.assertEqual(int(large_negative["is_negative"]), 1)
        self.assertEqual(int(large_negative["size_gt_30k"]), 1)
        self.assertEqual(int(large_negative["zero_identical_lines"]), 1)
        self.assertEqual(int(large_negative["recordid_all_negative"]), 1)
        self.assertEqual(int(large_negative["group_all_negative"]), 1)
        self.assertEqual(int(large_negative["generation_skip_suspect"]), 1)
        truncated_negative = flags.iloc[3]
        self.assertEqual(int(truncated_negative["zero_content_removed"]), 1)
        self.assertEqual(int(truncated_negative["generation_skip_suspect"]), 1)
        for index in (0, 1, 4):
            self.assertEqual(int(flags.iloc[index]["is_negative"]), 0)
            self.assertEqual(int(flags.iloc[index]["generation_skip_suspect"]), 0)

    def test_q12_summary_numbers(self):
        self.run_audit()
        q12 = self.summary["q12"]
        self.assertEqual(q12["negative_rows_ai"], 2)
        self.assertEqual(q12["generation_skip_suspect"], 2)
        self.assertEqual(q12["all_negative_recordids"], 1)
        self.assertEqual(q12["all_negative_groups"], 1)
        self.assertEqual(self.summary["counts"]["ai_rows"], 5)
        self.assertEqual(self.summary["counts"]["human_rows"], 1)

    def test_comment_attribution_summary(self):
        self.run_audit()
        comments = self.summary["comments"]
        self.assertEqual(comments["ai_comment_lines_total"], 4)
        self.assertEqual(comments["ai_comment_lines_ai_attributed"], 3)
        self.assertEqual(comments["ai_comment_lines_human_attributed"], 1)
        self.assertAlmostEqual(comments["ai_comment_ai_share"], 0.75)
        markers = self.summary["markers"]
        self.assertEqual(markers["ai_rows_with_any_marker"], 2)
        self.assertEqual(markers["marker_ai_share"], 3 / 4)

    def test_no_raw_code_in_output(self):
        flags = self.run_audit()
        non_numeric = [
            column for column in flags.columns if not pd.api.types.is_numeric_dtype(flags[column])
        ]
        self.assertEqual(non_numeric, ["source_column"])
        for value in flags["source_column"].unique():
            self.assertIn(value, ("ai", "human"))

    def test_provenance_recompute_matches_dataset(self):
        self.run_audit()
        diagnostics = self.summary["audit_diagnostics"]
        self.assertEqual(diagnostics["provenance_recompute_mismatches"], 0)
        self.assertEqual(diagnostics["dataset_keys_missing_from_raw"], 0)

    def test_generation_skip_flag_rejects_human_rows(self):
        flags = self.run_audit()
        self.assertEqual(int(flags[flags["source_column"] == "human"]["generation_skip_suspect"].sum()), 0)

    def test_duplicate_or_missing_raw_keys_raise(self):
        raw_dir = self.root / "empty"
        raw_dir.mkdir()
        with self.assertRaises(FileNotFoundError):
            build_artifact_flags(
                dataset_path=self.dataset_path,
                raw_dir=raw_dir,
                output_path=self.root / "out.parquet",
            )


class GenerationFlagFormulaTests(unittest.TestCase):
    def test_formula_components(self):
        base = {
            "has_ai": 0,
            "source_column": "ai",
            "size_bytes": 50 * 1024,
            "zero_identical_lines": 1,
            "recordid_all_negative": 0,
            "group_all_negative": 0,
        }
        flags = generation_skip_flags(pd.Series(base))
        self.assertEqual(flags["size_gt_30k"], 1)
        self.assertEqual(flags["generation_skip_suspect"], 1)
        positive = dict(base, has_ai=1)
        self.assertEqual(generation_skip_flags(pd.Series(positive))["generation_skip_suspect"], 0)
        small_removed = dict(base, size_bytes=2048, zero_content_removed=1)
        self.assertEqual(generation_skip_flags(pd.Series(small_removed))["generation_skip_suspect"], 1)
        clean_negative = dict(
            base, size_bytes=2048, zero_identical_lines=0, recordid_all_negative=0
        )
        self.assertEqual(
            generation_skip_flags(pd.Series(clean_negative))["generation_skip_suspect"], 0
        )


if __name__ == "__main__":
    unittest.main()
