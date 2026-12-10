"""Unit tests for the HybridCodeAuthorship training data pipeline.

Covers the agreed contract of :mod:`training.prepare_dataset`:

* targets are recomputed from the line labels (``has_ai`` / ``ai_ratio``),
* list columns and ``LineNumber`` are validated,
* V1 / V2_no_dup counts and HumanCode deduplication,
* admissibility filters use the shared ``count_significant_lines`` function
  (offline == online) and never the dataset ``Triviality`` labels,
* DSU grouping and the deterministic 60/20/20 grouped split (no leakage,
  reproducibility, group ids stable),
* the parquet dataset contains no raw source code,
* metrics.json is written append-safely.

The tests build a small synthetic raw CSV fixture, so they do not need
``data/raw`` or network access.
"""

from __future__ import annotations

import ast
import csv
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from code_review_assistant.ml.features import count_significant_lines
from training import config
from training import download_dataset
from training import prepare_dataset
from training.prepare_dataset import (
    DatasetValidationError,
    assess_source,
    build_dataset,
    compute_targets,
    content_hash,
    load_records,
    normalize_content,
    parse_record,
    write_outputs,
)

FIELDS = [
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
]


def make_py(function_count: int, prefix: str) -> str:
    """Valid Python source with ``3 * function_count`` significant lines."""
    lines = []
    for index in range(function_count):
        lines.extend(
            [
                f"def {prefix}_fn_{index}(value):",
                f"    result_{index} = value + {index}",
                f"    return result_{index}",
            ]
        )
    return "\n".join(lines)


def make_row(
    *,
    model_id: str,
    record_id: str,
    human_code: str,
    ai_code: str,
    ai_line_count: int,
    attribution: list[str] | None = None,
    triviality: list[str] | None = None,
    stored_ratio: str | float | None = None,
    repo: str = "owner/repo",
    human_tier: str = "Unit Test Passed",
    ai_tier: str = "Unit Test Passed",
    url_anchor: str = "#L1-L2",
) -> dict[str, str]:
    ai_lines = ai_code.splitlines()
    n_lines = len(ai_lines)
    assert len(ai_lines) == ai_line_count
    if attribution is None:
        attribution = ["AI"] * 1 + ["Human"] * (n_lines - 1)
    if triviality is None:
        triviality = ["Nontrivial"] * n_lines
    if stored_ratio is None:
        stored_ratio = sum(1 for label in attribution if label == "AI") / n_lines
    return {
        "ModelId": model_id,
        "RecordId": record_id,
        "Language": "python",
        "GitHubUrl": f"https://github.com/{repo}/blob/deadbeef/file.py{url_anchor}",
        "HumanCode": human_code,
        "HumanCodeTier": human_tier,
        "AICode": ai_code,
        "AICodeTier": ai_tier,
        "AICodeLines": repr(ai_lines),
        "LineNumber": repr(list(range(1, n_lines + 1))),
        "Attribution": repr(attribution),
        "Triviality": repr(triviality),
        "AILineProportion": str(stored_ratio),
    }


def fixture_rows() -> list[dict[str, str]]:
    """Eight synthetic records exercising every pipeline branch."""
    rows: list[dict[str, str]] = []
    # 1) positive, AI + Human mix, one trivial AI line (nontrivial ratio reference)
    human_1 = make_py(6, "h1")
    ai_1 = make_py(6, "a1")
    n_1 = len(ai_1.splitlines())
    rows.append(
        make_row(
            model_id="gpt-oss-120b",
            record_id="100",
            human_code=human_1,
            ai_code=ai_1,
            ai_line_count=n_1,
            attribution=["AI"] * 2 + ["Human"] * (n_1 - 2),
            triviality=["Trivial"] + ["Nontrivial"] * (n_1 - 1),
            repo="owner/r1",
        )
    )
    # 2) zero-AI record; AICode identical to HumanCode (its HumanCode is a dup of an existing negative)
    human_2 = make_py(5, "z2")
    rows.append(
        make_row(
            model_id="gpt-oss-120b",
            record_id="200",
            human_code=human_2,
            ai_code=human_2,
            ai_line_count=len(human_2.splitlines()),
            attribution=["Human"] * len(human_2.splitlines()),
            repo="owner/r2zero",
        )
    )
    # 3) positive with unique HumanCode (shared by row 4 -> dedup test)
    human_3 = make_py(4, "h3")
    ai_3 = make_py(5, "a3")
    n_3 = len(ai_3.splitlines())
    rows.append(
        make_row(
            model_id="llama-3.3-70b",
            record_id="300",
            human_code=human_3,
            ai_code=ai_3,
            ai_line_count=n_3,
            attribution=["AI"] + ["Human"] * (n_3 - 1),
            stored_ratio="0.5",  # deliberately inconsistent -> target_mismatch_flag
            repo="owner/r2",
        )
    )
    # 4) same HumanCode as row 3, different RecordId/model
    ai_4 = make_py(5, "a4")
    n_4 = len(ai_4.splitlines())
    rows.append(
        make_row(
            model_id="gpt-oss-120b",
            record_id="301",
            human_code=human_3,
            ai_code=ai_4,
            ai_line_count=n_4,
            attribution=["AI"] + ["Human"] * (n_4 - 1),
            repo="owner/r2",
        )
    )
    # 5) HumanCode is not valid Python -> excluded from V2
    broken = "def broken(:\n    pass\n"
    ai_5 = make_py(6, "a5")
    n_5 = len(ai_5.splitlines())
    rows.append(
        make_row(
            model_id="llama-3.3-70b",
            record_id="400",
            human_code=broken,
            ai_code=ai_5,
            ai_line_count=n_5,
            attribution=["AI"] + ["Human"] * (n_5 - 1),
            repo="owner/r3",
        )
    )
    # 6) HumanCode too short (< MIN_SIGNIFICANT_LINES) -> excluded from V2
    ai_6 = make_py(6, "a6")
    n_6 = len(ai_6.splitlines())
    rows.append(
        make_row(
            model_id="gpt-oss-120b",
            record_id="500",
            human_code="x = 1",
            ai_code=ai_6,
            ai_line_count=n_6,
            attribution=["AI"] + ["Human"] * (n_6 - 1),
            repo="owner/r4",
        )
    )
    # 7) AICode > 100 KiB (experiment size flag), HumanCode valid/unique -> human row added
    ai_7 = "\n".join(["x = 1"] * 20000)
    n_7 = len(ai_7.splitlines())
    rows.append(
        make_row(
            model_id="llama-4-scout",
            record_id="600",
            human_code=make_py(4, "h7"),
            ai_code=ai_7,
            ai_line_count=n_7,
            attribution=["AI"] + ["Human"] * (n_7 - 1),
            repo="owner/r5",
        )
    )
    # 8) AICode is only comments/blank lines -> 0 significant lines, but labels say Nontrivial.
    #    Proves admissibility uses count_significant_lines, NOT dataset Triviality.
    ai_8 = "\n".join(["# comment", ""] * 12)
    n_8 = len(ai_8.splitlines())
    rows.append(
        make_row(
            model_id="gpt-oss-120b",
            record_id="700",
            human_code=make_py(4, "h8"),
            ai_code=ai_8,
            ai_line_count=n_8,
            attribution=["Human"] * n_8,
            triviality=["Nontrivial"] * n_8,
            repo="owner/r6",
        )
    )
    return rows


def write_raw_fixture(raw_dir: Path, rows: list[dict[str, str]], parts: int = 2) -> None:
    """Write ``rows`` into ``parts`` CSV part files."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    chunks = [rows[index::parts] for index in range(parts)]
    for part_index, chunk in enumerate(chunks, start=1):
        path = raw_dir / f"HybridCodeAuthorship_part_{part_index}.csv"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(chunk)


class TempDirTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def build_fixture(self) -> tuple[list, dict]:
        raw_dir = self.root / "raw"
        write_raw_fixture(raw_dir, fixture_rows(), parts=2)
        return load_records(raw_dir)


class TargetFormulaTests(unittest.TestCase):
    def test_has_ai_and_ratio(self):
        targets = compute_targets(
            ["AI", "Human", "AI"], ["Nontrivial", "Trivial", "Trivial"]
        )
        self.assertEqual(targets["n_ai"], 2)
        self.assertEqual(targets["has_ai"], 1)
        self.assertAlmostEqual(targets["ai_ratio"], 2 / 3)
        self.assertEqual(targets["n_ai_nontrivial"], 1)
        self.assertEqual(targets["n_trivial"], 2)
        self.assertAlmostEqual(targets["ai_ratio_nontrivial"], 1.0)

    def test_all_human_record(self):
        targets = compute_targets(["Human", "Human"], ["Trivial", "Nontrivial"])
        self.assertEqual(targets["has_ai"], 0)
        self.assertEqual(targets["ai_ratio"], 0.0)
        self.assertEqual(targets["n_ai"], 0)

    def test_all_ai_record(self):
        targets = compute_targets(["AI", "AI"], ["Nontrivial", "Nontrivial"])
        self.assertEqual(targets["has_ai"], 1)
        self.assertEqual(targets["ai_ratio"], 1.0)
        self.assertEqual(targets["ai_ratio_nontrivial"], 1.0)

    def test_mismatched_lengths_raise(self):
        with self.assertRaises(DatasetValidationError):
            compute_targets(["AI", "Human"], ["Nontrivial"], n_lines=2)


class NormalizationTests(unittest.TestCase):
    def test_crlf_and_trailing_whitespace_normalized(self):
        self.assertEqual(normalize_content("a = 1\r\nb = 2\r\n"), "a = 1\nb = 2")
        self.assertEqual(normalize_content("a = 1   \nb = 2"), "a = 1\nb = 2")
        self.assertEqual(normalize_content("\n\na = 1\nb = 2\n\n"), "a = 1\nb = 2")
        self.assertEqual(content_hash("a = 1\r\nb = 2"), content_hash("a = 1\nb = 2\n\n"))

    def test_indentation_is_semantic(self):
        self.assertNotEqual(content_hash("if x:\n    y = 1"), content_hash("if x:\ny = 1"))


class SourceValidationTests(unittest.TestCase):
    def test_valid_source_admissible(self):
        flags = assess_source(make_py(5, "ok"), max_file_bytes=config.MAX_FILE_BYTES)
        self.assertTrue(flags["py312_ok"])
        self.assertTrue(flags["sig_lines_ok"])
        self.assertTrue(flags["admissible"])
        self.assertEqual(flags["significant_lines"], 15)
        self.assertEqual(flags["significant_lines"], count_significant_lines(make_py(5, "ok")))

    def test_syntax_error_not_valid(self):
        flags = assess_source("def broken(:", max_file_bytes=config.MAX_FILE_BYTES)
        self.assertFalse(flags["py312_ok"])
        self.assertFalse(flags["admissible"])

    def test_too_short_source(self):
        flags = assess_source("x = 1", max_file_bytes=config.MAX_FILE_BYTES)
        self.assertTrue(flags["py312_ok"])
        self.assertFalse(flags["sig_lines_ok"])
        self.assertFalse(flags["admissible"])

    def test_oversize_source(self):
        big = "\n".join(["x = 1"] * 20000)
        flags = assess_source(big, max_file_bytes=config.MAX_FILE_BYTES)
        self.assertFalse(flags["size_ok"])
        self.assertTrue(flags["size_ok_30k"] is False)
        self.assertFalse(flags["admissible"])

    def test_offline_matches_online_decode_path(self):
        from code_review_assistant.analyzer import decode_source

        source = "def f():\r\n    return 1\r\n"
        flags = assess_source(source, max_file_bytes=config.MAX_FILE_BYTES)
        online_text = decode_source(source.encode("utf-8"))
        self.assertEqual(flags["significant_lines"], count_significant_lines(online_text))
        self.assertEqual(flags["size_bytes"], len(source.encode("utf-8")))

    def test_python_312_grammar_used(self):
        # match/case is valid in 3.12; explicit feature_version must not reject it
        source = "def f(x):\n    match x:\n        case 1:\n            return 1\n    return 0\n"
        self.assertTrue(assess_source(source, max_file_bytes=config.MAX_FILE_BYTES)["py312_ok"])


class RecordValidationTests(TempDirTestCase):
    def test_fixture_parses(self):
        records, humans = self.build_fixture()
        self.assertEqual(len(records), 8)
        self.assertEqual(len(humans), 7)  # row 4 HumanCode duplicates row 3
        record = records[0]
        self.assertEqual(record.has_ai, 1)
        self.assertAlmostEqual(record.ai_ratio, 2 / record.n_lines)
        self.assertEqual(record.target_mismatch_flag, 0)

    def test_list_length_mismatch_raises(self):
        row = make_row(
            model_id="m",
            record_id="1",
            human_code=make_py(4, "h"),
            ai_code=make_py(4, "a"),
            ai_line_count=12,
        )
        row["Triviality"] = repr(["Nontrivial"] * 11)
        with self.assertRaises(DatasetValidationError):
            parse_record(row, part=1, row=0)

    def test_line_number_must_be_one_based(self):
        row = make_row(
            model_id="m",
            record_id="1",
            human_code=make_py(4, "h"),
            ai_code=make_py(4, "a"),
            ai_line_count=12,
        )
        row["LineNumber"] = repr(list(range(0, 12)))
        with self.assertRaises(DatasetValidationError):
            parse_record(row, part=1, row=0)

    def test_aicode_lines_must_match_splitlines(self):
        row = make_row(
            model_id="m",
            record_id="1",
            human_code=make_py(4, "h"),
            ai_code=make_py(4, "a"),
            ai_line_count=12,
        )
        row["AICodeLines"] = repr(["wrong"] * 12)
        with self.assertRaises(DatasetValidationError):
            parse_record(row, part=1, row=0)

    def test_unknown_attribution_value_raises(self):
        row = make_row(
            model_id="m",
            record_id="1",
            human_code=make_py(4, "h"),
            ai_code=make_py(4, "a"),
            ai_line_count=12,
        )
        row["Attribution"] = repr(["AI"] + ["Human"] * 10 + ["Robot"])
        with self.assertRaises(DatasetValidationError):
            parse_record(row, part=1, row=0)


class DatasetBuildTests(TempDirTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.records, self.humans = self.build_fixture()
        self.result = build_dataset(self.records, self.humans)
        self.samples = self.result.samples
        self.summary = self.result.summary

    def test_v1_and_v2_counts(self):
        counts = self.summary["counts"]
        self.assertEqual(counts["v1_rows"], 8)
        self.assertEqual(counts["v2_rows"], 12)  # 8 V1 + 4 admissible unique human rows
        self.assertEqual(counts["v2_human_rows_added"], 4)
        self.assertEqual(counts["positives_v1"], 6)
        self.assertEqual(counts["negatives_v1"], 2)
        self.assertEqual(counts["v1_admissible_100k"], 6)
        self.assertEqual(counts["unique_human_codes"], 7)

    def test_human_exclusions(self):
        excluded = self.summary["counts"]["human_excluded"]
        self.assertEqual(excluded["parse_3_12_fail"], 1)  # broken()
        self.assertEqual(excluded["sig_lt_10"], 1)  # "x = 1"
        self.assertEqual(excluded["dup_with_zero_ai"], 1)  # identical to zero-AI AICode
        self.assertEqual(excluded["size_gt_100KiB"], 0)

    def test_v2_dedup(self):
        human_rows = self.samples[self.samples["source_column"] == "human"]
        self.assertEqual(len(human_rows), 4)
        self.assertEqual(human_rows["hc_norm_hash"].nunique(), len(human_rows))
        self.assertTrue((human_rows["has_ai"] == 0).all())
        self.assertTrue((human_rows["ai_ratio"] == 0.0).all())
        self.assertTrue(human_rows["ai_norm_hash"].isna().all())

    def test_size_and_admissibility_flags(self):
        row_7 = self.samples[
            (self.samples["ModelId"] == "llama-4-scout") & (self.samples["RecordId"] == "600")
        ].iloc[0]
        self.assertEqual(int(row_7["size_ok_100k"]), 0)
        self.assertEqual(int(row_7["admissible_100k"]), 0)
        row_8 = self.samples[self.samples["RecordId"] == "700"].iloc[0]
        self.assertEqual(int(row_8["py312_ok"]), 1)
        self.assertEqual(int(row_8["size_ok_100k"]), 1)
        self.assertEqual(int(row_8["sig_lines_ok"]), 0)
        self.assertEqual(int(row_8["admissible_100k"]), 0)
        self.assertGreater(int(row_8["n_nontrivial"]), 10)  # labels claim many nontrivial lines

    def test_admissibility_uses_shared_significant_lines_not_triviality(self):
        row_8 = self.samples[self.samples["RecordId"] == "700"].iloc[0]
        self.assertEqual(int(row_8["n_significant_lines"]), 0)
        self.assertEqual(int(row_8["sig_lines_ok"]), 0)
        # offline value equals the shared online function on the raw source
        raw_ai_code = self.records[7]  # sanity: record order
        self.assertEqual(raw_ai_code.significant_lines, 0)
        self.assertEqual(
            count_significant_lines("\n".join(["# comment", ""] * 12)), 0
        )

    def test_target_mismatch_flag(self):
        mismatched = self.samples[self.samples["target_mismatch_flag"] == 1]
        self.assertEqual(len(mismatched), 1)
        self.assertEqual(str(mismatched.iloc[0]["RecordId"]), "300")

    def test_ai_ratio_nontrivial_reference(self):
        row = self.samples[(self.samples["RecordId"] == "100")].iloc[0]
        self.assertEqual(int(row["n_lines"]), 18)
        self.assertAlmostEqual(float(row["ai_ratio"]), 2 / 18)
        self.assertAlmostEqual(float(row["ai_ratio_nontrivial"]), 1 / 17)

    def test_no_raw_source_code_columns(self):
        columns = set(self.samples.columns)
        for forbidden in ("AICode", "HumanCode", "source", "code"):
            self.assertNotIn(forbidden, columns)
        for column in self.samples.columns:
            if self.samples[column].dtype == object:
                values = [value for value in self.samples[column].dropna().unique()]
                self.assertTrue(
                    all("\n" not in str(value) for value in values),
                    f"column {column} appears to contain source code",
                )

    def test_sample_keys_unique(self):
        duplicated = self.samples.duplicated(subset=["part", "row", "ModelId", "RecordId"])
        self.assertEqual(int(duplicated.sum()), 0)

    def test_group_and_split_invariants(self):
        self.assertEqual(int(self.samples["group_id"].nunique()), 7)
        group_splits = self.samples.groupby("group_id")["split"].nunique()
        self.assertEqual(int((group_splits > 1).sum()), 0)
        self.assertEqual(set(self.samples["split"].unique()), set(config.SPLIT_NAMES))
        # repos, RecordIds and content hashes must not span splits
        for column in ("repo", "RecordId", "hc_norm_hash"):
            subset = self.samples.dropna(subset=[column])
            spanning = subset.groupby(column)["split"].nunique()
            self.assertEqual(int((spanning > 1).sum()), 0, f"{column} spans splits")

    def test_reproducible_build(self):
        second = build_dataset(self.records, self.humans)
        pd.testing.assert_frame_equal(self.samples, second.samples)
        self.assertEqual(self.result.manifest["sha256"], second.manifest["sha256"])

    def test_seed_changes_split_assignment(self):
        from training.prepare_dataset import assign_group_split

        sizes = {group_id: 1 for group_id in range(30)}
        positives = {group_id: group_id % 2 for group_id in range(30)}
        assignment_42 = assign_group_split(sizes, positives, seed=42)
        assignment_7 = assign_group_split(sizes, positives, seed=7)
        self.assertEqual(set(assignment_42.values()), set(config.SPLIT_NAMES))
        self.assertNotEqual(assignment_42, assignment_7)
        assignment_42_bis = assign_group_split(sizes, positives, seed=42)
        self.assertEqual(assignment_42, assignment_42_bis)  # same seed -> identical

    def test_manifest_contains_groups_and_sha(self):
        manifest = self.result.manifest
        self.assertEqual(manifest["seed"], config.RANDOM_STATE)
        self.assertEqual(manifest["fractions"], {"train": 0.6, "val": 0.2, "test": 0.2})
        self.assertEqual(manifest["row_count"], len(self.samples))
        self.assertEqual(len(manifest["groups"]), int(self.samples["group_id"].nunique()))
        self.assertRegex(manifest["sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual(
            manifest["statistics"]["v2"]["train"]["n"]
            + manifest["statistics"]["v2"]["val"]["n"]
            + manifest["statistics"]["v2"]["test"]["n"],
            len(self.samples),
        )

    def test_offline_online_significance_same_source(self):
        # take the raw AICode of the first record and the matching dataset row
        raw_dir = self.root / "raw"
        with (raw_dir / "HybridCodeAuthorship_part_1.csv").open(
            encoding="utf-8", newline=""
        ) as handle:
            first_raw = next(csv.DictReader(handle))
        dataset_row = self.samples[
            (self.samples["part"] == 1) & (self.samples["row"] == 0)
        ].iloc[0]
        self.assertEqual(
            int(dataset_row["n_significant_lines"]),
            count_significant_lines(first_raw["AICode"]),
        )
        self.assertEqual(
            int(dataset_row["py312_ok"]),
            int(assess_source(first_raw["AICode"], max_file_bytes=config.MAX_FILE_BYTES)["py312_ok"]),
        )


class SplitFractionTests(TempDirTestCase):
    def test_split_fractions_and_prevalence(self):
        raw_dir = self.root / "raw"
        rows = []
        for index in range(50):
            human = make_py(4, f"h{index}")
            ai = make_py(5, f"a{index}")
            n_lines = len(ai.splitlines())
            rows.append(
                make_row(
                    model_id=["gpt-oss-120b", "llama-3.3-70b", "llama-4-scout"][index % 3],
                    record_id=str(1000 + index),
                    human_code=human,
                    ai_code=ai,
                    ai_line_count=n_lines,
                    attribution=["AI"] + ["Human"] * (n_lines - 1),
                    repo=f"owner/repo{index}",
                )
            )
        write_raw_fixture(raw_dir, rows, parts=2)
        records, humans = load_records(raw_dir)
        result = build_dataset(records, humans)
        for split, fraction in zip(config.SPLIT_NAMES, config.SPLIT):
            subset = result.samples[result.samples["split"] == split]
            self.assertGreater(len(subset), 0)
            self.assertAlmostEqual(len(subset) / len(result.samples), fraction, delta=0.06)
            self.assertAlmostEqual(subset["has_ai"].mean(), 0.5, delta=0.15)

    def test_grouping_merges_same_repo(self):
        raw_dir = self.root / "raw"
        rows = fixture_rows()
        write_raw_fixture(raw_dir, rows, parts=2)
        records, humans = load_records(raw_dir)
        result = build_dataset(records, humans)
        repo_groups = result.samples.dropna(subset=["repo"]).groupby("repo")["group_id"].nunique()
        self.assertEqual(int((repo_groups > 1).sum()), 0)
        record_groups = result.samples.dropna(subset=["RecordId"]).groupby("RecordId")["group_id"].nunique()
        self.assertEqual(int((record_groups > 1).sum()), 0)


class OutputTests(TempDirTestCase):
    def test_write_outputs_and_append_safe_metrics(self):
        raw_dir = self.root / "raw"
        write_raw_fixture(raw_dir, fixture_rows(), parts=2)
        records, humans = load_records(raw_dir)
        result = build_dataset(records, humans)
        dataset_path = self.root / "processed" / "dataset.parquet"
        summary_path = self.root / "processed" / "dataset_summary.json"
        manifest_path = self.root / "splits" / "split_v1.json"
        metrics_path = self.root / "experiments" / "metrics.json"
        metrics_path.parent.mkdir(parents=True)
        metrics_path.write_text(json.dumps({"existing_stage": {"auc": 1.0}}), encoding="utf-8")

        summary = write_outputs(
            result,
            dataset_path=dataset_path,
            summary_path=summary_path,
            manifest_path=manifest_path,
            metrics_path=metrics_path,
        )
        self.assertTrue(dataset_path.is_file())
        self.assertTrue(summary_path.is_file())
        self.assertTrue(manifest_path.is_file())
        loaded = pd.read_parquet(dataset_path)
        self.assertEqual(len(loaded), len(result.samples))
        self.assertEqual(summary["row_count"], len(loaded))
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        self.assertIn("existing_stage", metrics)  # other stages preserved
        self.assertEqual(metrics["dataset"]["row_count"], len(loaded))
        self.assertEqual(len(metrics["history"]), 1)
        # second write must append history, not clobber
        write_outputs(
            result,
            dataset_path=dataset_path,
            summary_path=summary_path,
            manifest_path=manifest_path,
            metrics_path=metrics_path,
        )
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        self.assertEqual(len(metrics["history"]), 2)
        self.assertIn("existing_stage", metrics)
        self.assertEqual(
            summary["split"]["manifest_sha256"],
            json.loads(manifest_path.read_text(encoding="utf-8"))["sha256"],
        )


class DownloadHelperTests(TempDirTestCase):
    def test_git_blob_sha1_matches_git(self):
        path = self.root / "hello.txt"
        path.write_bytes(b"hello\n")
        self.assertEqual(
            download_dataset.git_blob_sha1(path),
            "ce013625030ba8dba906f756967f9e9ca394464a",
        )

    def test_check_part_reports_missing_and_bad_size(self):
        missing = self.root / "HybridCodeAuthorship_part_1.csv"
        ok, reason = download_dataset.check_part(missing)
        self.assertFalse(ok)
        self.assertEqual(reason, "missing")
        missing.write_bytes(b"x")
        ok, reason = download_dataset.check_part(missing)
        self.assertFalse(ok)
        self.assertIn("size mismatch", reason)
        raw_dir = self.root / "check_raw"
        raw_dir.mkdir()
        (raw_dir / "HybridCodeAuthorship_part_1.csv").write_bytes(b"x")
        from unittest.mock import patch

        with patch("training.config.DATA_RAW", raw_dir):
            self.assertEqual(download_dataset.main(["--check-only"]), 1)


if __name__ == "__main__":
    unittest.main()
