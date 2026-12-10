"""Tests for the offline v2 feature matrix builder (stage T2.5).

The builder must reproduce the online feature pipeline exactly on raw file
bytes, keep the dataset keys aligned, preserve NaN, be deterministic and
idempotent, and never leak labels/source code into the feature files.
"""

from __future__ import annotations

import csv
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from code_review_assistant.analyzer import analyze_with_tree, decode_source
from code_review_assistant.ml.features import extract_features
from code_review_assistant.ml.schema import (
    CATALOG_FEATURE_NAMES,
    FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    schema_hash,
)
from training import config
from training.prepare_dataset import content_hash
from training.prepare_features import build_feature_matrix, extract_feature_vectors

KEY_COLUMNS = ("part", "row", "source_column")


def make_code(prefix: str, functions: int = 4) -> str:
    lines: list[str] = []
    for index in range(functions):
        lines.extend(
            [
                f'def {prefix}_{index}(value, scale={index + 1}):',
                '    """Return a scaled value with a small guard."""',
                f"    total = value * scale + {index}",
                "    if total < 0:",
                "        return 0",
                "    return total",
            ]
        )
    return "\n".join(lines)


CRLF_CODE = "\r\n".join(make_code("crlf").split("\n")) + "\r\n"


def write_raw_part(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["HumanCode", "AICode"])
        writer.writeheader()
        writer.writerows(rows)


class FixtureMixin:
    def make_fixture(self) -> dict[str, str]:
        self.human_a = make_code("human_a", 3)
        self.human_b = make_code("human_b", 5) + "\n# trailing comment with padding   \n"
        self.human_c = CRLF_CODE
        self.ai_a = make_code("ai_a", 4)
        self.ai_broken = "def broken(:\n    pass\n"
        self.ai_crl = CRLF_CODE
        self.ai_d = make_code("ai_d", 2)
        self.ai_e = make_code("ai_e", 6)

        self.raw_dir = self.root / "raw"
        write_raw_part(
            self.raw_dir / "HybridCodeAuthorship_part_1.csv",
            [
                {"HumanCode": self.human_a, "AICode": self.ai_a},
                {"HumanCode": self.human_b, "AICode": self.ai_broken},
                {"HumanCode": self.human_c, "AICode": self.ai_crl},
            ],
        )
        write_raw_part(
            self.raw_dir / "HybridCodeAuthorship_part_2.csv",
            [
                {"HumanCode": self.human_c, "AICode": self.ai_d},
                {"HumanCode": self.human_a, "AICode": self.ai_e},
            ],
        )
        hashes = {
            "human_a": content_hash(self.human_a),
            "human_b": content_hash(self.human_b),
            "human_c": content_hash(self.human_c),
        }
        # Row 4 deliberately carries wrong (part, row) keys: the hash-based
        # lookup must still resolve the correct HumanCode.
        # Row 7 is an unmappable AI key, row 8 an unknown HumanCode hash.
        rows = [
            {"part": 1, "row": 0, "source_column": "ai", "hc_norm_hash": None},
            {"part": 1, "row": 1, "source_column": "ai", "hc_norm_hash": None},
            {"part": 2, "row": 0, "source_column": "ai", "hc_norm_hash": None},
            {"part": 1, "row": 0, "source_column": "human", "hc_norm_hash": hashes["human_b"]},
            {"part": 2, "row": 0, "source_column": "human", "hc_norm_hash": hashes["human_c"]},
            {"part": 2, "row": 1, "source_column": "ai", "hc_norm_hash": None},
            {"part": 1, "row": 99, "source_column": "ai", "hc_norm_hash": None},
            {"part": 2, "row": 99, "source_column": "human", "hc_norm_hash": "deadbeef" * 8},
        ]
        dataset = pd.DataFrame(rows)
        # labels that must never be copied into the feature files
        dataset["has_ai"] = [1, 1, 0, 0, 0, 1, 1, 0]
        dataset["ai_ratio"] = [0.4, 0.0, 0.1, 0.0, 0.0, 0.2, 0.3, 0.0]
        self.dataset = dataset
        self.dataset_path = self.root / "dataset.parquet"
        dataset.to_parquet(self.dataset_path, index=False)
        self.output_dir = self.root / "processed"
        return hashes

    def direct_features(self, content_text: str) -> dict[str, float]:
        content = content_text.encode("utf-8")
        report, tree = analyze_with_tree(content)
        source = decode_source(content)
        return extract_features(source, tree, report)


class FeatureMatrixTests(FixtureMixin, unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.hashes = self.make_fixture()
        self.summary = self.run_build(workers=2)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def run_build(self, workers: int = 2, force: bool = True) -> dict:
        return build_feature_matrix(
            dataset_path=self.dataset_path,
            raw_dir=self.raw_dir,
            output_dir=self.output_dir,
            workers=workers,
            force=force,
        )

    def read_outputs(self):
        v2 = pd.read_parquet(self.output_dir / config.FEATURES_V2_PARQUET.name)
        catalog = pd.read_parquet(self.output_dir / config.FEATURES_CATALOG_PARQUET.name)
        return v2, catalog

    # -- structure ---------------------------------------------------------
    def test_outputs_exist_with_expected_columns(self):
        v2, catalog = self.read_outputs()
        self.assertEqual(len(v2), len(self.dataset))
        self.assertEqual(len(catalog), len(self.dataset))
        self.assertEqual(tuple(v2.columns), KEY_COLUMNS + FEATURE_NAMES)
        self.assertEqual(tuple(catalog.columns), KEY_COLUMNS + CATALOG_FEATURE_NAMES)
        for column in FEATURE_NAMES:
            self.assertEqual(str(v2[column].dtype), "float64")
        for column in CATALOG_FEATURE_NAMES:
            self.assertEqual(str(catalog[column].dtype), "float64")

    def test_keys_align_with_dataset_order(self):
        v2, _ = self.read_outputs()
        expected = self.dataset[list(KEY_COLUMNS)].reset_index(drop=True)
        actual = v2[list(KEY_COLUMNS)].reset_index(drop=True)
        pd.testing.assert_frame_equal(expected, actual)
        self.assertFalse(v2.duplicated(subset=list(KEY_COLUMNS)).any())

    def test_catalog_contains_v2_subset(self):
        v2, catalog = self.read_outputs()
        np.testing.assert_array_equal(
            v2[list(FEATURE_NAMES)].to_numpy(),
            catalog[list(FEATURE_NAMES)].to_numpy(),
        )

    def test_schema_metadata(self):
        self.assertEqual(self.summary["feature_schema_version"], FEATURE_SCHEMA_VERSION)
        self.assertEqual(self.summary["feature_schema_hash"], schema_hash())
        self.assertEqual(self.summary["counts"]["dataset_rows"], len(self.dataset))
        self.assertEqual(self.summary["counts"]["rows_in_output"], len(self.dataset))

    # -- NaN policy --------------------------------------------------------
    def test_nan_policy_for_syntax_error_and_unmapped_rows(self):
        v2, _ = self.read_outputs()
        syntax_error_row = v2.iloc[1]
        # report-dependent/structural features are uncomputable, text features are not
        self.assertTrue(math.isnan(float(syntax_error_row["maintainability_index"])))
        self.assertFalse(math.isnan(float(syntax_error_row["loc"])))
        self.assertGreater(float(syntax_error_row["loc"]), 0.0)
        # unmapped rows (bad AI key, unknown human hash) are all NaN
        for index in (6, 7):
            self.assertTrue(v2.iloc[index][list(FEATURE_NAMES)].isna().all())
        failures = {failure["dataset_index"] for failure in self.summary["failures"]}
        self.assertEqual(failures, {6, 7})
        self.assertEqual(self.summary["counts"]["rows_failed"], 2)
        self.assertTrue(self.summary["parity"]["ok"])

    # -- online parity -----------------------------------------------------
    def test_parity_direct_vs_pipeline(self):
        v2, _ = self.read_outputs()
        expected = self.direct_features(self.ai_a)
        for name in FEATURE_NAMES:
            actual = float(v2.iloc[0][name])
            want = float(expected[name])
            if math.isnan(want):
                self.assertTrue(math.isnan(actual), name)
            else:
                self.assertEqual(actual, want, name)
        self.assertGreater(self.summary["parity"]["checked_rows"], 0)
        self.assertEqual(self.summary["parity"]["mismatches"], [])
        # extract_feature_vectors is the documented single pipeline entry point
        direct_v2, direct_catalog, _ = extract_feature_vectors(self.ai_a.encode("utf-8"))
        self.assertEqual(len(direct_v2), len(FEATURE_NAMES))
        self.assertEqual(len(direct_catalog), len(CATALOG_FEATURE_NAMES))
        np.testing.assert_array_equal(
            np.asarray(direct_v2), v2.iloc[0][list(FEATURE_NAMES)].to_numpy(dtype=float)
        )

    def test_human_rows_resolved_by_hash_not_by_dataset_keys(self):
        v2, _ = self.read_outputs()
        # Row 3 declares (part=1, row=0) == human_a, but its hash is human_b.
        expected_b = self.direct_features(self.human_b)
        expected_a = self.direct_features(self.human_a)
        actual = v2.iloc[3][list(FEATURE_NAMES)].to_numpy(dtype=float)
        want_b = np.asarray([expected_b[name] for name in FEATURE_NAMES], dtype=float)
        want_a = np.asarray([expected_a[name] for name in FEATURE_NAMES], dtype=float)
        np.testing.assert_array_equal(actual, want_b)
        with self.assertRaises(AssertionError):
            np.testing.assert_array_equal(actual, want_a)

    # -- determinism / caching --------------------------------------------
    def test_deterministic_single_worker(self):
        v2, catalog = self.read_outputs()
        summary = self.run_build(workers=1, force=True)
        v2_again, catalog_again = self.read_outputs()
        np.testing.assert_array_equal(
            v2[list(FEATURE_NAMES)].to_numpy(), v2_again[list(FEATURE_NAMES)].to_numpy()
        )
        np.testing.assert_array_equal(
            v2[list(KEY_COLUMNS)].to_numpy(), v2_again[list(KEY_COLUMNS)].to_numpy()
        )
        np.testing.assert_array_equal(
            catalog[list(CATALOG_FEATURE_NAMES)].to_numpy(),
            catalog_again[list(CATALOG_FEATURE_NAMES)].to_numpy(),
        )
        self.assertTrue(summary["parity"]["ok"])

    def test_cache_makes_reruns_idempotent(self):
        v2, _ = self.read_outputs()
        n_parts = self.summary["cache"]["parts_computed_count"]
        self.assertGreater(n_parts, 0)
        summary = self.run_build(workers=2, force=False)
        self.assertEqual(summary["cache"]["parts_reused_count"], n_parts)
        self.assertEqual(summary["cache"]["parts_computed_count"], 0)
        v2_again, _ = self.read_outputs()
        np.testing.assert_array_equal(
            v2[list(FEATURE_NAMES)].to_numpy(), v2_again[list(FEATURE_NAMES)].to_numpy()
        )

    # -- leakage -----------------------------------------------------------
    def test_no_labels_or_model_in_outputs(self):
        v2, catalog = self.read_outputs()
        for frame in (v2, catalog):
            for forbidden in ("has_ai", "ai_ratio", "ModelId", "RecordId", "target", "split"):
                self.assertNotIn(forbidden, frame.columns)
        # the builder module must not import a model library (checked in a clean
        # subprocess so other test modules in the same suite cannot contaminate it)
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, training.prepare_features; "
                "print(any(name.startswith('sklearn') for name in sys.modules))",
            ],
            capture_output=True,
            text=True,
            cwd=Path(__file__).resolve().parents[1],
            check=True,
        )
        self.assertEqual(result.stdout.strip(), "False")

    def test_no_source_code_in_outputs(self):
        v2, catalog = self.read_outputs()
        for frame in (v2, catalog):
            non_numeric_columns = [
                column
                for column in frame.columns
                if not pd.api.types.is_numeric_dtype(frame[column])
            ]
            self.assertEqual(non_numeric_columns, ["source_column"])
            for value in frame["source_column"].unique():
                self.assertIn(value, ("ai", "human"))
                self.assertNotIn("\n", str(value))


class FeatureBuilderErrorTests(FixtureMixin, unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.hashes = self.make_fixture()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_missing_raw_dir_raises(self):
        with self.assertRaises(FileNotFoundError):
            build_feature_matrix(
                dataset_path=self.dataset_path,
                raw_dir=self.root / "does-not-exist",
                output_dir=self.root / "out",
                workers=1,
            )

    def test_unknown_source_column_raises(self):
        dataset = pd.read_parquet(self.dataset_path)
        dataset.loc[0, "source_column"] = "robot"
        dataset.to_parquet(self.dataset_path, index=False)
        with self.assertRaises(ValueError):
            build_feature_matrix(
                dataset_path=self.dataset_path,
                raw_dir=self.raw_dir,
                output_dir=self.root / "out",
                workers=1,
            )


if __name__ == "__main__":
    unittest.main()
