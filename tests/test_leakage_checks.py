"""Tests for Validation checks: near-duplicate leakage, parity, eval populations."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from code_review_assistant.ml.schema import FEATURE_NAMES
from training import config
from training.leakage_checks import (
    JACCARD_THRESHOLDS,
    analyze_near_duplicates,
    build_eval_population,
    compare_parity,
    jaccard,
    load_dataset_sources,
    minhash_signature,
    run_parity_check,
    select_parity_keys,
    shingle_hashes,
    variant_tokens,
)

PARITY_VENV = Path(".research/py312-venv/bin/python")


def fixture_sources() -> dict[tuple[int, int, str], str]:
    """Four docs: 0 and 2 are identical (planted cross-split dup), 1/3 unique."""
    base = "\n".join(
        [
            "def add(a, b):",
            "    # add two values",
            "    return a + b",
            "",
            "def sub(a, b):",
            "    return a - b",
            "",
            "def mul(a, b):",
            "    return a * b",
        ]
    )
    different = "\n".join(
        [
            "class Parser:",
            "    def parse(self, text):",
            "        return text.split()",
        ]
    )
    near = base.replace("add two values", "add both values") + "\n# trailing"
    sources = {
        (1, 0, "ai"): base,
        (1, 1, "ai"): near,
        (1, 2, "human"): base,
        (1, 3, "human"): different,
    }
    return sources


def fixture_dataset() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "part": [1, 1, 1, 1],
            "row": [0, 1, 2, 3],
            "source_column": ["ai", "ai", "human", "human"],
            "split": ["train", "val", "test", "train"],
        }
    )


class NormalizationTests(unittest.TestCase):
    def test_whitespace_and_case_variant(self):
        left = variant_tokens("X  =  1\n# comment a")["ws"]
        right = variant_tokens("x = 1\n# comment b")["ws"]
        self.assertEqual(left[:3], right[:3])
        self.assertNotEqual(left, right)  # comments still part of the ws variant

    def test_code_variant_strips_comments_and_docstrings(self):
        left = variant_tokens('def f():\n    """doc a"""\n    # comment a\n    return 1\n')["code"]
        right = variant_tokens('def f():\n    """doc b"""\n    # comment b\n    return 1\n')["code"]
        self.assertEqual(left, right)
        different = variant_tokens("def f():\n    return 2\n")["code"]
        self.assertNotEqual(left, different)

    def test_code_variant_token_sequence_stable(self):
        first = variant_tokens("def f(x):\n    return x + 1\n")["code"]
        second = variant_tokens("def f(x):\n    return x + 1\n")["code"]
        self.assertEqual(first, second)


class ShingleMinHashTests(unittest.TestCase):
    def test_shingles_deterministic_and_equal_for_equal_tokens(self):
        tokens = variant_tokens("def f(x):\n    return x + 1\n")["ws"]
        first = shingle_hashes(tokens)
        second = shingle_hashes(list(tokens))
        np.testing.assert_array_equal(first, second)
        other = shingle_hashes(variant_tokens("class A:\n    pass\n")["ws"])
        self.assertFalse(np.array_equal(first, other))

    def test_minhash_signature_deterministic(self):
        shingles = shingle_hashes(variant_tokens("def f(x):\n    return x + 1\n")["ws"])
        first = minhash_signature(shingles)
        second = minhash_signature(shingles)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(first.shape, (64,))

    def test_jaccard(self):
        self.assertEqual(jaccard(np.array([1, 2, 3], dtype=np.uint32), np.array([1, 2, 3], dtype=np.uint32)), 1.0)
        self.assertEqual(jaccard(np.array([1, 2], dtype=np.uint32), np.array([3, 4], dtype=np.uint32)), 0.0)
        self.assertAlmostEqual(
            jaccard(np.array([1, 2, 3], dtype=np.uint32), np.array([2, 3, 4], dtype=np.uint32)),
            0.5,
        )


class NearDuplicateAnalysisTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dataset = fixture_dataset()
        self.sources = fixture_sources()
        self.result = analyze_near_duplicates(self.dataset, self.sources)

    def test_planted_identical_pair_found_across_splits(self):
        pairs = self.result["combined_cross_split_pairs"]["0.8"]
        self.assertEqual(pairs.get("test|train"), 1)  # rows 0 (train) and 2 (test)
        flags = self.result["flags"]
        keys = [tuple(key) for key in flags["keys"]]
        index = {key: position for position, key in enumerate(keys)}
        self.assertEqual(int(flags["near_dup_flag"][index[(1, 0, "ai")]]), 1)
        self.assertEqual(int(flags["near_dup_flag"][index[(1, 2, "human")]]), 1)
        self.assertEqual(int(flags["near_dup_flag_08"][index[(1, 0, "ai")]]), 1)
        # the near-dup (row 1) also leaks into the same cross-split cluster
        self.assertGreaterEqual(self.result["rows_with_cross_split_near_dup"], 2)

    def test_near_dup_flags_and_max_jaccard(self):
        flags = self.result["flags"]
        keys = [tuple(key) for key in flags["keys"]]
        index = {key: position for position, key in enumerate(keys)}
        self.assertEqual(int(flags["near_dup_flag"][index[(1, 0, "ai")]]), 1)
        self.assertEqual(int(flags["near_dup_flag"][index[(1, 2, "human")]]), 1)
        self.assertGreaterEqual(float(flags["near_dup_max_cross_jaccard"][index[(1, 0, "ai")]]), 0.8)
        self.assertEqual(int(flags["near_dup_flag"][index[(1, 3, "human")]]), 0)
        self.assertEqual(float(flags["near_dup_max_cross_jaccard"][index[(1, 3, "human")]]), 0.0)

    def test_deterministic(self):
        again = analyze_near_duplicates(self.dataset, self.sources)
        self.assertEqual(self.result["combined_cross_split_pairs"], again["combined_cross_split_pairs"])
        np.testing.assert_array_equal(
            self.result["flags"]["near_dup_max_cross_jaccard"],
            again["flags"]["near_dup_max_cross_jaccard"],
        )

    def test_examples_are_hashes_only(self):
        for example in self.result["examples_top_pairs"]:
            self.assertRegex(example["doc_hash_left"], r"^[0-9a-f]{16}$")
            self.assertRegex(example["doc_hash_right"], r"^[0-9a-f]{16}$")
            self.assertNotIn("def ", json.dumps(example))

    def test_same_split_pair_not_reported(self):
        dataset = fixture_dataset().iloc[[0, 2]].reset_index(drop=True)  # identical docs
        dataset["split"] = ["train", "train"]
        result = analyze_near_duplicates(dataset, self.sources)
        self.assertEqual(result["rows_with_cross_split_near_dup"], 0)
        self.assertTrue(
            all(value == 0 for value in result["combined_cross_split_pairs"]["0.8"].values())
        )

    def test_split_pair_row_counts(self):
        counts = self.result["split_pair_row_rows"]["train|test"][">=0.6"]
        self.assertEqual(counts["pairs"], 1)
        self.assertEqual(counts["rows_left"], 1)
        self.assertEqual(counts["rows_right"], 1)


class ParityTests(unittest.TestCase):
    def make_dump(self, version: str, rows: list[dict]) -> dict:
        return {
            "python_version": version,
            "feature_schema_version": "test",
            "feature_names": list(FEATURE_NAMES),
            "rows": rows,
        }

    def row(self, key, **values):
        vector = [0.0] * len(FEATURE_NAMES)
        for name, value in values.items():
            vector[list(FEATURE_NAMES).index(name)] = value
        return {"key": key, "values": vector, "error": None}

    def test_equal_dumps_with_nan_are_ok(self):
        rows = [self.row([1, 0, "ai"], loc=10.0, mean_complexity=float("nan"))]
        result = compare_parity(self.make_dump("3.14", rows), self.make_dump("3.12", rows))
        self.assertTrue(result["ok"])
        self.assertEqual(result["mismatch_count"], 0)

    def test_tolerance_and_mismatch(self):
        base = self.row([1, 0, "ai"], loc=10.0)
        same = self.row([1, 0, "ai"], loc=10.0 + 1e-12)
        self.assertTrue(compare_parity(self.make_dump("a", [base]), self.make_dump("b", [same]))["ok"])
        different = self.row([1, 0, "ai"], loc=10.0 + 1e-4)
        result = compare_parity(self.make_dump("a", [base]), self.make_dump("b", [different]))
        self.assertFalse(result["ok"])
        self.assertEqual(result["features_with_mismatch"], {"loc": 1})

    def test_nan_vs_value_is_mismatch(self):
        left = self.row([1, 0, "ai"], loc=float("nan"))
        right = self.row([1, 0, "ai"], loc=1.0)
        result = compare_parity(self.make_dump("a", [left]), self.make_dump("b", [right]))
        self.assertFalse(result["ok"])
        self.assertEqual(result["features_with_mismatch"], {"loc": 1})

    def test_missing_row_is_mismatch(self):
        rows = [self.row([1, 0, "ai"], loc=1.0)]
        self.assertTrue(compare_parity(self.make_dump("a", rows), self.make_dump("b", rows))["ok"])
        result = compare_parity(self.make_dump("a", rows), self.make_dump("b", []))
        self.assertFalse(result["ok"])
        self.assertEqual(result["rows_only_a"], [[1, 0, "ai"]])

    def test_parity_keys_selection_is_deterministic(self):
        dataset = fixture_dataset()
        first = select_parity_keys(dataset, limit=3)
        second = select_parity_keys(dataset, limit=3)
        self.assertEqual(first, second)
        self.assertLessEqual(len(first), 3)

    def test_missing_py312_marks_open(self):
        import pandas as pd

        result = run_parity_check(
            pd.read_parquet(config.DATASET_PARQUET) if config.DATASET_PARQUET.is_file() else fixture_dataset(),
            config.DATA_RAW,
            limit=2,
            py312_python=Path("/nonexistent/python3.12"),
            output_dir=Path(tempfile.mkdtemp()),
        )
        self.assertEqual(result["status"], "OPEN")

    @unittest.skipUnless(
        PARITY_VENV.is_file()
        and config.DATA_RAW.is_dir()
        and config.DATASET_PARQUET.is_file(),
        "python 3.12 venv, raw data or prepared dataset not available",
    )
    def test_real_parity_small_sample(self):
        dataset = pd.read_parquet(config.DATASET_PARQUET)
        result = run_parity_check(
            dataset,
            config.DATA_RAW,
            limit=4,
            py312_python=PARITY_VENV,
            output_dir=Path(tempfile.mkdtemp()),
        )
        self.assertIn(result["status"], {"ok", "mismatch"}, result)
        self.assertGreater(result["rows_compared"], 0)
        # numeric feature parity must be exact; the only known difference is the
        # interpreter-dependent analyzer failure on two surrogate-escape files
        self.assertEqual(result["features_with_mismatch"], {})
        self.assertEqual(result["max_abs_diff"], 0.0)
        for mismatch in result.get("row_error_mismatches", []):
            self.assertIn(mismatch["key"], [[3, 811, "ai"], [7, 529, "ai"]])


class PopulationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.make_fixture()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def make_fixture(self) -> None:
        keys = {
            "part": [1, 1, 1, 1, 1, 1],
            "row": [0, 1, 2, 3, 4, 5],
            "source_column": ["ai", "ai", "ai", "ai", "human", "ai"],
        }
        dataset = pd.DataFrame(
            {
                **keys,
                "split": ["train", "train", "val", "test", "train", "test"],
                "has_ai": [1, 0, 1, 0, 0, 1],
                "admissible_100k": [1, 1, 1, 0, 1, 0],
                "admissible_30k": [1, 1, 0, 0, 1, 0],
                "size_ok_100k": [1, 1, 1, 0, 1, 0],
                "size_ok_30k": [1, 1, 0, 0, 1, 0],
                "py312_ok": [1, 1, 1, 1, 1, 1],
                "sig_lines_ok": [1, 1, 1, 0, 1, 0],
                "ModelId": ["gpt-oss-120b", "gpt-oss-120b", "llama-3.3-70b",
                            "llama-3.3-70b", None, "llama-3.3-70b"],
                "size_bytes": [100, 200, 300, 400, 150, 250],
            }
        )
        flags = pd.DataFrame(
            {
                **keys,
                "generation_skip_suspect": [0, 0, 0, 1, 0, 1],
                "is_negative": [0, 1, 0, 1, 1, 0],
            }
        )
        features = pd.DataFrame(
            {
                **keys,
                **{name: [1.0, 2.0, 3.0, float("nan"), 5.0, 6.0] for name in FEATURE_NAMES},
            }
        )
        # all-NaN feature row: make row 3 all NaN
        for name in FEATURE_NAMES:
            features.loc[3, name] = float("nan")
        self.dataset_path = self.root / "dataset.parquet"
        self.flags_path = self.root / "flags.parquet"
        self.features_path = self.root / "features.parquet"
        dataset.to_parquet(self.dataset_path, index=False)
        flags.to_parquet(self.flags_path, index=False)
        features.to_parquet(self.features_path, index=False)
        self.output_path = self.root / "eval_population.parquet"

    def run_build(self):
        return build_eval_population(
            dataset_path=self.dataset_path,
            flags_path=self.flags_path,
            features_path=self.features_path,
            near_dup_result=None,
            output_path=self.output_path,
        )

    def test_population_flags_and_counts(self):
        summary = self.run_build()
        table = pd.read_parquet(self.output_path)
        self.assertEqual(len(table), 6)
        self.assertTrue((table["population_full"] == 1).all())
        self.assertEqual(int(table["population_admissible"].sum()), 4)
        self.assertEqual(int(table["population_clean"].sum()), 4)
        self.assertEqual(int(table["population_clean_available"].sum()), 4)
        self.assertEqual(int(table["features_nan"].sum()), 1)
        self.assertEqual(summary["populations"]["population_full"]["overall"]["n"], 6)
        self.assertEqual(summary["populations"]["population_admissible"]["overall"]["n"], 4)
        clean = summary["populations"]["population_clean"]["overall"]
        self.assertEqual(clean["n_pos"], 2)
        self.assertEqual(clean["n_neg"], 2)
        # prevalence per split
        self.assertEqual(
            summary["populations"]["population_full"]["by_split"]["train"]["pos_rate"], 1 / 3
        )
        self.assertEqual(summary["inadmissible_rows_by_split"], {"train": 0, "val": 0, "test": 2})
        self.assertEqual(summary["features_nan_rows_by_split"], {"train": 0, "val": 0, "test": 1})

    def test_no_raw_code_columns(self):
        self.run_build()
        table = pd.read_parquet(self.output_path)
        for column in table.columns:
            if table[column].dtype == object:
                for value in table[column].dropna().unique():
                    self.assertNotIn("\n", str(value))
        self.assertNotIn("code", " ".join(table.columns))

    def test_deterministic_output(self):
        self.run_build()
        first = pd.read_parquet(self.output_path)
        self.run_build()
        second = pd.read_parquet(self.output_path)
        pd.testing.assert_frame_equal(first, second)

    def test_recommendation_present(self):
        summary = self.run_build()
        self.assertEqual(summary["recommendation"]["headline"], "population_clean_available")
        self.assertEqual(summary["recommendation"]["supplementary"], "population_full")


class SourceLoadingTests(unittest.TestCase):
    def test_source_loading_uses_correct_columns(self):
        raw_dir = Path(config.DATA_RAW)
        if not raw_dir.is_dir():
            self.skipTest("raw data not available")
        dataset = pd.DataFrame(
            {
                "part": [1, 1],
                "row": [0, 1],
                "source_column": ["ai", "human"],
            }
        )
        # the actual raw row 1 is a human row in the dataset; only mapping is checked
        sources = load_dataset_sources(dataset, raw_dir)
        self.assertEqual(set(sources), {(1, 0, "ai"), (1, 1, "human")})
        self.assertIsInstance(sources[(1, 0, "ai")], str)


if __name__ == "__main__":
    unittest.main()
