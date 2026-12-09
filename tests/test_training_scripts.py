"""Unit tests for the training/evaluation scripts .

These tests are deliberately **synthetic and tiny**: they must run without
``data/processed/features_v2.parquet`` (which is produced by dataset-agent,
the training data) and without any optional model modules. They cover the shared helpers
in ``training/experiment_settings.py``: metrics, ECE/calibration, threshold
selection, the grouped calibration split, the Hurdle decomposition, ablation
math, subgroup helpers, append-safe ``metrics.json`` writing and the
dataset/features loading contract (with tmp parquet files).
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from code_review_assistant.ml.schema import FEATURE_NAMES
from training import experiment_settings as es


# ---------------------------------------------------------------------------
# Feature-set resolution
# ---------------------------------------------------------------------------
class TestFeatureSets(unittest.TestCase):
    def test_v1_semeval_v2_composition(self) -> None:
        self.assertEqual(len(es.V1_FEATURE_NAMES), 37)
        self.assertEqual(len(es.SEMEVAL_FEATURE_NAMES), 3)
        self.assertEqual(len(es.V2_FEATURE_NAMES), 43)
        self.assertEqual(
            es.V1_FEATURE_NAMES + es.SEMEVAL_FEATURE_NAMES + es.V2_FEATURE_NAMES[40:],
            es.V2_FEATURE_NAMES,
        )
        self.assertEqual(es.feature_set_names("v1_37"), es.V1_FEATURE_NAMES)
        self.assertEqual(es.feature_set_names("semeval_3"), es.SEMEVAL_FEATURE_NAMES)
        self.assertEqual(es.feature_set_names("v2_43"), FEATURE_NAMES)

    def test_unknown_feature_set_raises(self) -> None:
        with self.assertRaises(ValueError):
            es.feature_set_names("does-not-exist")


# ---------------------------------------------------------------------------
# Probability metrics
# ---------------------------------------------------------------------------
class TestProbabilityMetrics(unittest.TestCase):
    def test_ece_perfect_calibration_is_small(self) -> None:
        y = np.array([0, 0, 1, 1], dtype=float)
        p = np.array([0.001, 0.001, 0.999, 0.999])
        ece, bins = es.ece_score(y, p, n_bins=5)
        self.assertLess(ece, 0.01)
        self.assertTrue(bins)
        self.assertAlmostEqual(sum(row["weight"] for row in bins), 1.0, places=9)

    def test_ece_constant_miscalibrated(self) -> None:
        y = np.array([0, 0, 1, 1], dtype=float)
        p = np.full(4, 0.9)
        ece, _ = es.ece_score(y, p, n_bins=5)
        self.assertAlmostEqual(ece, abs(0.9 - 0.5), places=9)

    def test_ece_empty(self) -> None:
        ece, bins = es.ece_score([], [])
        self.assertTrue(np.isnan(ece))
        self.assertEqual(bins, [])

    def test_select_threshold_max_f1_and_constant(self) -> None:
        y = np.array([0, 0, 1, 1])
        p = np.array([0.1, 0.4, 0.6, 0.9])
        self.assertAlmostEqual(es.select_threshold(y, p, "max_f1"), 0.6)
        self.assertEqual(es.select_threshold(y, p, "0.5"), 0.5)
        self.assertTrue(np.isfinite(es.select_threshold(y, p, "youden")))

    def test_binary_metrics_perfect_separation(self) -> None:
        y = np.array([0, 0, 1, 1])
        p = np.array([0.1, 0.4, 0.6, 0.9])
        metrics = es.binary_metrics(y, p)
        self.assertAlmostEqual(metrics["roc_auc"], 1.0)
        self.assertAlmostEqual(metrics["pr_auc"], 1.0)
        self.assertAlmostEqual(metrics["pr_auc_baseline"], 0.5)
        self.assertAlmostEqual(metrics["pr_auc_uplift"], 0.5)
        self.assertAlmostEqual(metrics["prevalence"], 0.5)
        self.assertAlmostEqual(metrics["threshold"], 0.6)
        self.assertAlmostEqual(metrics["f1"], 1.0)
        self.assertEqual(metrics["confusion_matrix"], {"tp": 2, "fp": 0, "tn": 2, "fn": 0})
        self.assertGreater(metrics["log_loss"], 0.0)
        # the result must be JSON-serialisable (plain Python floats/ints only)
        json.dumps(metrics)

    def test_binary_metrics_single_class_is_nan_but_finite_brier(self) -> None:
        metrics = es.binary_metrics(np.zeros(5), np.full(5, 0.2))
        self.assertTrue(np.isnan(metrics["roc_auc"]))
        self.assertTrue(np.isnan(metrics["pr_auc"]))
        self.assertTrue(np.isfinite(metrics["brier"]))
        json.dumps(metrics)

    def test_calibration_slope_near_one_for_guessed_probabilities(self) -> None:
        rng = np.random.default_rng(7)
        p = rng.uniform(0.05, 0.95, size=4000)
        y = (rng.uniform(size=p.size) < p).astype(int)
        slope, intercept = es.calibration_slope_intercept(y, p)
        self.assertTrue(0.7 < slope < 1.3, slope)
        self.assertTrue(abs(intercept) < 0.15, intercept)

    def test_calibration_slope_single_class_nan(self) -> None:
        slope, intercept = es.calibration_slope_intercept(np.zeros(3), np.full(3, 0.5))
        self.assertTrue(np.isnan(slope) and np.isnan(intercept))


# ---------------------------------------------------------------------------
# Regression metrics and Hurdle decomposition
# ---------------------------------------------------------------------------
class TestRegressionAndHurdle(unittest.TestCase):
    def test_regression_metrics_identity(self) -> None:
        y = np.array([0.0, 0.5, 1.0])
        metrics = es.regression_metrics(y, y)
        self.assertAlmostEqual(metrics["mae"], 0.0)
        self.assertAlmostEqual(metrics["mse"], 0.0)
        self.assertAlmostEqual(metrics["r2"], 1.0)
        self.assertAlmostEqual(metrics["std_ratio"], 1.0)
        self.assertAlmostEqual(metrics["residual_mean"], 0.0)
        self.assertEqual(metrics["n_unique_predictions"], 3)

    def test_regression_metrics_constant_target_has_nan_r2(self) -> None:
        y = np.full(4, 0.3)
        metrics = es.regression_metrics(y, np.full(4, 0.3))
        self.assertTrue(np.isnan(metrics["r2"]))
        self.assertAlmostEqual(metrics["mae"], 0.0)

    def test_decomposition_identity_and_zero_case(self) -> None:
        y = np.array([0.0, 0.0, 0.5, 1.0])
        p = np.array([0.2, 0.9, 0.8, 1.0])
        r = np.array([0.3, 0.3, 0.6, 0.9])
        result = es.hurdle_decomposition(y, p, r)
        self.assertLess(result["identity_max_abs_error"], 1e-12)
        # q - y == E_cls + E_reg is checked by the helper above; check sums:
        self.assertAlmostEqual(result["n"], 4)
        # for y=0, E_reg == 0 and the error equals r*(p-0)
        self.assertAlmostEqual(result["mae_zeros"], np.mean([abs(0.3 * 0.2), abs(0.3 * 0.9)]))
        # for positives the regressor term is z*(r-y); zeros contribute 0, so
        # the mean is taken over all rows (not only over the positive subset)
        expected_reg = np.mean([0.0, 0.0, abs(0.6 - 0.5), abs(0.9 - 1.0)])
        self.assertAlmostEqual(result["mae_regressor_term"], expected_reg)

    def test_hurdle_ablations(self) -> None:
        y = np.array([0.0, 0.5, 1.0])
        p = np.array([0.1, 0.8, 0.9])
        r = np.array([0.2, 0.6, 0.8])
        ablations = es.hurdle_ablations(y, p, r, positive_mean=0.5)
        self.assertEqual(
            set(ablations), {"p_times_mean", "r_only", "full_hurdle", "oracle_p"}
        )
        full = ablations["full_hurdle"]
        self.assertAlmostEqual(full["mae"], float(np.mean(np.abs(y - p * r))))
        oracle = ablations["oracle_p"]
        expected = np.clip((y > 0).astype(float) * r, 0.0, 1.0)
        self.assertAlmostEqual(oracle["mae"], float(np.mean(np.abs(y - expected))))

    def test_delta_with_ci_deterministic_and_finite(self) -> None:
        rng = np.random.default_rng(3)
        y = rng.uniform(0, 1, size=60)
        groups = np.repeat(np.arange(12), 5)
        good = np.clip(y + rng.normal(0, 0.1, size=60), 0, 1)
        bad = np.full(60, y.mean())
        first = es.delta_with_ci(y, good, bad, groups, lambda a, b: float(np.mean(np.abs(a - b))),
                                 n_boot=30)
        second = es.delta_with_ci(y, good, bad, groups, lambda a, b: float(np.mean(np.abs(a - b))),
                                  n_boot=30)
        self.assertEqual(first, second)
        self.assertLess(first["delta"], 0.0)  # MAE(good) - MAE(bad) < 0
        self.assertLessEqual(first["ci_low"], first["ci_high"])


# ---------------------------------------------------------------------------
# Subgroups
# ---------------------------------------------------------------------------
class TestSubgroups(unittest.TestCase):
    def test_low_ratio_masks(self) -> None:
        frame = pd.DataFrame({"ai_ratio": [0.0, 0.005, 0.02, 0.07, 0.5]})
        masks = es.low_ratio_masks(frame)
        self.assertTrue(masks["ai_ratio_lt_1pct"][0])
        self.assertTrue(masks["ai_ratio_lt_1pct"][1])
        self.assertFalse(masks["ai_ratio_lt_1pct"][2])
        self.assertTrue(masks["ai_ratio_lt_5pct"][2])
        self.assertFalse(masks["ai_ratio_lt_5pct"][3])
        self.assertTrue(masks["ai_ratio_lt_10pct"][3])
        self.assertFalse(masks["ai_ratio_lt_10pct"][4])

    def test_size_buckets(self) -> None:
        frame = pd.DataFrame({"size_bytes": [1000, 50_000, 200_000]})
        labels = es.size_bucket_labels(frame)
        self.assertEqual(list(labels), ["small_le_30k", "medium_30_100k", "large_gt_100k"])

    def test_repo_holdout_summary_handles_pure_repos(self) -> None:
        y = np.array([0, 1, 0, 1, 1, 0, 0, 1] * 5)
        p = np.linspace(0.05, 0.95, y.size)
        repos = np.array(["a"] * 8 + ["b"] * 8 + ["c"] * 8 + ["d"] * 8 + ["e"] * 8)
        summary = es.repo_holdout_summary(y, p, repos, min_rows=5)
        self.assertEqual(summary["n_repos_evaluated"], 5)
        self.assertIn("leave_top_k_repos_out", summary)
        self.assertTrue(np.isfinite(summary["mean_repo_roc_auc"]))


# ---------------------------------------------------------------------------
# Grouped calibration split
# ---------------------------------------------------------------------------
class TestCalibrationSplit(unittest.TestCase):
    @staticmethod
    def _frame() -> pd.DataFrame:
        rows = []
        for group in range(20):
            for _ in range(2):
                rows.append(
                    {
                        "group_id": group,
                        "split": "train",
                        "has_ai": group % 2,
                    }
                )
        return pd.DataFrame(rows)

    def test_split_is_group_disjoint_and_reproducible(self) -> None:
        frame = self._frame()
        first = es.make_calibration_split(frame, fraction=0.2, random_state=42)
        second = es.make_calibration_split(frame, fraction=0.2, random_state=42)
        self.assertEqual(np.unique(first.calibration_groups).size, 4)
        self.assertEqual(np.unique(first.fit_groups).size, 16)
        self.assertTrue(set(first.fit_groups).isdisjoint(set(first.calibration_groups)))
        np.testing.assert_array_equal(first.fit_indices, second.fit_indices)
        np.testing.assert_array_equal(
            first.calibration_indices, second.calibration_indices
        )
        self.assertEqual(len(first.fit_indices) + len(first.calibration_indices), len(frame))
        calibration = frame.loc[first.calibration_indices, "has_ai"].to_numpy()
        self.assertEqual(np.unique(calibration).size, 2)

    def test_invalid_fraction(self) -> None:
        with self.assertRaises(ValueError):
            es.make_calibration_split(self._frame(), fraction=0.0)


# ---------------------------------------------------------------------------
# metrics.json append-safety
# ---------------------------------------------------------------------------
class TestMetricsArtifacts(unittest.TestCase):
    def test_append_is_append_only_and_preserves_existing_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            metrics_path = tmp_path / "metrics.json"
            runs_dir = tmp_path / "runs"
            metrics_path.write_text(
                json.dumps({"history": [{"stage": "dataset"}], "custom": {"keep": True}}),
                encoding="utf-8",
            )
            first = es.append_metrics(
                run_id="run-1",
                stage="classifier",
                summary={"mae": 0.1},
                payload={"metrics_val": {"mae": 0.1}},
                metrics_path=metrics_path,
                runs_dir=runs_dir,
            )
            second = es.append_metrics(
                run_id="run-2",
                stage="regressor",
                summary={"mae": 0.2},
                payload={"metrics_val": {"mae": 0.2}},
                metrics_path=metrics_path,
                runs_dir=runs_dir,
            )
            data = json.loads(metrics_path.read_text(encoding="utf-8"))
            self.assertEqual(data["custom"], {"keep": True})
            self.assertEqual(len(data["history"]), 3)
            self.assertEqual(set(data["runs"]), {"run-1", "run-2"})
            self.assertTrue(first.is_file() and second.is_file())
            run_payload = json.loads(second.read_text(encoding="utf-8"))
            self.assertEqual(run_payload["stage"], "regressor")
            self.assertEqual(run_payload["summary"]["mae"], 0.2)

    def test_latest_run_id_filters_by_stage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runs_dir = Path(tmp)
            metrics_path = Path(tmp) / "metrics.json"
            es.append_metrics(
                run_id="c-run", stage="classifier", summary={}, payload={},
                metrics_path=metrics_path, runs_dir=runs_dir,
            )
            es.append_metrics(
                run_id="r-run", stage="regressor", summary={}, payload={},
                metrics_path=metrics_path, runs_dir=runs_dir,
            )
            self.assertEqual(es.latest_run_id("classifier", runs_dir=runs_dir), "c-run")
            self.assertEqual(es.latest_run_id("regressor", runs_dir=runs_dir), "r-run")
            with self.assertRaises(FileNotFoundError):
                es.latest_run_id("hurdle", runs_dir=runs_dir)


# ---------------------------------------------------------------------------
# Data loading contract (tmp parquet, no real dataset)
# ---------------------------------------------------------------------------
def _synthetic_dataset_and_features():
    rows = []
    for index in range(6):
        rows.append(
            {
                "part": 1,
                "row": index,
                "source_column": "ai" if index % 2 == 0 else "human",
                "in_v1": 1 if index < 4 else 0,
                "in_v2_no_dup": 1,
                "has_ai": index % 2,
                "ai_ratio": 0.0 if index % 2 else 0.5,
                "group_id": index % 3,
                "split": "train" if index < 3 else ("val" if index < 5 else "test"),
                "ModelId": None if index % 2 else "gpt-oss-120b",
                "repo": f"owner/repo{index % 3}",
                "size_bytes": 1000 * (index + 1),
                "admissible_100k": 1 if index != 5 else 0,
                "admissible_30k": 1 if index == 0 else 0,
            }
        )
    dataset = pd.DataFrame(rows)
    rng = np.random.default_rng(0)
    features = pd.DataFrame(
        {
            "part": dataset["part"],
            "row": dataset["row"],
            "source_column": dataset["source_column"],
        }
    )
    for name in FEATURE_NAMES:
        features[name] = rng.normal(size=len(dataset))
    # preserve a NaN: the schema policy is "NaN = uncomputable"
    features.loc[0, FEATURE_NAMES[0]] = np.nan
    return dataset, features


class TestDataLoading(unittest.TestCase):
    def test_load_with_variant_filter_and_nan_preserved(self) -> None:
        dataset, features = _synthetic_dataset_and_features()
        with tempfile.TemporaryDirectory() as tmp:
            dataset_path = Path(tmp) / "dataset.parquet"
            features_path = Path(tmp) / "features_v2.parquet"
            dataset.to_parquet(dataset_path, index=False)
            features.to_parquet(features_path, index=False)
            frame, names = es.load_experiment_frame(
                variant="v1",
                filter_name="none",
                dataset_path=dataset_path,
                features_path=features_path,
            )
            self.assertEqual(len(frame), 4)  # in_v1 == 1
            self.assertEqual(names, list(FEATURE_NAMES))
            matrix = es.feature_matrix(frame, names)
            self.assertEqual(matrix.shape, (4, 43))
            self.assertTrue(np.isnan(matrix[0, 0]))
            frame_v2, _ = es.load_experiment_frame(
                variant="v2_no_dup",
                filter_name="admissible_100k",
                dataset_path=dataset_path,
                features_path=features_path,
            )
            self.assertEqual(len(frame_v2), 5)  # one row excluded by the filter
            frame_30k, _ = es.load_experiment_frame(
                variant="v2_no_dup",
                filter_name="admissible_30k",
                dataset_path=dataset_path,
                features_path=features_path,
            )
            self.assertEqual(len(frame_30k), 1)

    def test_missing_feature_column_raises(self) -> None:
        dataset, features = _synthetic_dataset_and_features()
        features = features.drop(columns=[FEATURE_NAMES[5]])
        with tempfile.TemporaryDirectory() as tmp:
            dataset_path = Path(tmp) / "dataset.parquet"
            features_path = Path(tmp) / "features_v2.parquet"
            dataset.to_parquet(dataset_path, index=False)
            features.to_parquet(features_path, index=False)
            with self.assertRaises(es.MissingDependencyError):
                es.load_experiment_frame(
                    dataset_path=dataset_path, features_path=features_path
                )

    def test_alignment_mismatch_raises(self) -> None:
        dataset, features = _synthetic_dataset_and_features()
        # drop a feature row so one dataset row cannot be matched by the inner join
        features = features.iloc[1:].reset_index(drop=True)
        with tempfile.TemporaryDirectory() as tmp:
            dataset_path = Path(tmp) / "dataset.parquet"
            features_path = Path(tmp) / "features_v2.parquet"
            dataset.to_parquet(dataset_path, index=False)
            features.to_parquet(features_path, index=False)
            with self.assertRaises(RuntimeError):
                es.load_experiment_frame(
                    dataset_path=dataset_path, features_path=features_path
                )

    def test_require_data_files_reports_missing_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(es.MissingDependencyError) as context:
                es.require_data_files(
                    features_path=Path(tmp) / "features_v2.parquet",
                    dataset_path=Path(tmp) / "dataset.parquet",
                )
            self.assertIn("features_v2.parquet", str(context.exception))


# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------
class TestMisc(unittest.TestCase):
    def test_schema_metadata(self) -> None:
        metadata = es.schema_metadata()
        self.assertEqual(metadata["n_features"], 43)
        self.assertEqual(metadata["feature_names"], list(FEATURE_NAMES))
        self.assertEqual(len(metadata["feature_schema_hash"]), 64)

    def test_new_run_id_is_usable(self) -> None:
        run_id = es.new_run_id("K2", "v2", "v1_37")
        self.assertTrue(run_id.startswith("K2-v2-v1_37-"))
        self.assertNotIn(" ", run_id)

    def test_binary_metrics_log_loss_matches_sklearn(self) -> None:
        y = np.array([0, 1, 1, 0])
        p = np.array([0.2, 0.8, 0.6, 0.4])
        metrics = es.binary_metrics(y, p)
        self.assertAlmostEqual(metrics["log_loss"], log_loss(y, p, labels=[0, 1]))



# ===========================================================================
# the validation protocol additions: frozen config, one-shot, final-threshold prohibition,
# LOMM positives filter, convergence abort, finalize metadata contract
# ===========================================================================
import json as _json
from dataclasses import replace as _dataclass_replace
from unittest import mock

import joblib as _joblib

from training import frozen_config as _frozen
from training import evaluate as _evaluate
from training import finalize_model as _finalize
from training import train_classifier as _train_classifier
from training import train_regressor as _train_regressor
from code_review_assistant.ml.schema import (
    FEATURE_NAMES as _FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION as _FEATURE_SCHEMA_VERSION,
    schema_hash as _schema_hash,
)


def _make_synthetic_frozen_config(tmp: Path):
    dataset = tmp / "dataset.parquet"
    split = tmp / "split_v1.json"
    features = tmp / "features_v2.parquet"
    population = tmp / "eval_population.parquet"
    models_dir = tmp / "models"
    models_dir.mkdir(exist_ok=True)
    dataset.write_bytes(b"dataset-bytes")
    split.write_text("{}", encoding="utf-8")
    features.write_bytes(b"features-bytes")
    population.write_bytes(b"population-bytes")
    classifier = models_dir / "classifier.joblib"
    regressor = models_dir / "regressor.joblib"
    metadata = models_dir / "metadata.json"
    _joblib.dump({"model": "classifier"}, classifier)
    _joblib.dump({"model": "regressor"}, regressor)
    metadata.write_text("{}", encoding="utf-8")
    lomm_path = tmp / "synthetic-lomm.json"
    lomm_path.write_text(_json.dumps({"stage": "canonical_lomm", "summary": {
        "classifier_ci": {"roc_auc": {"n_boot": 2000}},
        "regressor_ci": {"mae": {"n_boot": 2000}},
        "hurdle_ci": {"mae": {"n_boot": 2000}}}}))
    return _frozen.FrozenConfig(
        schema_version=_frozen.FROZEN_CONFIG_SCHEMA_VERSION,
        created_at="2026-01-01T00:00:00+00:00",
        classifier_run="K-run",
        regressor_run="R-run",
        classifier_artifact=str(classifier),
        classifier_artifact_sha256=_frozen.file_sha256(classifier),
        regressor_artifact=str(regressor),
        regressor_artifact_sha256=_frozen.file_sha256(regressor),
        dataset_path=str(dataset),
        dataset_sha256=_frozen.file_sha256(dataset),
        features_path=str(features),
        features_sha256=_frozen.file_sha256(features),
        eval_population_path=str(population),
        eval_population_sha256=_frozen.file_sha256(population),
        split_manifest=str(split),
        split_sha256=_frozen.file_sha256(split),
        models_dir=str(models_dir),
        metadata_artifact=str(metadata),
        metadata_sha256=_frozen.file_sha256(metadata),
        headline_population="clean_available",
        bootstrap_n=2000,
        feature_set="v2_43",
        feature_schema_version=_FEATURE_SCHEMA_VERSION,
        feature_schema_hash=_schema_hash(),
        feature_names=tuple(_FEATURE_NAMES),
        filter="none",
        population="v2_no_dup/none",
        threshold=0.4447,
        calibration="none",
        class_weight=None,
        classifier_hyperparams={"classifier__C": 1.0, "classifier__penalty": "l1"},
        regressor_alpha=0.0,
        random_seed=42,
        dependencies={"scikit_learn": "1.9.1", "numpy": "2.5.5",
                      "scipy": "1.18.1", "pandas": "3.1.2", "joblib": "1.6.0",
                      "python": "3.14.6"},
        lomm_runs=(str(lomm_path.with_suffix("")),),
        sealed=True,
        lomm_hashes={str(lomm_path.with_suffix("")): _frozen.file_sha256(lomm_path)},
    )


class TestFrozenConfig(unittest.TestCase):
    def test_roundtrip_and_save_load(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_synthetic_frozen_config(Path(tmp))
            path = cfg.save(Path(tmp) / "frozen.json")
            loaded = _frozen.load_frozen_config(path)
            self.assertEqual(loaded.sha256(), cfg.sha256())
            self.assertEqual(loaded.threshold, cfg.threshold)
            _frozen.validate_frozen_config(loaded, check_environment=False)

    def test_artifact_hash_mismatch_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_synthetic_frozen_config(Path(tmp))
            Path(cfg.regressor_artifact).write_bytes(b"tampered")
            with self.assertRaises(_frozen.FrozenConfigError):
                _frozen.validate_frozen_config(cfg, check_environment=False)

    def test_dataset_hash_mismatch_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_synthetic_frozen_config(Path(tmp))
            Path(cfg.dataset_path).write_bytes(b"different")
            with self.assertRaises(_frozen.FrozenConfigError):
                _frozen.validate_frozen_config(cfg, check_environment=False)

    def test_schema_and_threshold_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_synthetic_frozen_config(Path(tmp))
            with self.assertRaises(_frozen.FrozenConfigError):
                _frozen.validate_frozen_config(
                    _dataclass_replace(cfg, feature_schema_hash="0" * 64),
                    check_environment=False,
                )
            with self.assertRaises(_frozen.FrozenConfigError):
                _frozen.validate_frozen_config(
                    _dataclass_replace(cfg, threshold=1.5), check_environment=False
                )

    def test_dependency_mismatch_rejected_when_checked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_synthetic_frozen_config(Path(tmp))
            broken = _dataclass_replace(
                cfg,
                dependencies={"scikit_learn": "0.0.0", "numpy": "0.0.0",
                              "scipy": "0.0.0", "pandas": "0.0.0", "joblib": "0.0.0"},
            )
            with self.assertRaises(_frozen.FrozenConfigError):
                _frozen.validate_frozen_config(broken, check_environment=True)


class TestOneShotFinalState(unittest.TestCase):
    def test_second_final_refused_and_force_allows_new_version(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_synthetic_frozen_config(Path(tmp))
            state_path = Path(tmp) / "final_evaluation.json"
            state = _frozen.claim_final_state(cfg, path=state_path)
            self.assertEqual(state["version"], 1)
            _frozen.write_final_state(state, state_path)
            with self.assertRaises(_frozen.FrozenConfigError):
                _frozen.claim_final_state(cfg, path=state_path)
            forced = _frozen.claim_final_state(cfg, path=state_path, force_new_version=True)
            self.assertEqual(forced["version"], 2)
            self.assertEqual(len(forced["history"]), 1)


class TestFinalThresholdProhibition(unittest.TestCase):
    def test_final_metrics_never_optimise_threshold(self) -> None:
        import numpy as np

        z = np.array([0, 0, 1, 1, 0, 1])
        p = np.array([0.1, 0.2, 0.8, 0.9, 0.3, 0.7])
        with mock.patch.object(es, "select_threshold", side_effect=AssertionError(
                "threshold optimisation is forbidden on the final split")):
            metrics = _evaluate._final_classifier_metrics(
                z, p, frozen_threshold=0.42, include_policy_thresholds=False
            )
        self.assertAlmostEqual(metrics["threshold"], 0.42)
        self.assertEqual(metrics["thresholds"], {"frozen": 0.42})
        self.assertEqual(metrics["threshold_source"], "frozen_config")

    def test_complete_acceptance_report_keys(self) -> None:
        import numpy as np

        frame = pd.DataFrame({
            "has_ai": [0, 0, 1, 1, 0, 1, 1, 0],
            "ai_ratio": [0.0, 0.0, 0.1, 0.3, 0.0, 0.2, 0.05, 0.0],
            "ModelId": ["m1"] * 8,
            "repo": ["r1"] * 4 + ["r2"] * 4,
            "group_id": [0, 1, 2, 3, 4, 5, 6, 7],
            "split": ["test"] * 8,
            "size_bytes": [1000] * 8,
        })
        train_val = pd.DataFrame({
            "has_ai": [0, 1, 1, 0],
            "ai_ratio": [0.0, 0.2, 0.4, 0.0],
            "group_id": [10, 11, 12, 13],
            "split": ["train", "train", "val", "val"],
        })
        p = np.array([0.1, 0.2, 0.9, 0.8, 0.2, 0.7, 0.6, 0.1])
        r = np.array([0.1, 0.2, 0.3, 0.4, 0.1, 0.2, 0.3, 0.1])
        q = np.clip(p * r, 0, 1)
        classifier_report = _evaluate._final_classifier_report(
            frame, p, frozen_threshold=0.5, n_boot=5
        )
        self.assertTrue({"metrics", "ci", "subgroups", "baselines"} <= set(classifier_report))
        regressor_report = _evaluate._final_regressor_report(
            frame, r, train_val=train_val, n_boot=5
        )
        self.assertTrue({"metrics", "baselines", "bias_ci", "ci", "buckets"}
                        <= set(regressor_report))
        hurdle_report = _evaluate._final_hurdle_report(
            frame, frame["ai_ratio"].to_numpy(float), p, r, q,
            train_val=train_val, n_boot=5,
        )
        self.assertTrue({"metrics", "ci", "baselines", "ablations", "decomposition",
                         "subgroups"} <= set(hurdle_report))
        gates_a = es.acceptance_classifier(
            classifier_report["metrics"], baselines=classifier_report["baselines"],
            subgroups=classifier_report["subgroups"], lomm={}, population="test",
        )
        gates_b = es.acceptance_regressor(
            regressor_report["metrics"],
            baselines={**regressor_report["baselines"], "bias_ci": regressor_report["bias_ci"]},
            lomm={}, population="test positives",
        )
        gates_c = es.acceptance_hurdle(
            hurdle_report["metrics"], baselines=hurdle_report["baselines"],
            ablations=hurdle_report["ablations"], lomm={}, population="test",
        )
        gates_d = es.acceptance_integration(
            artifacts_ok=True, threshold_frozen=True, schema_ok=True,
            dependencies_ok=True, metadata_present=False, population="integration",
        )
        self.assertTrue(all(gate["id"].startswith("A") for gate in gates_a))
        self.assertTrue(all(gate["id"].startswith("B") for gate in gates_b))
        self.assertTrue(all(gate["id"].startswith("C") for gate in gates_c))
        self.assertTrue(all(gate["id"].startswith("D") for gate in gates_d))
        self.assertTrue(all("passed" in gate and "value" in gate for gate in gates_a))


class TestPositiveOnlyLomm(unittest.TestCase):
    def test_lomm_regressor_trains_on_positives_only(self) -> None:
        import numpy as np

        rows = []
        for group in range(6):
            for model in ("m1", "m2"):
                has_ai = 1 if group < 4 else 0
                rows.append({
                    "group_id": group,
                    "split": "train" if group < 4 else "val",
                    "ModelId": model,
                    "has_ai": has_ai,
                    "ai_ratio": 0.1 + 0.05 * group if has_ai else 0.99,
                })
        frame = pd.DataFrame(rows)
        for name in _FEATURE_NAMES:
            frame[name] = 1.0
        captured: list[np.ndarray] = []

        class FakeRegressor:
            converged = True
            loss_ = 1.0
            bce_ = 1.0
            message_ = "ok"
            n_iter_ = 1

            def fit(self, X, y):
                captured.append(np.asarray(y, dtype=float))
                return self

            def predict(self, X):
                return np.full(len(X), 0.2)

        with mock.patch.object(_train_regressor, "build_fractional_pipeline",
                               return_value=FakeRegressor()):
            result = _train_regressor.run_lomm(
                frame, _FEATURE_NAMES, alpha=0.0, n_boot=0
            )
        self.assertTrue(result)
        for values in captured:
            self.assertTrue(np.all(values >= 0.1), "negatives leaked into LOMM training")
            self.assertTrue(np.all(values < 0.99), "negative ai_ratio=0.99 leaked")


class TestConvergenceAbort(unittest.TestCase):
    def test_regressor_convergence_abort(self) -> None:
        class Fake:
            converged = False
            message_ = "max iterations"
            n_iter_ = 10

        with self.assertRaises(_train_regressor.ConvergenceError):
            _train_regressor.require_regressor_convergence(Fake(), context="test")

    def test_classifier_search_abort(self) -> None:
        class FakeSearch:
            best_estimator_ = None
            cv_results_ = {"mean_test_score": [float("nan")]}

        with self.assertRaises(_train_classifier.ConvergenceError):
            _train_classifier.require_classifier_convergence(
                FakeSearch(), [], context="test"
            )


class TestFinalizeMetadataContract(unittest.TestCase):
    def test_metadata_matches_predictor_contract(self) -> None:
        metadata = _finalize.build_model_metadata(
            calibration="none",
            dependencies={"scikit_learn": "1.9.1", "numpy": "2.5.5",
                          "joblib": "1.6.0", "python": "3.14.6"},
            metrics={"val_auc": 0.7071},
        )
        from code_review_assistant.ml import predictor as predictor_module

        required = set(predictor_module._METADATA_REQUIRED_KEYS)  # noqa: SLF001
        self.assertTrue(required <= set(metadata))
        self.assertEqual(metadata["feature_schema_version"], _FEATURE_SCHEMA_VERSION)
        self.assertEqual(metadata["feature_schema_hash"], _schema_hash())
        self.assertEqual(metadata["feature_names"], list(_FEATURE_NAMES))
        self.assertEqual(metadata["classifier"]["artifact"], "classifier.joblib")
        self.assertEqual(metadata["regressor"]["artifact"], "regressor.joblib")
        self.assertEqual(metadata["classifier"]["calibration"], "none")
        self.assertEqual(metadata["artifact_schema_version"], "1")
        self.assertEqual(metadata["classifier"]["model_version"],
                         predictor_module.CLASSIFIER_MODEL_VERSION)
        self.assertTrue({"scikit_learn", "numpy", "joblib"} <= set(metadata["dependencies"]))

    def test_unsupported_calibration_rejected(self) -> None:
        with self.assertRaises(_finalize.FinalizeError):
            _finalize.build_model_metadata(calibration="magic", dependencies={
                "scikit_learn": "1.9.1", "numpy": "2.5.5", "joblib": "1.6.0"})


class TestClassifierParamFallback(unittest.TestCase):
    def test_both_step_prefixes(self) -> None:
        self.assertEqual(es.classifier_param_value({"clf__C": 2.0}, "C"), 2.0)
        self.assertEqual(es.classifier_param_value({"classifier__C": 3.0}, "C"), 3.0)
        self.assertEqual(es.classifier_param_value({}, "C", 1.0), 1.0)


# ===========================================================================
# the validation protocol: durable one-shot, continuous calibration, full gates, production path
# ===========================================================================
class TestDurableFinalState(unittest.TestCase):
    def test_exclusive_claim_blocks_second_and_failed_is_terminal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_synthetic_frozen_config(Path(tmp))
            state_path = Path(tmp) / "final_evaluation.json"
            state = _frozen.claim_final_state_exclusive(cfg, path=state_path)
            self.assertEqual(state["status"], "claimed")
            with self.assertRaises(_frozen.FrozenConfigError):
                _frozen.claim_final_state_exclusive(cfg, path=state_path)
            _frozen.fail_final_state(state_path, RuntimeError("boom"))
            self.assertEqual(_frozen.load_final_state(state_path)["status"], "failed")
            with self.assertRaises(_frozen.FrozenConfigError):
                _frozen.claim_final_state_exclusive(cfg, path=state_path)
            forced = _frozen.claim_final_state_exclusive(cfg, path=state_path,
                                                         force_new_version=True)
            self.assertEqual(forced["version"], 2)
            self.assertEqual(forced["history"][-1]["status"], "failed")


class TestContinuousCalibration(unittest.TestCase):
    def test_continuous_slope_never_casts_to_binary(self) -> None:
        y = np.array([0.05, 0.08, 0.12, 0.2, 0.25, 0.35])  # all would cast to 0
        pred = np.array([0.04, 0.09, 0.11, 0.22, 0.24, 0.33])
        calibration = es.continuous_calibration(y, pred)
        self.assertTrue(np.isfinite(calibration["slope"]))
        self.assertTrue(np.isfinite(calibration["intercept"]))
        self.assertTrue(np.isfinite(calibration["ece"]))
        self.assertTrue(abs(calibration["residual_bias"]) < 0.02)
        self.assertGreater(calibration["r2"], 0.95)
        self.assertTrue(calibration["reliability_bins"])

    def test_paired_bootstrap_delta_returns_paired_ci(self) -> None:
        rng = np.random.default_rng(0)
        y = rng.uniform(0, 1, size=40)
        groups = np.repeat(np.arange(10), 4)
        good = np.clip(y + rng.normal(0, 0.05, size=40), 0, 1)
        bad = np.full(40, 0.5)
        delta = es.paired_bootstrap_delta(
            y, bad, good, groups, lambda a, b: float(np.mean(np.abs(a - b))),
            n_boot=50)
        self.assertGreater(delta["delta"], 0)  # baseline MAE worse than model
        self.assertEqual(delta["n_boot"], 50)


class TestFullGateStatuses(unittest.TestCase):
    def test_gates_emit_pass_fail_unknown_with_evidence(self) -> None:
        metrics = {"roc_auc": 0.71, "pr_auc": 0.80, "pr_auc_uplift": 0.16,
                   "brier": 0.20, "log_loss": 0.59, "ece": 0.03,
                   "calibration_slope": 1.0, "spearman": 0.55, "std_ratio": 0.5,
                   "r2": 0.3, "mae": 0.15}
        baselines = {"prevalence": 0.64, "mean_bias": 0.01, "const_mean_mae": 0.17,
                     "const_median_mae": 0.168, "dummy_mean_mae": 0.18,
                     "dummy_median_mae": 0.176}
        evidence_common = {"threshold_frozen": True, "selection_val_only": True}
        subgroups = {name: {"roc_auc": 0.65, "recall": 0.8}
                     for name in ("ai_ratio_lt_1pct", "ai_ratio_lt_5pct", "ai_ratio_lt_10pct")}
        lomm = {
            "m1": {"classifier_roc_auc": 0.66, "regressor_mae": 0.15,
                   "const_median_mae": 0.17, "hurdle_mae": 0.16,
                   "dummy_median_mae": 0.18},
            "m2": {"classifier_roc_auc": 0.67, "regressor_mae": 0.14,
                   "const_median_mae": 0.17, "hurdle_mae": 0.15,
                   "dummy_median_mae": 0.18},
            "m3": {"classifier_roc_auc": 0.55, "regressor_mae": 0.18,
                   "const_median_mae": 0.17, "hurdle_mae": 0.19,
                   "dummy_median_mae": 0.18},
        }
        gates_a = es.acceptance_classifier(
            metrics, baselines=baselines, subgroups=subgroups, lomm=lomm, population="test",
            evidence={**evidence_common,
                      "roc_auc_ci": {"ci_low": 0.66, "ci_high": 0.76, "n_boot": 2000},
                      "brier_paired": {"delta": 0.01, "ci_low": 0.005,
                                       "ci_high": 0.015, "n_boot": 2000},
                      "cv_stability": {"fold_wins": 4, "n_folds": 5, "delta_ci_low": 0.01},
                      "size_only": {"roc_auc": 0.55}, "size_buckets": {}})
        gates_b = es.acceptance_regressor(
            metrics, baselines=baselines, lomm=lomm, population="test positives",
            evidence={"mae_paired": {"delta": 0.02, "ci_low": 0.01, "n_boot": 2000},
                      "continuous_calibration": {"slope": 1.0, "residual_bias": 0.001},
                      "residual_bias_ci": {"ci_low": -0.01, "ci_high": 0.01},
                      "bucket_degradation_ok": True,
                      "prediction_range_ok": True,
                      "coefficient_stability": True})
        gates_c = es.acceptance_hurdle(
            metrics, baselines=baselines,
            ablations={"full_hurdle": {"mae": 0.15}, "p_times_mean": {"mae": 0.17},
                       "r_only": {"mae": 0.18}},
            lomm=lomm, population="test",
            evidence={"mae_paired": {"delta": 0.02, "ci_low": 0.01, "n_boot": 2000},
                      "decomposition": {"identity_max_abs_error": 0.0},
                      "classifier_priority": True, "classifier_calibrated": True})
        gates_d = es.acceptance_integration(
            artifacts_ok=True, threshold_frozen=True, schema_ok=True,
            dependencies_ok=True, metadata_present=True, population="integration",
            evidence={"latency_us": 100.0, "degradation_reference": True,
                      "tests_reference": True, "reproducibility": True})
        ids = [gate["id"] for gate in gates_a + gates_b + gates_c + gates_d]
        for expected in ("A1", "A2", "A3", "A5", "A6", "A8", "A9", "A10",
                         "B1", "B4", "B6", "B7", "C1", "C3", "C5", "C6",
                         "D1", "D2", "D3", "D4"):
            self.assertIn(expected, ids)
        for gate in gates_a + gates_b + gates_c + gates_d:
            self.assertIn(gate["status"], {"PASS", "FAIL", "UNKNOWN"})
        self.assertTrue(any(g["status"] == "PASS" for g in gates_a + gates_b + gates_c + gates_d))

    def test_missing_evidence_is_unknown(self) -> None:
        gates = es.acceptance_classifier(
            {"roc_auc": 0.7, "pr_auc_uplift": 0.1, "brier": 0.2, "log_loss": 0.6,
             "ece": 0.03, "calibration_slope": 1.0},
            baselines={"prevalence": 0.64, "mean_bias": 0.0},
            subgroups={}, lomm={}, population="test")
        statuses = {g["id"]: g["status"] for g in gates}
        self.assertEqual(statuses["A3"], "UNKNOWN")
        self.assertEqual(statuses["A6"], "UNKNOWN")


class TestProductionArtifactPath(unittest.TestCase):
    def test_frozen_config_sha_mismatch_and_superseded_lomm_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_synthetic_frozen_config(Path(tmp))
            Path(cfg.features_path).write_bytes(b"tampered-features")
            with self.assertRaises(_frozen.FrozenConfigError):
                _frozen.validate_frozen_config(cfg, check_environment=False)
            cfg2 = _make_synthetic_frozen_config(Path(tmp))  # fresh hashes
            cfg2 = _dataclass_replace(cfg2, lomm_runs=("LOMM-SUPERSEDE-x",))
            with self.assertRaises(_frozen.FrozenConfigError):
                _frozen.validate_frozen_config(cfg2, check_environment=False)

    def test_finalize_metadata_contract_for_production_loader(self) -> None:
        from code_review_assistant.ml import predictor as predictor_module
        metadata = _finalize.build_model_metadata(
            calibration="none",
            dependencies={"scikit_learn": "1.9.1", "numpy": "2.5.5",
                          "joblib": "1.6.0", "python": "3.14.6"})
        self.assertTrue(set(predictor_module._METADATA_REQUIRED_KEYS) <= set(metadata))  # noqa: SLF001
        self.assertEqual(metadata["feature_names"], list(_FEATURE_NAMES))
        self.assertEqual(metadata["feature_schema_hash"], _schema_hash())
        self.assertEqual(metadata["classifier"]["artifact"], "classifier.joblib")
        self.assertEqual(metadata["regressor"]["artifact"], "regressor.joblib")


class TestProductionPredictorPath(unittest.TestCase):
    def test_production_loader_scores_and_latency(self) -> None:
        import argparse
        from sklearn.dummy import DummyClassifier, DummyRegressor
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import Pipeline
        from code_review_assistant.ml.schema import FEATURE_NAMES
        from code_review_assistant.ml.predictor import load_predictor
        from training import evaluate as evaluate_module
        from training import frozen_config as frozen_module

        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp) / "models"
            models_dir.mkdir()
            rng = np.random.default_rng(0)
            X = rng.normal(size=(60, len(FEATURE_NAMES)))
            y = (X[:, 0] > 0).astype(int)
            classifier = DummyClassifier(strategy="prior").fit(X, y)
            regressor = DummyRegressor(strategy="constant", constant=0.3).fit(X[y == 1], np.full((y == 1).sum(), 0.3))
            _joblib.dump(classifier, models_dir / "classifier.joblib")
            _joblib.dump(regressor, models_dir / "regressor.joblib")
            metadata = _finalize.build_model_metadata(
                calibration="none", dependencies=frozen_module.installed_dependencies())
            (models_dir / "metadata.json").write_text(_json.dumps(metadata), encoding="utf-8")
            predictor = evaluate_module._load_production_predictor(str(models_dir))
            frame = pd.DataFrame(rng.normal(size=(7, len(FEATURE_NAMES))), columns=list(FEATURE_NAMES))
            p, r, q = evaluate_module._production_predict_frame(predictor, frame, list(FEATURE_NAMES))
            self.assertEqual((len(p), len(r), len(q)), (7, 7, 7))
            self.assertTrue(np.all((p >= 0) & (p <= 1)))
            self.assertTrue(np.all((r > 0) & (r < 1)))
            np.testing.assert_allclose(q, np.clip(p * r, 0, 1), atol=1e-12)
            latency = evaluate_module._production_latency(predictor, frame, list(FEATURE_NAMES))
            self.assertGreater(latency, 0.0)


class TestSyntheticFinalEndToEnd(unittest.TestCase):
    """End-to-end final evaluation on synthetic data + fake production models.

    No real test labels are read: the dataset parquet is synthesised in a tmp dir
    and the frozen config points to it. This exercises the production predictor
    path, durable one-shot state, populations, full gates and report writing.
    """

    def test_final_workflow_with_fake_models_and_populations(self) -> None:
        import argparse
        from unittest import mock
        from sklearn.dummy import DummyClassifier, DummyRegressor
        from code_review_assistant.ml.schema import FEATURE_NAMES
        from training import evaluate as evaluate_module
        from training import frozen_config as frozen_module

        with tempfile.TemporaryDirectory() as tmp_text:
            tmp = Path(tmp_text)
            rng = np.random.default_rng(7)
            rows = []
            raw_index = 0
            for split, n_pos, n_neg in (("train", 24, 24), ("val", 8, 8), ("test", 8, 8)):
                for label in (1, 0):
                    count = n_pos if label else n_neg
                    for index in range(count):
                        rows.append({
                            "part": 1, "row": raw_index, "source_column": "ai",
                            "split": split, "has_ai": label,
                            "ai_ratio": (0.1 + 0.2 * (index % 4)) if label else 0.0,
                            "group_id": len(rows) // 4,
                            "ModelId": "fake-llm", "repo": f"owner/repo{index % 3}",
                            "size_bytes": 2000 + 100 * index,
                            "in_v1": 1, "in_v2_no_dup": 1,
                        })
                        raw_index += 1
            frame = pd.DataFrame(rows)
            features = frame[["part", "row", "source_column"]].copy()
            for name in FEATURE_NAMES:
                features[name] = rng.normal(size=len(frame))
            population = frame[["part", "row", "source_column", "split", "has_ai",
                                "ModelId", "size_bytes"]].copy()
            population["population_full"] = 1
            population["population_admissible"] = 1
            population["population_clean"] = 1
            population["population_clean_available"] = 1
            population["near_dup_flag"] = 0
            population["features_nan"] = 0
            dataset_path = tmp / "dataset.parquet"
            features_path = tmp / "features_v2.parquet"
            population_path = tmp / "eval_population.parquet"
            split_path = tmp / "split_v1.json"
            frame.to_parquet(dataset_path, index=False)
            features.to_parquet(features_path, index=False)
            population.to_parquet(population_path, index=False)
            split_path.write_text(_json.dumps({"split_version": "synthetic"}), encoding="utf-8")
            models_dir = tmp / "models"; models_dir.mkdir()
            X = features[list(FEATURE_NAMES)].to_numpy(dtype=float)
            y = frame["has_ai"].to_numpy(int)
            classifier = DummyClassifier(strategy="prior").fit(X, y)
            regressor = DummyRegressor(strategy="constant", constant=0.3).fit(
                X[y == 1], np.full(int((y == 1).sum()), 0.3))
            _joblib.dump(classifier, models_dir / "classifier.joblib")
            _joblib.dump(regressor, models_dir / "regressor.joblib")
            metadata = _finalize.build_model_metadata(
                calibration="none", dependencies=frozen_module.installed_dependencies())
            (models_dir / "metadata.json").write_text(_json.dumps(metadata), encoding="utf-8")
            experiments_dir = tmp / "experiments"
            runs_dir = experiments_dir / "runs"; runs_dir.mkdir(parents=True)
            lomm_id = "LOMM-synthetic-fake"
            lomm_payload = {
                "stage": "canonical_lomm",
                "summary": {"held_out_model": "fake-llm", "classifier_roc_auc": 0.61,
                            "classifier_ci": {"roc_auc": {"n_boot": 2000}},
                            "regressor_ci": {"mae": {"n_boot": 2000}},
                            "hurdle_ci": {"mae": {"n_boot": 2000}},
                            "regressor_mae": 0.12, "const_median_mae": 0.15,
                            "hurdle_mae": 0.14, "dummy_median_mae": 0.17},
                "canonical_metrics": {"held_out_model": "fake-llm",
                                      "classifier_roc_auc": 0.61,
                                      "regressor_mae": 0.12, "const_median_mae": 0.15,
                                      "hurdle_mae": 0.14, "dummy_median_mae": 0.17},
            }
            (runs_dir / f"{lomm_id}.json").write_text(_json.dumps(lomm_payload), encoding="utf-8")
            frozen = frozen_module.FrozenConfig(
                schema_version=frozen_module.FROZEN_CONFIG_SCHEMA_VERSION,
                created_at="2026-01-01T00:00:00+00:00",
                classifier_run="K-synthetic", regressor_run="R-synthetic",
                classifier_artifact=str(models_dir / "classifier.joblib"),
                classifier_artifact_sha256=frozen_module.file_sha256(models_dir / "classifier.joblib"),
                regressor_artifact=str(models_dir / "regressor.joblib"),
                regressor_artifact_sha256=frozen_module.file_sha256(models_dir / "regressor.joblib"),
                dataset_path=str(dataset_path), dataset_sha256=frozen_module.file_sha256(dataset_path),
                features_path=str(features_path), features_sha256=frozen_module.file_sha256(features_path),
                eval_population_path=str(population_path),
                eval_population_sha256=frozen_module.file_sha256(population_path),
                split_manifest=str(split_path), split_sha256=frozen_module.file_sha256(split_path),
                models_dir=str(models_dir),
                metadata_artifact=str(models_dir / "metadata.json"),
                metadata_sha256=frozen_module.file_sha256(models_dir / "metadata.json"),
                headline_population="clean_available", bootstrap_n=2000,
                feature_set="v2_43", feature_schema_version=_FEATURE_SCHEMA_VERSION,
                feature_schema_hash=_schema_hash(), feature_names=tuple(_FEATURE_NAMES),
                filter="none", population="v2_no_dup/none", threshold=0.5,
                calibration="none", class_weight=None,
                classifier_hyperparams={"classifier__C": 1.0, "classifier__penalty": "l2"},
                regressor_alpha=0.0, random_seed=42,
                dependencies=frozen_module.installed_dependencies(),
                lomm_runs=(lomm_id,),
                sealed=True,
                lomm_hashes={lomm_id: frozen_module.file_sha256(runs_dir / f"{lomm_id}.json")},
            )
            frozen_path = tmp / "frozen_config.json"; frozen.save(frozen_path)
            final_state = tmp / "final_evaluation.json"
            args = argparse.Namespace(frozen_config=str(frozen_path), final_state=str(final_state),
                                      force_new_version=False, bootstrap=0, n_boot_final=2000,
                                      split="test", final=True)
            fake_d1 = {"static_seconds": 0.1, "static_slowdown": 0.001,
                       "worker_static_seconds": 0.2, "worker_e2e_s": 0.201,
                       "latency_us": 100.0, "load_once": True, "method": "synthetic"}
            fake_d2 = {"passed": True, "status_code": 200,
                       "analysis_status": "model_unavailable", "numbers_all_null": True}
            fake_d3 = {"passed": True, "returncode": 0, "passed_count": 10,
                       "method": "synthetic"}
            with mock.patch.object(frozen_module.config, "EXPERIMENTS", experiments_dir), \
                    mock.patch.object(es, "RUNS_DIR", runs_dir), \
                    mock.patch.object(es, "append_metrics", return_value=tmp / "run.json"), \
                    mock.patch.object(evaluate_module, "_static_and_worker_metrics",
                                      return_value=fake_d1), \
                    mock.patch.object(evaluate_module, "_api_degradation_scenario",
                                      return_value=fake_d2), \
                    mock.patch.object(evaluate_module, "_run_unittest_suite",
                                      return_value=fake_d3):
                result = evaluate_module.run_final_evaluation(args)
            self.assertEqual(result["state"]["status"], "completed")
            state = frozen_module.load_final_state(final_state)
            self.assertEqual(state["status"], "completed")
            report = state["report"]
            self.assertEqual(report["population"]["headline"], "clean_available")
            self.assertEqual(report["population"]["n"], 16)
            self.assertEqual(report["population"]["reference_population"], "clean_available")
            self.assertEqual(report["population"]["reference_n"], 64)
            self.assertEqual(report["population"]["reference_n_positive"], 32)
            self.assertIn("nan_counts", report["population"])
            self.assertTrue({"classifier", "regressor", "hurdle", "gates",
                             "supplementary_populations", "lomm"} <= set(report))
            statuses = [g["status"] for group in report["gates"].values() for g in group]
            self.assertTrue(statuses)
            self.assertTrue(set(statuses) <= {"PASS", "FAIL", "UNKNOWN"})
            gate_ids = [g["id"] for group in report["gates"].values() for g in group]
            for expected in ("A1", "A3", "A10", "B1", "B7", "C1", "C6", "D1"):
                self.assertIn(expected, gate_ids)


class TestTwoStageFreezeFinalizeSealChain(unittest.TestCase):
    """Synthetic integration: stage-1 -> finalize_model -> seal -> evaluate --final."""

    def test_full_chain(self) -> None:
        import argparse
        from unittest import mock
        from code_review_assistant.ml.schema import FEATURE_NAMES
        from training import evaluate as evaluate_module
        from training import frozen_config as frozen_module

        with tempfile.TemporaryDirectory() as tmp_text:
            tmp = Path(tmp_text)
            rng = np.random.default_rng(11)
            rows = []
            index = 0
            for split, n_pos, n_neg in (("train", 40, 40), ("val", 20, 20), ("test", 20, 20)):
                for label, count in ((1, n_pos), (0, n_neg)):
                    for k in range(count):
                        rows.append({
                            "part": 1, "row": index, "source_column": "ai",
                            "split": split, "has_ai": label,
                            "ai_ratio": ([0.02, 0.07, 0.15, 0.3][k % 4]) if label else 0.0,
                            "group_id": index // 4, "ModelId": "fake-llm",
                            "repo": f"owner/repo{k % 4}", "size_bytes": 3000 + 200 * k,
                            "in_v1": 1, "in_v2_no_dup": 1,
                        })
                        index += 1
            frame = pd.DataFrame(rows)
            features = frame[["part", "row", "source_column"]].copy()
            for name in FEATURE_NAMES:
                features[name] = rng.normal(size=len(frame))
            population = frame[["part", "row", "source_column", "split", "has_ai",
                                "ModelId", "size_bytes"]].copy()
            for flag in ("population_full", "population_admissible", "population_clean",
                         "population_clean_available"):
                population[flag] = 1
            population["near_dup_flag"] = 0
            population["features_nan"] = 0
            dataset_path = tmp / "dataset.parquet"
            features_path = tmp / "features_v2.parquet"
            population_path = tmp / "eval_population.parquet"
            split_path = tmp / "split_v1.json"
            frame.to_parquet(dataset_path, index=False)
            features.to_parquet(features_path, index=False)
            population.to_parquet(population_path, index=False)
            split_path.write_text(_json.dumps({"split_version": "synthetic"}), encoding="utf-8")
            experiments_dir = tmp / "experiments"
            runs_dir = experiments_dir / "runs"; runs_dir.mkdir(parents=True)
            lomm_id = "LOMM-two-stage-fake"
            lomm_payload = {"stage": "canonical_lomm",
                            "summary": {"held_out_model": "fake-llm",
                                        "classifier_roc_auc": 0.61,
                                        "classifier_ci": {"roc_auc": {"n_boot": 2000}},
                            "regressor_ci": {"mae": {"n_boot": 2000}},
                            "hurdle_ci": {"mae": {"n_boot": 2000}},
                                        "regressor_mae": 0.12, "const_median_mae": 0.15,
                                        "hurdle_mae": 0.14, "dummy_median_mae": 0.17},
                            "canonical_metrics": {}}
            (runs_dir / f"{lomm_id}.json").write_text(_json.dumps(lomm_payload), encoding="utf-8")
            stage1 = frozen_module.FrozenConfig(
                schema_version=frozen_module.FROZEN_CONFIG_SCHEMA_VERSION,
                created_at="2026-01-01T00:00:00+00:00",
                classifier_run="K-fake", regressor_run="R-fake",
                classifier_artifact="", classifier_artifact_sha256="",
                regressor_artifact="", regressor_artifact_sha256="",
                dataset_path=str(dataset_path), dataset_sha256=frozen_module.file_sha256(dataset_path),
                features_path=str(features_path), features_sha256=frozen_module.file_sha256(features_path),
                eval_population_path=str(population_path),
                eval_population_sha256=frozen_module.file_sha256(population_path),
                split_manifest=str(split_path), split_sha256=frozen_module.file_sha256(split_path),
                models_dir=str(tmp / "models"), metadata_artifact="", metadata_sha256="",
                headline_population="clean_available", bootstrap_n=2000,
                feature_set="v2_43", feature_schema_version=_FEATURE_SCHEMA_VERSION,
                feature_schema_hash=_schema_hash(), feature_names=tuple(_FEATURE_NAMES),
                filter="none", population="v2_no_dup/none", threshold=0.5,
                calibration="none", class_weight=None,
                classifier_hyperparams={"classifier__C": 1.0, "classifier__penalty": "l2"},
                regressor_alpha=0.0, random_seed=42,
                dependencies=frozen_module.installed_dependencies(),
                lomm_runs=(lomm_id,),
                lomm_hashes={lomm_id: frozen_module.file_sha256(runs_dir / f"{lomm_id}.json")},
            )
            stage1_path = tmp / "frozen_stage1.json"; stage1.save(stage1_path)
            with mock.patch.object(frozen_module.config, "EXPERIMENTS", experiments_dir):
                # stage 1 validates without any models/ directory
                frozen_module.validate_frozen_config(stage1, require_sealed=False)
                result = _finalize.finalize_model(stage1_path, models_dir=tmp / "models")
                self.assertTrue((tmp / "models" / "classifier.joblib").is_file())
                self.assertTrue((tmp / "models" / "regressor.joblib").is_file())
                self.assertTrue((tmp / "models" / "metadata.json").is_file())
                sealed = frozen_module.seal_config(stage1, models_dir=tmp / "models")
                self.assertTrue(sealed.sealed)
                frozen_module.validate_frozen_config(sealed, require_sealed=True)
            frozen_path = tmp / "frozen_sealed.json"; sealed.save(frozen_path)
            final_state = tmp / "final_evaluation.json"
            args = argparse.Namespace(frozen_config=str(frozen_path), final_state=str(final_state),
                                      force_new_version=False, bootstrap=0, n_boot_final=2000,
                                      split="test", final=True)
            fake_d1 = {"static_seconds": 0.1, "static_slowdown": 0.001,
                       "worker_static_seconds": 0.2, "worker_e2e_s": 0.201,
                       "latency_us": 100.0, "load_once": True, "method": "synthetic"}
            fake_d2 = {"passed": True, "status_code": 200,
                       "analysis_status": "model_unavailable", "numbers_all_null": True}
            fake_d3 = {"passed": True, "returncode": 0, "passed_count": 10,
                       "method": "synthetic"}
            with mock.patch.object(frozen_module.config, "EXPERIMENTS", experiments_dir), \
                    mock.patch.object(es, "RUNS_DIR", runs_dir), \
                    mock.patch.object(es, "append_metrics", return_value=tmp / "run.json"), \
                    mock.patch.object(evaluate_module, "_static_and_worker_metrics",
                                      return_value=fake_d1), \
                    mock.patch.object(evaluate_module, "_api_degradation_scenario",
                                      return_value=fake_d2), \
                    mock.patch.object(evaluate_module, "_run_unittest_suite",
                                      return_value=fake_d3):
                evaluation = evaluate_module.run_final_evaluation(args)
            self.assertEqual(evaluate_module.frozen_config.load_final_state(final_state)["status"],
                             "completed")
            self.assertEqual(evaluate_module.frozen_config.load_final_state(final_state)
                             ["test_evaluations"], 1)
            self.assertTrue(evaluation["report"]["gate_summary"]["total"] > 0)

if __name__ == "__main__":  # pragma: no cover
    unittest.main()
