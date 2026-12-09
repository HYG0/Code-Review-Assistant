"""Tests for the production ML predictor."""

from __future__ import annotations

import json
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

import joblib
import numpy as np
from sklearn.base import BaseEstimator
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from code_review_assistant.ml import predictor as predictor_module
from code_review_assistant.ml.classifier import (
    CLASSIFIER_MODEL_VERSION,
    build_classifier_pipeline,
)
from code_review_assistant.ml.fractional_regressor import FractionalLogisticRegressor
from code_review_assistant.ml.hurdle import HURDLE_MODEL_VERSION
from code_review_assistant.ml.predictor import (
    ANALYSIS_STATUSES,
    ARTIFACT_SCHEMA_VERSION,
    STATUS_AVAILABLE,
    STATUS_INSUFFICIENT_CODE,
    STATUS_MODEL_UNAVAILABLE,
    STATUS_SYNTAX_ERROR,
    STATUS_UNSUPPORTED_LANGUAGE,
    AiAnalysis,
    AICodePredictor,
    ModelArtifactError,
    clear_artifact_cache,
    load_predictor,
    status_for_significant_lines,
    unavailable_analysis,
)
from code_review_assistant.ml.schema import (
    FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    MIN_SIGNIFICANT_LINES,
    schema_hash,
)

# sklearn 1.9.1 still emits a deprecation warning for the explicit penalty="l2"
# used by ml.classifier; keep the test output focused on this module.
warnings.filterwarnings(
    "ignore", message="'penalty' was deprecated", category=FutureWarning
)


class _FakeClassifier(BaseEstimator):
    """Minimal fitted classifier-like object (picklable, no sklearn training)."""

    def __init__(self, probabilities=(0.2, 0.8)):
        self.probabilities = np.asarray(probabilities, dtype=float)
        self.classes_ = np.array([0, 1])
        self.fitted_ = True

    def fit(self, X, y=None):
        return self

    def predict_proba(self, X):
        return np.tile(self.probabilities, (np.asarray(X).shape[0], 1))


class _FakeRegressor(BaseEstimator):
    """Minimal fitted regressor-like object (picklable, no sklearn training)."""

    def __init__(self, value=0.5):
        self.value = float(value)
        self.fitted_ = True

    def fit(self, X, y=None):
        return self

    def predict(self, X):
        return np.full(np.asarray(X).shape[0], self.value, dtype=float)


def _feature_mapping(seed: int = 0, *, missing_nan: bool = True) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    values = rng.normal(size=len(FEATURE_NAMES))
    mapping = {name: float(value) for name, value in zip(FEATURE_NAMES, values)}
    if missing_nan:
        mapping["token_count"] = float("nan")
    return mapping


def _train_estimators():
    rng = np.random.default_rng(42)
    n, p = 160, len(FEATURE_NAMES)
    X = rng.normal(size=(n, p))
    X[rng.random(size=(n, p)) < 0.03] = np.nan
    y = (rng.random(n) < 0.45).astype(int)
    classifier = build_classifier_pipeline().fit(X, y)
    positive = y == 1
    ratio = np.clip(rng.random(n), 0.02, 0.98)
    regressor = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("regressor", FractionalLogisticRegressor(alpha=1e-3)),
        ]
    ).fit(X[positive], ratio[positive])
    return classifier, regressor


def _base_metadata() -> dict:
    return {
        "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
        "model_version": "1.0.0-test",
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_schema_hash": schema_hash(),
        "feature_names": list(FEATURE_NAMES),
        "hurdle_model_version": HURDLE_MODEL_VERSION,
        "classifier": {
            "artifact": "classifier.joblib",
            "model_version": CLASSIFIER_MODEL_VERSION,
            "calibration": "none",
        },
        "regressor": {
            "artifact": "regressor.joblib",
            "model_version": "regressor-1.0.0-test",
        },
        "dependencies": {
            "scikit_learn": "1.9.1",
            "numpy": "2.5.5",
            "joblib": "1.6.0",
        },
    }


class PredictorTestBase(unittest.TestCase):
    def setUp(self):
        clear_artifact_cache()
        self._tmp = tempfile.TemporaryDirectory()
        self.model_dir = Path(self._tmp.name)
        self.classifier, self.regressor = _train_estimators()
        self.metadata = _base_metadata()

    def tearDown(self):
        clear_artifact_cache()
        self._tmp.cleanup()

    def write_artifacts(
        self,
        *,
        metadata: dict | None = None,
        classifier=None,
        regressor=None,
        write_classifier: bool = True,
        write_regressor: bool = True,
        write_metadata: bool = True,
    ) -> dict:
        if write_classifier:
            joblib.dump(
                self.classifier if classifier is None else classifier,
                self.model_dir / "classifier.joblib",
            )
        if write_regressor:
            joblib.dump(
                self.regressor if regressor is None else regressor,
                self.model_dir / "regressor.joblib",
            )
        if write_metadata:
            payload = dict(self.metadata if metadata is None else metadata)
            (self.model_dir / "metadata.json").write_text(
                json.dumps(payload), encoding="utf-8"
            )
        return self.metadata if metadata is None else metadata


class AvailablePredictionTests(PredictorTestBase):
    def test_successful_load_and_predict(self):
        self.write_artifacts()
        predictor = AICodePredictor(self.model_dir)
        self.assertIsNone(predictor.model_version)  # lazy, no side effects
        self.assertIsNone(predictor.metadata)
        self.assertTrue(predictor.is_available())
        analysis = predictor.predict(_feature_mapping())
        self.assertEqual(analysis.status, STATUS_AVAILABLE)
        self.assertEqual(analysis.model_version, "1.0.0-test")
        self.assertGreater(analysis.ai_probability, 0.0)
        self.assertLess(analysis.ai_probability, 1.0)
        self.assertGreater(analysis.conditional_ai_ratio, 0.0)
        self.assertLess(analysis.conditional_ai_ratio, 1.0)
        self.assertAlmostEqual(
            analysis.estimated_ai_ratio,
            analysis.ai_probability * analysis.conditional_ai_ratio,
            places=12,
        )
        self.assertEqual(analysis.as_dict()["status"], STATUS_AVAILABLE)

    def test_nan_features_are_imputed_by_pipeline(self):
        self.write_artifacts()
        predictor = AICodePredictor(self.model_dir)
        mapping = _feature_mapping()
        mapping["token_count"] = float("nan")
        mapping["comment_ratio"] = float("nan")
        analysis = predictor.predict(mapping)
        self.assertEqual(analysis.status, STATUS_AVAILABLE)
        self.assertTrue(np.isfinite(analysis.ai_probability))

    def test_all_features_finite_uses_hurdle_path(self):
        self.write_artifacts()
        predictor = AICodePredictor(self.model_dir)
        mapping = _feature_mapping(missing_nan=False)
        analysis = predictor.predict(mapping)
        self.assertEqual(analysis.status, STATUS_AVAILABLE)
        p = predictor.predict(mapping)
        self.assertEqual(p.status, STATUS_AVAILABLE)

    def test_extra_feature_keys_are_ignored(self):
        self.write_artifacts()
        predictor = AICodePredictor(self.model_dir)
        mapping = _feature_mapping()
        mapping["not_a_schema_feature"] = 123.0
        self.assertEqual(predictor.predict(mapping).status, STATUS_AVAILABLE)

    def test_predictions_are_clipped_into_unit_interval(self):
        classifier = _FakeClassifier(probabilities=(0.9, 1.4))
        regressor = _FakeRegressor(value=1.7)
        self.write_artifacts(classifier=classifier, regressor=regressor)
        predictor = AICodePredictor(self.model_dir)
        analysis = predictor.predict(_feature_mapping())  # NaN -> direct branch
        self.assertEqual(analysis.status, STATUS_AVAILABLE)
        self.assertLessEqual(analysis.ai_probability, 1.0)
        self.assertGreaterEqual(analysis.ai_probability, 0.0)
        self.assertLessEqual(analysis.conditional_ai_ratio, 1.0)
        self.assertGreaterEqual(analysis.conditional_ai_ratio, 0.0)
        self.assertEqual(analysis.conditional_ai_ratio, 1.0)
        self.assertLessEqual(analysis.estimated_ai_ratio, 1.0)
        self.assertGreaterEqual(analysis.estimated_ai_ratio, 0.0)

    def test_load_predictor_factory(self):
        self.write_artifacts()
        predictor = load_predictor(self.model_dir)
        self.assertIsInstance(predictor, AICodePredictor)
        self.assertEqual(predictor.status(), STATUS_AVAILABLE)


class ArtifactRejectionTests(PredictorTestBase):
    def test_missing_artifact_rejected(self):
        for artifact in ("classifier.joblib", "regressor.joblib", "metadata.json"):
            with self.subTest(artifact=artifact):
                clear_artifact_cache()
                for name in ("classifier.joblib", "regressor.joblib", "metadata.json"):
                    (self.model_dir / name).unlink(missing_ok=True)
                self.write_artifacts()
                (self.model_dir / artifact).unlink()
                predictor = AICodePredictor(self.model_dir)
                self.assertFalse(predictor.is_available())
                analysis = predictor.predict(_feature_mapping())
                self.assertEqual(analysis.status, STATUS_MODEL_UNAVAILABLE)
                self.assertIsNone(analysis.ai_probability)
                self.assertIsNone(analysis.estimated_ai_ratio)

    def test_missing_model_directory(self):
        predictor = AICodePredictor(self.model_dir / "does-not-exist")
        self.assertFalse(predictor.is_available())
        self.assertEqual(
            predictor.predict(_feature_mapping()).status, STATUS_MODEL_UNAVAILABLE
        )

    def test_schema_hash_mismatch_rejected(self):
        metadata = _base_metadata()
        metadata["feature_schema_hash"] = "0" * 64
        self.write_artifacts(metadata=metadata)
        predictor = AICodePredictor(self.model_dir)
        self.assertFalse(predictor.is_available())
        self.assertIn("hash mismatch", predictor.last_error or "")
        self.assertEqual(
            predictor.predict(_feature_mapping()).status, STATUS_MODEL_UNAVAILABLE
        )

    def test_metadata_contract_violations_rejected(self):
        cases = {
            "artifact_schema_version": lambda m: m.update(
                {"artifact_schema_version": "999"}
            ),
            "feature_schema_version": lambda m: m.update(
                {"feature_schema_version": "old-schema"}
            ),
            "feature_names_order": lambda m: m["feature_names"].reverse(),
            "feature_names_missing": lambda m: m.update(
                {"feature_names": list(FEATURE_NAMES)[:-1]}
            ),
            "classifier_model_version": lambda m: m["classifier"].update(
                {"model_version": "other-version"}
            ),
            "calibration_method": lambda m: m["classifier"].update(
                {"calibration": "magic"}
            ),
            "classifier_artifact_path": lambda m: m["classifier"].update(
                {"artifact": "../../evil.joblib"}
            ),
            "regressor_missing_model_version": lambda m: m["regressor"].pop(
                "model_version"
            ),
            "regressor_empty_model_version": lambda m: m["regressor"].update(
                {"model_version": "  "}
            ),
            "regressor_artifact_path": lambda m: m["regressor"].update(
                {"artifact": "/tmp/evil.joblib"}
            ),
            "missing_dependency": lambda m: m["dependencies"].pop("numpy"),
            "hurdle_version": lambda m: m.update(
                {"hurdle_model_version": "other-hurdle"}
            ),
        }
        for name, mutate in cases.items():
            with self.subTest(case=name):
                clear_artifact_cache()
                self.metadata = _base_metadata()
                mutate(self.metadata)
                self.write_artifacts()
                predictor = AICodePredictor(self.model_dir)
                self.assertFalse(predictor.is_available(), name)
                self.assertIsNotNone(predictor.last_error)
                self.assertEqual(
                    predictor.predict(_feature_mapping()).status,
                    STATUS_MODEL_UNAVAILABLE,
                )

    def test_metadata_artifact_path_traversal_not_loaded(self):
        evil = self.model_dir.parent / "evil.joblib"
        joblib.dump(_FakeClassifier(), evil)
        metadata = _base_metadata()
        metadata["classifier"]["artifact"] = str(evil)
        self.write_artifacts(metadata=metadata)
        predictor = AICodePredictor(self.model_dir)
        self.assertFalse(predictor.is_available())
        self.assertIn("artifact", (predictor.last_error or "").lower())

    def test_symlinked_artifact_outside_directory_rejected(self):
        self.write_artifacts(write_classifier=False)
        outside = self.model_dir.parent / "outside-classifier.joblib"
        joblib.dump(self.classifier, outside)
        (self.model_dir / "classifier.joblib").symlink_to(outside)
        predictor = AICodePredictor(self.model_dir)
        self.assertFalse(predictor.is_available())
        self.assertIn("outside", predictor.last_error or "")

    def test_raise_on_unavailable_can_be_enabled(self):
        self.write_artifacts(write_regressor=False)
        predictor = AICodePredictor(self.model_dir, raise_on_unavailable=True)
        with self.assertRaises(ModelArtifactError):
            predictor.predict(_feature_mapping())

    def test_version_policy_warn_and_raise(self):
        metadata = _base_metadata()
        metadata["dependencies"]["scikit_learn"] = "0.24.0"
        self.write_artifacts(metadata=metadata)
        predictor = AICodePredictor(self.model_dir, version_policy="warn")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.assertTrue(predictor.is_available())
        self.assertTrue(any("version mismatch" in str(w.message) for w in caught))
        clear_artifact_cache()
        strict = AICodePredictor(self.model_dir, version_policy="raise")
        self.assertFalse(strict.is_available())
        with self.assertRaises(ValueError):
            AICodePredictor(self.model_dir, version_policy="ignore")

    def test_numpy_version_mismatch_policy(self):
        metadata = _base_metadata()
        metadata["dependencies"]["numpy"] = "0.1.0"
        self.write_artifacts(metadata=metadata)
        predictor = AICodePredictor(self.model_dir, version_policy="warn")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.assertTrue(predictor.is_available())
        self.assertTrue(any("numpy version mismatch" in str(w.message) for w in caught))
        clear_artifact_cache()
        self.assertFalse(
            AICodePredictor(self.model_dir, version_policy="raise").is_available()
        )

    def test_constructor_argument_validation(self):
        with self.assertRaises(TypeError):
            AICodePredictor(self.model_dir, raise_on_unavailable="yes")
        with self.assertRaises(TypeError):
            AICodePredictor(12345)  # not path-like


class FeatureContractTests(PredictorTestBase):
    def setUp(self):
        super().setUp()
        self.write_artifacts()
        self.predictor = AICodePredictor(self.model_dir)

    def test_missing_feature_key_raises_value_error(self):
        mapping = _feature_mapping()
        missing = FEATURE_NAMES[0]
        del mapping[missing]
        with self.assertRaises(ValueError) as context:
            self.predictor.predict(mapping)
        self.assertIn(missing, str(context.exception))

    def test_non_mapping_features_raise_type_error(self):
        with self.assertRaises(TypeError):
            self.predictor.predict([1.0] * len(FEATURE_NAMES))

    def test_non_numeric_feature_raises_value_error(self):
        mapping = _feature_mapping()
        mapping[FEATURE_NAMES[0]] = "not-a-number"
        with self.assertRaises(ValueError):
            self.predictor.predict(mapping)

    def test_infinite_feature_raises_value_error(self):
        mapping = _feature_mapping()
        mapping[FEATURE_NAMES[0]] = float("inf")
        with self.assertRaises(ValueError):
            self.predictor.predict(mapping)

    def test_non_finite_model_output_degrades(self):
        clear_artifact_cache()
        self.write_artifacts(
            regressor=_FakeRegressor(value=float("nan")),
        )
        predictor = AICodePredictor(self.model_dir)
        analysis = predictor.predict(_feature_mapping())
        self.assertEqual(analysis.status, STATUS_MODEL_UNAVAILABLE)
        self.assertIsNone(analysis.conditional_ai_ratio)
        strict = AICodePredictor(self.model_dir, raise_on_unavailable=True)
        clear_artifact_cache()
        with self.assertRaises(predictor_module.PredictorError):
            strict.predict(_feature_mapping())


class StatusTests(PredictorTestBase):
    def setUp(self):
        super().setUp()
        self.write_artifacts()
        self.predictor = AICodePredictor(self.model_dir)

    def test_statuses_are_exported_constants(self):
        self.assertEqual(
            ANALYSIS_STATUSES,
            {
                STATUS_AVAILABLE,
                STATUS_MODEL_UNAVAILABLE,
                STATUS_INSUFFICIENT_CODE,
                STATUS_SYNTAX_ERROR,
                STATUS_UNSUPPORTED_LANGUAGE,
            },
        )

    def test_insufficient_code_gate(self):
        mapping = _feature_mapping()
        analysis = self.predictor.predict(
            mapping, significant_lines=MIN_SIGNIFICANT_LINES - 1
        )
        self.assertEqual(analysis.status, STATUS_INSUFFICIENT_CODE)
        self.assertIsNone(analysis.ai_probability)
        self.assertIsNone(analysis.estimated_ai_ratio)
        self.assertEqual(
            self.predictor.predict(mapping, significant_lines=MIN_SIGNIFICANT_LINES),
            self.predictor.predict(mapping),
        )
        self.assertEqual(
            AICodePredictor.significant_lines_status(MIN_SIGNIFICANT_LINES - 1),
            STATUS_INSUFFICIENT_CODE,
        )
        self.assertEqual(
            AICodePredictor.significant_lines_status(MIN_SIGNIFICANT_LINES),
            STATUS_AVAILABLE,
        )
        self.assertEqual(
            status_for_significant_lines(MIN_SIGNIFICANT_LINES - 1),
            STATUS_INSUFFICIENT_CODE,
        )
        self.assertEqual(analysis.as_dict(), analysis.to_dict())

    def test_significant_lines_validation(self):
        with self.assertRaises(TypeError):
            AICodePredictor.significant_lines_status(10.5)
        with self.assertRaises(TypeError):
            AICodePredictor.significant_lines_status(True)
        with self.assertRaises(ValueError):
            AICodePredictor.significant_lines_status(-1)

    def test_insufficient_code_does_not_report_model_version(self):
        analysis = self.predictor.predict(
            _feature_mapping(), significant_lines=MIN_SIGNIFICANT_LINES - 1
        )
        self.assertEqual(analysis.status, STATUS_INSUFFICIENT_CODE)
        self.assertIsNone(analysis.model_version)

    def test_status_method(self):
        self.assertEqual(self.predictor.status(), STATUS_AVAILABLE)
        self.assertEqual(
            self.predictor.status(significant_lines=1), STATUS_INSUFFICIENT_CODE
        )
        clear_artifact_cache()
        broken = AICodePredictor(self.model_dir / "missing")
        self.assertEqual(broken.status(), STATUS_MODEL_UNAVAILABLE)

    def test_unavailable_analysis_helper(self):
        analysis = unavailable_analysis(STATUS_SYNTAX_ERROR)
        self.assertEqual(analysis.status, STATUS_SYNTAX_ERROR)
        self.assertIsNone(analysis.ai_probability)
        with self.assertRaises(ValueError):
            unavailable_analysis("not-a-status")

    def test_ai_analysis_validation(self):
        with self.assertRaises(ValueError):
            AiAnalysis(status=STATUS_AVAILABLE)
        with self.assertRaises(ValueError):
            AiAnalysis(status="weird")
        with self.assertRaises(ValueError):
            AiAnalysis(
                status=STATUS_MODEL_UNAVAILABLE,
                ai_probability=0.5,
            )
        with self.assertRaises(ValueError):
            AiAnalysis(
                status=STATUS_AVAILABLE,
                ai_probability=1.5,
                conditional_ai_ratio=0.5,
                estimated_ai_ratio=0.75,
            )


class LazyCacheTests(PredictorTestBase):
    def test_load_is_lazy_and_cached_once_per_process(self):
        self.write_artifacts()
        predictor = AICodePredictor(self.model_dir)
        self.assertIsNone(predictor._loaded)
        calls: list[str] = []
        real_load = joblib.load

        def counting_load(path, *args, **kwargs):
            calls.append(str(path))
            return real_load(path, *args, **kwargs)

        mapping = _feature_mapping()
        with mock.patch.object(predictor_module.joblib, "load", side_effect=counting_load):
            first = predictor.predict(mapping)
            self.assertEqual(first.status, STATUS_AVAILABLE)
            self.assertEqual(len(calls), 2)  # classifier + regressor
            predictor.predict(mapping)
            self.assertEqual(len(calls), 2)  # instance cache
            second_predictor = AICodePredictor(self.model_dir)
            second_predictor.predict(mapping)
            self.assertEqual(len(calls), 2)  # module-level cache
            clear_artifact_cache()
            third_predictor = AICodePredictor(self.model_dir)
            third_predictor.predict(mapping)
            self.assertEqual(len(calls), 4)  # cache cleared -> reloaded

    def test_metadata_and_model_version_properties(self):
        self.write_artifacts()
        predictor = AICodePredictor(self.model_dir)
        self.assertIsNone(predictor.metadata)
        predictor.load()
        metadata = predictor.metadata
        self.assertIsInstance(metadata, dict)
        self.assertEqual(metadata["model_version"], "1.0.0-test")
        self.assertEqual(predictor.model_version, "1.0.0-test")

    def test_no_network_calls_during_load_and_predict(self):
        self.write_artifacts()
        predictor = AICodePredictor(self.model_dir)
        mapping = _feature_mapping()
        with mock.patch(
            "socket.socket", side_effect=AssertionError("no network allowed")
        ), mock.patch(
            "socket.create_connection",
            side_effect=AssertionError("no network allowed"),
        ):
            analysis = predictor.predict(mapping)
        self.assertEqual(analysis.status, STATUS_AVAILABLE)


if __name__ == "__main__":
    unittest.main()
