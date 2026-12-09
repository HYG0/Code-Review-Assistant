"""Tests for code_review_assistant.ml.hurdle (p * r combiner)."""

from __future__ import annotations

import json
import unittest
import warnings

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression

from code_review_assistant.ml.classifier import build_classifier_pipeline
from code_review_assistant.ml.fractional_regressor import FractionalLogisticRegressor
from code_review_assistant.ml.hurdle import (
    HURDLE_MODEL_VERSION,
    HurdleFramePrediction,
    HurdleModel,
    HurdlePrediction,
)
from code_review_assistant.ml.schema import FEATURE_NAMES

# sklearn 1.9 deprecates LogisticRegression(penalty=...); contract pins it.
warnings.filterwarnings(
    "ignore", message="'penalty' was deprecated", category=FutureWarning
)

N_FEATURES = len(FEATURE_NAMES)


def _zeros_mapping() -> dict[str, float]:
    return {name: 0.0 for name in FEATURE_NAMES}


class _FixedClassifier(BaseEstimator):
    """Fitted-looking sklearn estimator with a fixed positive probability."""

    def __init__(self, probability: float = 0.5) -> None:
        self.probability = float(probability)
        self.classes_ = np.array([0, 1])

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "_FixedClassifier":
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p = np.full(X.shape[0], self.probability)
        return np.column_stack([1.0 - p, p])


class _FixedRegressor(BaseEstimator):
    """Fitted-looking sklearn estimator with a fixed conditional ratio."""

    def __init__(self, ratio: float = 0.5) -> None:
        self.ratio = float(ratio)
        self.coef_ = np.zeros(1)

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "_FixedRegressor":
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(X.shape[0], self.ratio)


class _ShortClassifier(_FixedClassifier):
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.array([[0.5, 0.5]])


class _NaNClassifier(_FixedClassifier):
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        return np.column_stack([np.full(n, np.nan), np.full(n, np.nan)])


class _NaNRegressor(_FixedRegressor):
    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(X.shape[0], np.nan)


def _model(probability: float = 0.8, ratio: float = 0.25) -> HurdleModel:
    return HurdleModel(_FixedClassifier(probability), _FixedRegressor(ratio))


class TestHurdlePrediction(unittest.TestCase):
    def test_q_equals_p_times_r(self) -> None:
        prediction = _model(0.8, 0.25).predict(np.zeros(N_FEATURES))
        self.assertIsInstance(prediction, HurdlePrediction)
        self.assertEqual(prediction.ai_probability, 0.8)
        self.assertEqual(prediction.conditional_ai_ratio, 0.25)
        self.assertEqual(
            prediction.estimated_ai_ratio,
            prediction.ai_probability * prediction.conditional_ai_ratio,
        )
        self.assertAlmostEqual(prediction.estimated_ai_ratio, 0.2, places=15)

    def test_values_in_unit_interval(self) -> None:
        prediction = _model(0.85, 0.42).predict(np.zeros(N_FEATURES))
        for value in prediction.to_dict().values():
            self.assertGreaterEqual(value, 0.0)
            self.assertLessEqual(value, 1.0)

    def test_to_dict_is_json_serialisable(self) -> None:
        prediction = _model(0.8, 0.25).predict(np.zeros(N_FEATURES))
        payload = prediction.to_dict()
        self.assertEqual(
            set(payload), {"ai_probability", "conditional_ai_ratio", "estimated_ai_ratio"}
        )
        self.assertTrue(all(isinstance(value, float) for value in payload.values()))
        json.dumps(payload)  # must not raise
        self.assertEqual(payload, json.loads(json.dumps(payload)))

    def test_frame_to_dict_is_json_serialisable(self) -> None:
        frame = _model(0.8, 0.25).predict_frame(np.zeros((4, N_FEATURES)))
        payload = frame.to_dict()
        self.assertEqual(len(payload["ai_probability"]), 4)
        json.dumps(payload)  # must not raise

    def test_conditional_ratio_computed_for_likely_negative(self) -> None:
        # r is a conditional quantity; it is still returned for p ~ 0, while q
        # (the unconditional estimate) collapses to ~0.
        prediction = _model(0.01, 0.9).predict(np.zeros(N_FEATURES))
        self.assertEqual(prediction.conditional_ai_ratio, 0.9)
        self.assertAlmostEqual(prediction.estimated_ai_ratio, 0.009, places=15)

    def test_p_zero_gives_q_zero(self) -> None:
        prediction = _model(0.0, 0.7).predict(np.zeros(N_FEATURES))
        self.assertEqual(prediction.ai_probability, 0.0)
        self.assertEqual(prediction.estimated_ai_ratio, 0.0)


class TestPredictFrame(unittest.TestCase):
    def test_frame_values(self) -> None:
        X = np.zeros((5, N_FEATURES))
        frame = _model(0.6, 0.5).predict_frame(X)
        self.assertIsInstance(frame, HurdleFramePrediction)
        np.testing.assert_array_equal(frame.ai_probability, np.full(5, 0.6))
        np.testing.assert_array_equal(frame.conditional_ai_ratio, np.full(5, 0.5))
        np.testing.assert_allclose(frame.estimated_ai_ratio, np.full(5, 0.3))

    def test_single_row_matrix(self) -> None:
        prediction = _model(0.5, 0.4).predict(np.zeros((1, N_FEATURES)))
        self.assertAlmostEqual(prediction.estimated_ai_ratio, 0.2, places=15)


class TestPredictionFromFeatures(unittest.TestCase):
    def test_mapping_matches_vector(self) -> None:
        model = _model(0.7, 0.3)
        mapping = _zeros_mapping()
        mapping["loc"] = 12.0
        mapping["token_count"] = 40.0
        from_features = model.predict_from_features(mapping)
        from_vector = model.predict(np.zeros(N_FEATURES))
        self.assertEqual(from_features, from_vector)

    def test_probabilities_for_features(self) -> None:
        model = _model(0.7, 0.3)
        p, r = model.probabilities_for_features(_zeros_mapping())
        self.assertAlmostEqual(p, 0.7, places=15)
        self.assertAlmostEqual(r, 0.3, places=15)

    def test_missing_feature_raises(self) -> None:
        mapping = _zeros_mapping()
        del mapping["loc"]
        with self.assertRaisesRegex(ValueError, "missing required feature"):
            _model().predict_from_features(mapping)


class TestValidationAndClipping(unittest.TestCase):
    def test_out_of_range_outputs_are_clipped(self) -> None:
        prediction = _model(1.7, 2.0).predict(np.zeros(N_FEATURES))
        self.assertEqual(prediction.ai_probability, 1.0)
        self.assertEqual(prediction.conditional_ai_ratio, 1.0)
        self.assertEqual(prediction.estimated_ai_ratio, 1.0)
        negative = _model(-0.4, -0.6).predict(np.zeros(N_FEATURES))
        self.assertEqual(negative.ai_probability, 0.0)
        self.assertEqual(negative.conditional_ai_ratio, 0.0)
        self.assertEqual(negative.estimated_ai_ratio, 0.0)

    def test_wrong_feature_count_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "expected 43"):
            _model().predict(np.zeros(N_FEATURES - 1))
        with self.assertRaisesRegex(ValueError, "expected 43"):
            _model().predict_frame(np.zeros((2, 5)))

    def test_bad_matrix_shapes_raise(self) -> None:
        with self.assertRaises(ValueError):
            _model().predict(np.zeros((2, N_FEATURES)))
        with self.assertRaises(ValueError):
            _model().predict(np.zeros((2, 2, N_FEATURES)))
        with self.assertRaises(ValueError):
            _model().predict_frame(np.zeros((0, N_FEATURES)))
        with self.assertRaises(ValueError):
            _model().predict(np.array(["a"] * N_FEATURES))

    def test_nan_features_raise(self) -> None:
        X = np.zeros((2, N_FEATURES))
        X[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            _model().predict_frame(X)
        with self.assertRaisesRegex(ValueError, "finite"):
            _model().predict(np.full(N_FEATURES, np.inf))

    def test_unfitted_estimators_raise(self) -> None:
        model = HurdleModel(LogisticRegression(), FractionalLogisticRegressor())
        with self.assertRaisesRegex(ValueError, "not fitted"):
            model.predict(np.zeros(N_FEATURES))

    def test_bad_estimator_types_raise(self) -> None:
        with self.assertRaises(TypeError):
            HurdleModel(None, _FixedRegressor(0.5))
        with self.assertRaises(TypeError):
            HurdleModel(object(), _FixedRegressor(0.5))
        with self.assertRaises(TypeError):
            HurdleModel(_FixedClassifier(0.5), object())
        with self.assertRaises(TypeError):
            HurdleModel(_FixedClassifier(0.5), None)

    def test_non_finite_estimator_output_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-finite"):
            HurdleModel(_NaNClassifier(0.5), _FixedRegressor(0.5)).predict(
                np.zeros(N_FEATURES)
            )
        with self.assertRaisesRegex(ValueError, "non-finite"):
            HurdleModel(_FixedClassifier(0.5), _NaNRegressor(0.5)).predict(
                np.zeros(N_FEATURES)
            )

    def test_wrong_output_length_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "values for"):
            HurdleModel(_ShortClassifier(0.5), _FixedRegressor(0.5)).predict_frame(
                np.zeros((3, N_FEATURES))
            )


class TestRealComponentsIntegration(unittest.TestCase):
    def test_pipeline_plus_fractional_regressor(self) -> None:
        rng = np.random.default_rng(3)
        X = rng.normal(size=(300, N_FEATURES))
        logits = 1.5 * X[:, 0] - 1.0 * X[:, 1]
        y = (logits + rng.normal(scale=0.4, size=300) > 0).astype(int)
        classifier = build_classifier_pipeline(random_state=3).fit(X, y)
        positive = y == 1
        ratios = rng.uniform(0.1, 0.9, size=positive.sum())
        regressor = FractionalLogisticRegressor(alpha=0.1).fit(X[positive], ratios)
        model = HurdleModel(classifier, regressor)

        frame = model.predict_frame(X[:10])
        p = frame.ai_probability
        r = frame.conditional_ai_ratio
        q = frame.estimated_ai_ratio
        self.assertEqual(p.shape, (10,))
        self.assertEqual(r.shape, (10,))
        self.assertTrue(np.all((p >= 0.0) & (p <= 1.0)))
        self.assertTrue(np.all((r > 0.0) & (r < 1.0)))
        np.testing.assert_allclose(q, p * r)

        mapping = _zeros_mapping()
        mapping["loc"] = 10.0
        prediction = model.predict_from_features(mapping)
        self.assertTrue(0.0 <= prediction.ai_probability <= 1.0)
        self.assertTrue(0.0 <= prediction.conditional_ai_ratio <= 1.0)
        self.assertEqual(
            prediction.estimated_ai_ratio,
            prediction.ai_probability * prediction.conditional_ai_ratio,
        )
        self.assertEqual(model.n_features, N_FEATURES)
        self.assertEqual(model.model_version, HURDLE_MODEL_VERSION)
        self.assertIsInstance(HURDLE_MODEL_VERSION, str)

    def test_batch_and_single_prediction_agree(self) -> None:
        rng = np.random.default_rng(5)
        X = rng.normal(size=(120, N_FEATURES))
        y = (X[:, 0] + rng.normal(scale=0.5, size=120) > 0).astype(int)
        classifier = build_classifier_pipeline(random_state=5).fit(X, y)
        positive = y == 1
        ratios = rng.uniform(0.2, 0.8, size=positive.sum())
        regressor = FractionalLogisticRegressor(alpha=0.1).fit(X[positive], ratios)
        model = HurdleModel(classifier, regressor)

        frame = model.predict_frame(X[:3])
        for index in range(3):
            single = model.predict(X[index])
            self.assertAlmostEqual(
                single.ai_probability, frame.ai_probability[index], places=12
            )
            self.assertAlmostEqual(
                single.conditional_ai_ratio,
                frame.conditional_ai_ratio[index],
                places=12,
            )
            self.assertAlmostEqual(
                single.estimated_ai_ratio,
                frame.estimated_ai_ratio[index],
                places=12,
            )

    def test_deterministic_predictions(self) -> None:
        rng = np.random.default_rng(9)
        X = rng.normal(size=(150, N_FEATURES))
        y = (X[:, 0] > 0).astype(int)
        classifiers = [
            build_classifier_pipeline(random_state=9).fit(X, y) for _ in range(2)
        ]
        ratios = rng.uniform(0.1, 0.9, size=int(y.sum()))
        regressors = [
            FractionalLogisticRegressor(alpha=0.1).fit(X[y == 1], ratios)
            for _ in range(2)
        ]
        first = HurdleModel(classifiers[0], regressors[0]).predict_frame(X[:20])
        second = HurdleModel(classifiers[1], regressors[1]).predict_frame(X[:20])
        np.testing.assert_array_equal(first.ai_probability, second.ai_probability)
        np.testing.assert_array_equal(
            first.conditional_ai_ratio, second.conditional_ai_ratio
        )
        np.testing.assert_array_equal(
            first.estimated_ai_ratio, second.estimated_ai_ratio
        )


if __name__ == "__main__":
    unittest.main()
