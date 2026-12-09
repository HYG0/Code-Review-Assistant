"""Tests for code_review_assistant.ml.classifier (LR pipeline + calibration)."""

from __future__ import annotations

import json
import unittest
import warnings

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from code_review_assistant.ml import classifier
from code_review_assistant.ml.schema import FEATURE_NAMES

# sklearn 1.9 deprecates LogisticRegression(penalty=...) in favour of
# l1_ratio; the production contract still pins `penalty`, so silence the
# informational FutureWarning in the test output only.
warnings.filterwarnings(
    "ignore", message="'penalty' was deprecated", category=FutureWarning
)

N_FEATURES = len(FEATURE_NAMES)


def _zeros_mapping() -> dict[str, float]:
    return {name: 0.0 for name in FEATURE_NAMES}


def _synthetic_dataset(
    n: int = 240, seed: int = 7
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, N_FEATURES))
    logits = 1.6 * X[:, 0] - 1.2 * X[:, 1] + 0.5 * X[:, 2]
    y = (logits + rng.normal(scale=0.4, size=n) > 0).astype(int)
    return X, y


class TestBuildPipeline(unittest.TestCase):
    def test_steps_and_parameters(self) -> None:
        pipe = classifier.build_classifier_pipeline(
            C=0.5,
            penalty="l2",
            class_weight={0: 1.0, 1: 2.0},
            solver="lbfgs",
            max_iter=123,
            random_state=7,
        )
        self.assertIsInstance(pipe, Pipeline)
        self.assertEqual(
            [name for name, _step in pipe.steps],
            ["imputer", "scaler", "classifier"],
        )
        imputer = pipe.named_steps["imputer"]
        scaler = pipe.named_steps["scaler"]
        model = pipe.named_steps["classifier"]
        self.assertIsInstance(imputer, SimpleImputer)
        self.assertEqual(imputer.strategy, "median")
        self.assertIsInstance(scaler, StandardScaler)
        self.assertIsInstance(model, LogisticRegression)
        self.assertEqual(model.C, 0.5)
        self.assertEqual(model.penalty, "l2")
        self.assertEqual(model.class_weight, {0: 1.0, 1: 2.0})
        self.assertEqual(model.solver, "lbfgs")
        self.assertEqual(model.max_iter, 123)
        self.assertEqual(model.random_state, 7)

    def test_default_parameters(self) -> None:
        pipe = classifier.build_classifier_pipeline()
        model = pipe.named_steps["classifier"]
        self.assertEqual(model.C, 1.0)
        self.assertEqual(model.penalty, "l2")
        self.assertIsNone(model.class_weight)
        self.assertEqual(model.solver, "lbfgs")
        self.assertEqual(model.max_iter, 5000)
        self.assertEqual(model.random_state, 42)
        self.assertEqual(classifier.CLASSIFIER_MODEL_VERSION, "hca-classifier-v1")

    def test_invalid_parameters(self) -> None:
        with self.assertRaises(ValueError):
            classifier.build_classifier_pipeline(C=0.0)
        with self.assertRaises(ValueError):
            classifier.build_classifier_pipeline(C=float("inf"))
        with self.assertRaises(ValueError):
            classifier.build_classifier_pipeline(max_iter=0)


class TestFeatureAssembly(unittest.TestCase):
    def test_vector_order_and_extra_keys(self) -> None:
        mapping = {name: float(index) for index, name in enumerate(FEATURE_NAMES)}
        shuffled = dict(reversed(list(mapping.items())))
        shuffled["bucket_large"] = 1.0  # ablation-only extra -> ignored
        vector = classifier.features_to_vector(shuffled)
        self.assertEqual(vector.shape, (N_FEATURES,))
        self.assertEqual(vector.dtype, np.float64)
        np.testing.assert_array_equal(vector, np.arange(N_FEATURES, dtype=float))

    def test_nan_is_preserved(self) -> None:
        mapping = _zeros_mapping()
        mapping["maintainability_index"] = float("nan")
        vector = classifier.features_to_vector(mapping)
        self.assertTrue(np.isnan(vector[classifier.FEATURE_NAMES.index("maintainability_index")]))
        self.assertFalse(np.any(np.isnan(np.delete(vector, 0))))

    def test_missing_required_key_raises(self) -> None:
        mapping = _zeros_mapping()
        del mapping["loc"]
        with self.assertRaisesRegex(ValueError, "missing required feature.*loc"):
            classifier.features_to_vector(mapping)

    def test_bad_values_raise(self) -> None:
        for bad_value in ("abc", None, True, float("inf")):
            mapping = _zeros_mapping()
            mapping["loc"] = bad_value  # type: ignore[assignment]
            with self.assertRaises(ValueError, msg=repr(bad_value)):
                classifier.features_to_vector(mapping)
        with self.assertRaises(TypeError):
            classifier.features_to_vector([1.0] * N_FEATURES)  # type: ignore[arg-type]

    def test_build_feature_frame(self) -> None:
        single = classifier.build_feature_frame(_zeros_mapping())
        self.assertEqual(single.shape, (1, N_FEATURES))
        first = _zeros_mapping()
        first["loc"] = 3.0
        second = _zeros_mapping()
        second["loc"] = 7.0
        batch = classifier.build_feature_frame([first, second])
        self.assertEqual(batch.shape, (2, N_FEATURES))
        loc_index = classifier.FEATURE_NAMES.index("loc")
        self.assertEqual(batch[0, loc_index], 3.0)
        self.assertEqual(batch[1, loc_index], 7.0)
        self.assertEqual(classifier.build_feature_frame([]).shape, (0, N_FEATURES))
        with self.assertRaises(TypeError):
            classifier.build_feature_frame("not a mapping")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            classifier.build_feature_frame(None)  # type: ignore[arg-type]


class TestFitAndPredict(unittest.TestCase):
    def test_fit_predict_proba(self) -> None:
        X, y = _synthetic_dataset()
        pipe = classifier.build_classifier_pipeline()
        pipe.fit(X, y)
        probabilities = classifier.predict_ai_probabilities(pipe, X)
        self.assertEqual(probabilities.shape, (X.shape[0],))
        self.assertTrue(np.all(probabilities >= 0.0))
        self.assertTrue(np.all(probabilities <= 1.0))
        # signal check: positive class gets a higher mean probability
        self.assertGreater(probabilities[y == 1].mean(), probabilities[y == 0].mean())
        # matches predict_proba[:, positive index]
        index = classifier.positive_class_index(pipe)
        np.testing.assert_array_equal(
            probabilities, pipe.predict_proba(X)[:, index]
        )

    def test_nan_features_are_imputed(self) -> None:
        X, y = _synthetic_dataset()
        X = X.copy()
        X[::5, 3] = np.nan
        X[1::7, 10] = np.nan
        pipe = classifier.build_classifier_pipeline().fit(X, y)
        probabilities = classifier.predict_ai_probabilities(pipe, X)
        self.assertTrue(np.all(np.isfinite(probabilities)))
        self.assertTrue(np.all((probabilities >= 0.0) & (probabilities <= 1.0)))

    def test_wrong_feature_count_raises(self) -> None:
        X, y = _synthetic_dataset()
        pipe = classifier.build_classifier_pipeline().fit(X, y)
        with self.assertRaises(ValueError):
            classifier.predict_ai_probabilities(pipe, X[:, :5])

    def test_determinism(self) -> None:
        X, y = _synthetic_dataset()
        first = classifier.build_classifier_pipeline().fit(X, y)
        second = classifier.build_classifier_pipeline().fit(X, y)
        np.testing.assert_array_equal(
            classifier.predict_ai_probabilities(first, X),
            classifier.predict_ai_probabilities(second, X),
        )

    def test_positive_class_index(self) -> None:
        X, y = _synthetic_dataset()
        pipe = classifier.build_classifier_pipeline().fit(X, y)
        self.assertEqual(classifier.positive_class_index(pipe), 1)
        with self.assertRaises(ValueError):
            classifier.positive_class_index(LogisticRegression())

    def test_unfitted_estimator_raises(self) -> None:
        X, _y = _synthetic_dataset(n=10)
        with self.assertRaisesRegex(ValueError, "not fitted"):
            classifier.predict_ai_probabilities(LogisticRegression(), X)


class TestCalibration(unittest.TestCase):
    @staticmethod
    def _base_and_calibration() -> tuple[Pipeline, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        X, y = _synthetic_dataset(n=420, seed=11)
        X_train, y_train = X[:200], y[:200]
        X_cal, y_cal = X[200:], y[200:]
        pipe = classifier.build_classifier_pipeline().fit(X_train, y_train)
        return pipe, X_train, y_train, X_cal, y_cal

    def test_none_returns_estimator_unchanged(self) -> None:
        pipe, _X_train, _y_train, X_cal, y_cal = self._base_and_calibration()
        result = classifier.fit_calibrator(pipe, X_cal, y_cal, method="none")
        self.assertIs(result, pipe)

    def test_sigmoid_calibration_uses_calibration_split(self) -> None:
        pipe, _X_train, _y_train, X_cal, y_cal = self._base_and_calibration()
        before = pipe.predict_proba(X_cal).copy()
        calibrated = classifier.fit_calibrator(pipe, X_cal, y_cal, method="sigmoid")
        self.assertIsInstance(calibrated, CalibratedClassifierCV)
        # base estimator is frozen: fitting the calibrator must not modify it
        np.testing.assert_array_equal(before, pipe.predict_proba(X_cal))
        # calibrated probabilities match the calibration prevalence
        probabilities = classifier.predict_ai_probabilities(calibrated, X_cal)
        self.assertTrue(np.all((probabilities >= 0.0) & (probabilities <= 1.0)))
        self.assertAlmostEqual(probabilities.mean(), y_cal.mean(), delta=0.10)

    def test_isotonic_calibration(self) -> None:
        pipe, _X_train, _y_train, X_cal, y_cal = self._base_and_calibration()
        calibrated = classifier.fit_calibrator(pipe, X_cal, y_cal, method="isotonic")
        probabilities = classifier.predict_ai_probabilities(calibrated, X_cal)
        self.assertTrue(np.all(np.isfinite(probabilities)))
        self.assertAlmostEqual(probabilities.mean(), y_cal.mean(), delta=0.15)

    def test_calibration_is_deterministic(self) -> None:
        pipe, _X_train, _y_train, X_cal, y_cal = self._base_and_calibration()
        first = classifier.fit_calibrator(pipe, X_cal, y_cal, method="sigmoid")
        second = classifier.fit_calibrator(pipe, X_cal, y_cal, method="sigmoid")
        np.testing.assert_array_equal(
            classifier.predict_ai_probabilities(first, X_cal),
            classifier.predict_ai_probabilities(second, X_cal),
        )

    def test_invalid_inputs(self) -> None:
        pipe, _X_train, _y_train, X_cal, y_cal = self._base_and_calibration()
        with self.assertRaises(ValueError):
            classifier.fit_calibrator(pipe, X_cal, y_cal, method="platt")
        with self.assertRaises(ValueError):
            classifier.fit_calibrator(pipe, X_cal, y_cal[:-5])
        with self.assertRaises(ValueError):
            classifier.fit_calibrator(pipe, X_cal[:, 0], y_cal)
        with self.assertRaisesRegex(ValueError, "both classes"):
            classifier.fit_calibrator(
                pipe, X_cal, np.zeros_like(y_cal), method="sigmoid"
            )
        with self.assertRaisesRegex(ValueError, "binary"):
            classifier.fit_calibrator(
                pipe, X_cal, np.full_like(y_cal, 2), method="sigmoid"
            )
        with self.assertRaisesRegex(ValueError, "not fitted"):
            classifier.fit_calibrator(
                LogisticRegression(), X_cal, y_cal, method="sigmoid"
            )


if __name__ == "__main__":
    unittest.main()
