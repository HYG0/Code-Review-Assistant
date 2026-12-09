"""Hurdle-model combiner: ``q = p * r`` for AI-code estimation.

The Hurdle Model has two components:

1. a binary classifier estimating ``p = P(has_ai = 1 | X)`` -- the probability
   that the file contains at least one AI-attributed line;
2. a fractional regressor estimating ``r = E[ai_ratio | has_ai = 1, X]`` -- the
   expected share of AI lines *conditional on AI being present* (trained on
   positive files only, ``ai_ratio in (0, 1]``).

:class:`HurdleModel` combines fitted components into the unconditional estimate

    q = p * r

where ``q`` is the expected AI-line ratio of the file (``E[ai_ratio]``).  All
three values are probabilities/ratios in ``[0, 1]`` and are clipped to that
range as a numerical safeguard.  ``r`` is still computed for objects where
``has_ai`` is unlikely; the *estimated* (unconditional) share ``q`` is the value
whose semantics require the multiplication by ``p`` -- do not interpret ``r``
alone as a file-level AI share for negative files.

No decision threshold is applied here (and none should be applied to ``q``):
the model returns estimates; flagging a file is a presentation policy of the
API/report layer.  The combiner never re-fits components; callers fit, validate
and calibrate the classifier and fit the fractional regressor separately, then
construct ``HurdleModel(classifier, regressor)`` from the fitted objects.

Feature input is the fixed schema v2 vector (``schema.FEATURE_NAMES``, 43
columns).  :meth:`HurdleModel.predict_from_features` accepts a name->value
mapping and orders/validates it through
:func:`code_review_assistant.ml.classifier.features_to_vector`; matrices use
exactly the same column order.  The Hurdle combiner requires a *finite* feature
matrix: missing/uncomputable values (``NaN``) must be resolved before calling it
(production gates ML inference on ``syntax_ok`` / significant-line checks).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

from .classifier import features_to_vector, predict_ai_probabilities
from .schema import FEATURE_NAMES

__all__ = [
    "HURDLE_MODEL_VERSION",
    "HurdleFramePrediction",
    "HurdleModel",
    "HurdlePrediction",
]

#: Version of the Hurdle combiner contract (feature schema + p/r/q semantics).
HURDLE_MODEL_VERSION = "hca-hurdle-v1"


# ---------------------------------------------------------------------------
# Prediction containers
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class HurdlePrediction:
    """Prediction for one file.

    Attributes
    ----------
    ai_probability : float
        ``p = P(has_ai = 1 | X)`` in ``[0, 1]``.
    conditional_ai_ratio : float
        ``r = E[ai_ratio | has_ai = 1, X]`` in ``[0, 1]``.
    estimated_ai_ratio : float
        ``q = p * r`` in ``[0, 1]`` -- unconditional expected AI-line share.
    """

    ai_probability: float
    conditional_ai_ratio: float
    estimated_ai_ratio: float

    def to_dict(self) -> dict[str, float]:
        """JSON-serialisable representation with plain ``float`` values."""
        return {
            "ai_probability": float(self.ai_probability),
            "conditional_ai_ratio": float(self.conditional_ai_ratio),
            "estimated_ai_ratio": float(self.estimated_ai_ratio),
        }


@dataclass(frozen=True)
class HurdleFramePrediction:
    """Batch prediction: three arrays of length ``n_samples``."""

    ai_probability: np.ndarray
    conditional_ai_ratio: np.ndarray
    estimated_ai_ratio: np.ndarray

    def to_dict(self) -> dict[str, list[float]]:
        """JSON-serialisable representation (lists of plain ``float``)."""
        return {
            "ai_probability": [float(value) for value in self.ai_probability],
            "conditional_ai_ratio": [
                float(value) for value in self.conditional_ai_ratio
            ],
            "estimated_ai_ratio": [
                float(value) for value in self.estimated_ai_ratio
            ],
        }


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------
def _ensure_fitted(estimator: Any, role: str) -> None:
    try:
        check_is_fitted(estimator)
    except NotFittedError as error:
        raise ValueError(
            f"{role} is not fitted; fit it before constructing a HurdleModel"
        ) from error
    except TypeError as error:
        raise ValueError(
            f"{role} is not a fitted estimator: {error}"
        ) from error


def _feature_matrix(X: Any, *, single: bool) -> np.ndarray:
    try:
        matrix = np.asarray(X, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"X must be a numeric array: {error}") from error
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    if matrix.ndim != 2:
        raise ValueError("X must be a 2-dimensional feature matrix")
    if matrix.shape[0] == 0:
        raise ValueError("X must contain at least one sample")
    if matrix.shape[1] != len(FEATURE_NAMES):
        raise ValueError(
            f"X has {matrix.shape[1]} features, expected {len(FEATURE_NAMES)} "
            f"({HURDLE_MODEL_VERSION} feature schema)"
        )
    if not np.all(np.isfinite(matrix)):
        raise ValueError(
            "X contains NaN or infinite values; HurdleModel requires finite "
            "features (resolve missing features before prediction)"
        )
    if single and matrix.shape[0] != 1:
        raise ValueError(
            "predict() expects exactly one sample; use predict_frame() for batches"
        )
    return matrix


def _probability_array(values: Any, name: str, expected: int) -> np.ndarray:
    try:
        array = np.asarray(values, dtype=np.float64).ravel()
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} returned a non-numeric value: {error}") from error
    if array.shape[0] != expected:
        raise ValueError(
            f"{name} returned {array.shape[0]} values for {expected} samples"
        )
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} returned non-finite values")
    return np.clip(array, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Hurdle model
# ---------------------------------------------------------------------------
class HurdleModel:
    """Combine a calibrated ``P(has_ai)`` classifier and a fractional ``r`` regressor.

    Parameters
    ----------
    classifier : fitted estimator
        Must expose ``predict_proba`` / ``classes_``; typically a pipeline from
        :func:`code_review_assistant.ml.classifier.build_classifier_pipeline`,
        optionally wrapped by
        :func:`code_review_assistant.ml.classifier.fit_calibrator`.
    regressor : fitted estimator
        Must expose ``predict`` returning fractional values in ``[0, 1]``;
        typically a fitted ``FractionalLogisticRegressor`` trained on positive
        files only.

    Attributes
    ----------
    n_features : int
        Number of features (always ``len(schema.FEATURE_NAMES)``, i.e. 43).
    model_version : str
        ``HURDLE_MODEL_VERSION`` of the combiner contract.
    """

    model_version = HURDLE_MODEL_VERSION
    n_features = len(FEATURE_NAMES)

    def __init__(self, classifier: Any, regressor: Any) -> None:
        if classifier is None or not hasattr(classifier, "predict_proba"):
            raise TypeError(
                "classifier must be a fitted estimator exposing predict_proba()"
            )
        if regressor is None or not hasattr(regressor, "predict"):
            raise TypeError(
                "regressor must be a fitted estimator exposing predict()"
            )
        self.classifier = classifier
        self.regressor = regressor

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"HurdleModel(classifier={type(self.classifier).__name__}, "
            f"regressor={type(self.regressor).__name__}, "
            f"version={HURDLE_MODEL_VERSION})"
        )

    # ------------------------------------------------------------- components
    def probabilities(self, X: Any) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(p, r)`` arrays for a feature matrix (2-D, finite)."""
        matrix = _feature_matrix(X, single=False)
        _ensure_fitted(self.classifier, "classifier")
        _ensure_fitted(self.regressor, "regressor")
        p = predict_ai_probabilities(self.classifier, matrix)
        r = _probability_array(
            self.regressor.predict(matrix), "regressor.predict", matrix.shape[0]
        )
        p = _probability_array(p, "classifier.predict_proba", matrix.shape[0])
        return p, r

    def probabilities_for_features(
        self, features: Mapping[str, float]
    ) -> tuple[float, float]:
        """Return ``(p, r)`` for one name->value feature mapping."""
        vector = features_to_vector(features)
        p, r = self.probabilities(vector.reshape(1, -1))
        return float(p[0]), float(r[0])

    # ------------------------------------------------------------- prediction
    def predict(self, X: Any) -> HurdlePrediction:
        """Predict ``p``, ``r`` and ``q = p * r`` for exactly one sample."""
        matrix = _feature_matrix(X, single=True)
        p, r = self.probabilities(matrix)
        return self._build_prediction(p[0], r[0])

    def predict_from_features(
        self, features: Mapping[str, float]
    ) -> HurdlePrediction:
        """Predict for a single name->value feature mapping (schema order enforced)."""
        vector = features_to_vector(features)
        return self.predict(vector)

    def predict_frame(self, X: Any) -> HurdleFramePrediction:
        """Predict ``p``, ``r`` and ``q = p * r`` for a batch of samples."""
        matrix = _feature_matrix(X, single=False)
        p, r = self.probabilities(matrix)
        q = np.clip(p * r, 0.0, 1.0)
        return HurdleFramePrediction(
            ai_probability=p,
            conditional_ai_ratio=r,
            estimated_ai_ratio=q,
        )

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _build_prediction(p: float, r: float) -> HurdlePrediction:
        ai_probability = float(p)
        conditional_ai_ratio = float(r)
        estimated = float(np.clip(ai_probability * conditional_ai_ratio, 0.0, 1.0))
        return HurdlePrediction(
            ai_probability=ai_probability,
            conditional_ai_ratio=conditional_ai_ratio,
            estimated_ai_ratio=estimated,
        )
