"""Production logistic-regression classifier for ``P(has_ai = 1)``.

This module builds the *binary* Hurdle component: a median-imputed,
standardised logistic regression that estimates the probability that a file
contains at least one AI-attributed line.  It also provides feature-vector
assembly in the fixed schema order and optional probability calibration.

Probability semantics
---------------------
``predict_ai_probabilities`` returns ``p = P(has_ai = 1 | X)`` in ``[0, 1]``.
The estimate is *prior-dependent*: it reflects the prevalence of positive files
in whatever data the estimator was trained on, so a calibrated model must be
re-calibrated (or trained) on data whose prevalence matches the deployment
population.  ``p`` is a probability, never a decision: no threshold is applied
anywhere in this module or in the Hurdle product -- deciding whether to flag a
file is a presentation policy of the API/report layer, not a property of the
model.

Calibration
-----------
``fit_calibrator`` wraps an already-fitted estimator in a
``CalibratedClassifierCV(FrozenEstimator(estimator))`` and fits **only** on the
provided calibration split (``X_cal``, ``y_cal``); the base estimator is frozen
and the calibration data must be disjoint from the data used to fit it.
Supported methods: ``"none"`` (identity, no calibration), ``"sigmoid"``
(Platt scaling) and ``"isotonic"`` (non-parametric, needs more data).

Feature assembly
----------------
``features_to_vector`` / ``build_feature_frame`` emit values in exactly
``schema.FEATURE_NAMES`` order, keep ``NaN`` values intact (the pipeline's
``SimpleImputer(strategy="median")`` handles them) and ignore extra keys (e.g.
ablation-only columns).  Missing required keys raise ``ValueError`` so a schema
mismatch cannot silently become all-NaN rows.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.exceptions import NotFittedError
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from .schema import FEATURE_NAMES

__all__ = [
    "CLASSIFIER_MODEL_VERSION",
    "CALIBRATION_METHODS",
    "FEATURE_NAMES",
    "build_classifier_pipeline",
    "build_feature_frame",
    "features_to_vector",
    "fit_calibrator",
    "positive_class_index",
    "predict_ai_probabilities",
]

#: Version of the classifier artefact contract (feature order + preprocessing +
#: estimator configuration).  Store it next to model weights.
CLASSIFIER_MODEL_VERSION = "hca-classifier-v1"

#: Supported probability-calibration modes for :func:`fit_calibrator`.
CALIBRATION_METHODS = ("none", "sigmoid", "isotonic")

#: Label of the positive class in ``P(has_ai = 1)``.
_POSITIVE_CLASS = 1


# ---------------------------------------------------------------------------
# Feature assembly
# ---------------------------------------------------------------------------
def _require_mapping(features: Any) -> Mapping[str, float]:
    if not isinstance(features, Mapping):
        raise TypeError(
            "features must be a mapping name -> value, "
            f"got {type(features).__name__}"
        )
    return features


def _as_feature_value(name: str, value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError(f"feature {name!r} must be numeric, got bool")
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"feature {name!r} is not numeric: {value!r}"
        ) from error
    if not np.isfinite(result) and not np.isnan(result):
        raise ValueError(f"feature {name!r} must be finite or NaN, got {result!r}")
    return result


def _ordered_values(features: Mapping[str, float]) -> list[float]:
    """Validate a feature mapping and return values in FEATURE_NAMES order."""
    mapping = _require_mapping(features)
    missing = [name for name in FEATURE_NAMES if name not in mapping]
    if missing:
        raise ValueError(
            "missing required feature(s): "
            + ", ".join(missing)
            + f"; expected schema {CLASSIFIER_MODEL_VERSION} with "
            + f"{len(FEATURE_NAMES)} features"
        )
    return [_as_feature_value(name, mapping[name]) for name in FEATURE_NAMES]


def features_to_vector(features: Mapping[str, float]) -> np.ndarray:
    """Return one feature vector of shape ``(len(FEATURE_NAMES),)`` float64.

    Values are ordered by ``FEATURE_NAMES`` (mapping insertion order is
    irrelevant), ``NaN`` is preserved, extra keys are ignored and missing
    required keys raise ``ValueError``.
    """
    return np.asarray(_ordered_values(features), dtype=np.float64)


def build_feature_frame(
    features: Mapping[str, float] | Iterable[Mapping[str, float]],
) -> np.ndarray:
    """Return a ``(n_samples, len(FEATURE_NAMES))`` float64 feature matrix.

    Accepts a single feature mapping (``n_samples == 1``) or an iterable of
    mappings.  Columns follow ``FEATURE_NAMES`` exactly, ``NaN`` is preserved
    (imputation is the classifier pipeline's job) and extra keys are ignored.
    A bare string/None/array is rejected with ``TypeError`` -- this helper is for
    name->value mappings only.
    """
    if isinstance(features, Mapping):
        return features_to_vector(features).reshape(1, -1)
    if isinstance(features, (str, bytes)) or not isinstance(features, Iterable):
        raise TypeError(
            "features must be a mapping or an iterable of mappings, "
            f"got {type(features).__name__}"
        )
    rows = [features_to_vector(item) for item in features]
    if not rows:
        return np.empty((0, len(FEATURE_NAMES)), dtype=np.float64)
    return np.vstack(rows)


# ---------------------------------------------------------------------------
# Estimator construction
# ---------------------------------------------------------------------------
def build_classifier_pipeline(
    *,
    C: float = 1.0,
    penalty: str = "l2",
    class_weight: str | dict[int, float] | None = None,
    solver: str = "lbfgs",
    max_iter: int = 5000,
    random_state: int = 42,
) -> Pipeline:
    """Build the production ``P(has_ai = 1)`` classifier pipeline.

    Steps (in order): ``imputer`` (``SimpleImputer(strategy="median")``),
    ``scaler`` (``StandardScaler``) and ``classifier`` (``LogisticRegression``
    with the given hyper-parameters).  The pipeline expects features in
    ``schema.FEATURE_NAMES`` order and handles NaN via median imputation; it is
    deliberately *unfitted* -- call ``.fit(X, y)`` and optionally
    :func:`fit_calibrator`.
    """
    if not np.isfinite(C) or C <= 0.0:
        raise ValueError("C must be a finite positive number")
    if int(max_iter) <= 0:
        raise ValueError("max_iter must be a positive integer")
    # `penalty` is passed explicitly on purpose: the Hurdle contract pins the
    # regularisation parameter, and callers/tests inspect it.  sklearn 1.9 emits
    # a FutureWarning about `penalty` being phased out in favour of `l1_ratio`;
    # behaviour is unchanged ("l2" == l1_ratio=0) until sklearn 1.10.
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    C=C,
                    penalty=penalty,
                    class_weight=class_weight,
                    solver=solver,
                    max_iter=max_iter,
                    random_state=random_state,
                ),
            ),
        ]
    )


# ---------------------------------------------------------------------------
# Fitted-state and probability helpers
# ---------------------------------------------------------------------------
def _require_fitted(estimator: Any, role: str) -> None:
    try:
        check_is_fitted(estimator)
    except NotFittedError as error:
        raise ValueError(
            f"{role} is not fitted; fit the estimator before prediction"
        ) from error
    except TypeError as error:  # non-estimator object without fitted attributes
        raise ValueError(
            f"{role} is not a fitted estimator: {error}"
        ) from error


def positive_class_index(estimator: Any) -> int:
    """Index of class ``1`` in ``estimator.classes_`` (``predict_proba`` column).

    Raises ``ValueError`` when the estimator is unfitted or does not expose the
    positive class, so ``predict_proba[:, positive_class_index(...)]`` is always
    ``P(has_ai = 1)`` and never silently ``P(has_ai = 0)``.
    """
    _require_fitted(estimator, "estimator")
    classes = getattr(estimator, "classes_", None)
    if classes is None:
        raise ValueError("estimator does not expose classes_")
    matches = np.flatnonzero(np.asarray(classes) == _POSITIVE_CLASS)
    if matches.size != 1:
        raise ValueError(
            "estimator classes must contain exactly one positive class "
            f"{_POSITIVE_CLASS}, got {list(classes)!r}"
        )
    return int(matches[0])


def predict_ai_probabilities(estimator: Any, X: Any) -> np.ndarray:
    """Return ``P(has_ai = 1 | X)`` for a 2-D feature matrix.

    ``NaN`` values are allowed and handled by the pipeline's imputer.  Output is
    clipped to ``[0, 1]`` as a numerical safeguard and returned as float64.
    """
    _require_fitted(estimator, "estimator")
    matrix = np.asarray(X, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("X must be a 2-dimensional array")
    if matrix.shape[0] == 0:
        raise ValueError("X must contain at least one sample")
    raw = estimator.predict_proba(matrix)
    probabilities = np.asarray(raw, dtype=np.float64)
    if probabilities.ndim != 2:
        raise ValueError("estimator.predict_proba() must return a 2-D array")
    index = positive_class_index(estimator)
    if index >= probabilities.shape[1]:
        raise ValueError(
            "positive class index is outside predict_proba output columns"
        )
    positive = np.clip(probabilities[:, index], 0.0, 1.0)
    if not np.all(np.isfinite(positive)):
        raise ValueError("estimator.predict_proba() produced non-finite values")
    return positive


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------
def fit_calibrator(
    estimator: Any,
    X_cal: Any,
    y_cal: Any,
    method: str = "sigmoid",
) -> Any:
    """Fit probability calibration on a dedicated calibration split.

    Parameters
    ----------
    estimator : fitted classifier
        The already-fitted base estimator (e.g. a pipeline from
        :func:`build_classifier_pipeline`).  It is frozen and never re-fitted.
    X_cal, y_cal : array-like
        Calibration features/labels, disjoint from the base estimator's training
        data.  ``y_cal`` must be binary (0/1) and contain both classes.
    method : {"none", "sigmoid", "isotonic"}, default="sigmoid"
        ``"none"`` returns the estimator unchanged; the other two fit a
        ``CalibratedClassifierCV`` with ``FrozenEstimator`` on the calibration
        data only.

    Returns
    -------
    estimator or CalibratedClassifierCV
        An object exposing ``predict_proba`` whose positive column is
        ``P(has_ai = 1)``.  Calibration is deterministic (no randomness).
    """
    if method not in CALIBRATION_METHODS:
        raise ValueError(
            f"method must be one of {CALIBRATION_METHODS}, got {method!r}"
        )
    _require_fitted(estimator, "estimator")
    matrix = np.asarray(X_cal, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("X_cal must be a 2-dimensional array")
    if matrix.shape[0] == 0:
        raise ValueError("X_cal must contain at least one sample")
    labels = np.asarray(y_cal, dtype=np.float64).ravel()
    if labels.shape[0] != matrix.shape[0]:
        raise ValueError(
            f"X_cal and y_cal have inconsistent numbers of samples: "
            f"{matrix.shape[0]} != {labels.shape[0]}"
        )
    if not np.all(np.isfinite(labels)):
        raise ValueError("y_cal contains NaN or infinite values")
    unique = np.unique(labels)
    if not np.all(np.isin(unique, (0.0, 1.0))):
        raise ValueError("y_cal must be binary (0/1)")
    if unique.size != 2:
        raise ValueError(
            "y_cal must contain both classes for probability calibration"
        )
    if method == "none":
        return estimator
    calibrated = CalibratedClassifierCV(
        FrozenEstimator(estimator),
        method=method,
    )
    calibrated.fit(matrix, labels.astype(int))
    return calibrated
