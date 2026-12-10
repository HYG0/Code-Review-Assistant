"""Production ML inference: trusted Hurdle-model artefacts -> ``AiAnalysis``.

The predictor is the only place in the online service that loads model weights.
It deliberately knows nothing about file paths supplied by users: the model
directory comes from application configuration (an explicit constructor
argument), and inside it *only* three fixed artefacts are ever touched:

    <model_dir>/classifier.joblib   fitted P(has_ai=1) estimator (predict_proba)
    <model_dir>/regressor.joblib    fitted fractional E[ai_ratio | has_ai=1] model
    <model_dir>/metadata.json       JSON contract validated before any joblib load

``metadata.json`` contract (schema version 1)::

    {
      "artifact_schema_version": "1",
      "model_version": "1.0.0",
      "feature_schema_version": "hca-file-features-v2",
      "feature_schema_hash": "<sha256 from ml.schema.schema_hash()>",
      "feature_names": ["...43 names in FEATURE_NAMES order..."],
      "hurdle_model_version": "hca-hurdle-v1",
      "classifier": {
        "artifact": "classifier.joblib",
        "model_version": "hca-classifier-v1",
        "calibration": "none" | "sigmoid" | "isotonic"
      },
      "regressor": {
        "artifact": "regressor.joblib",
        "model_version": "<regressor artefact version>"
      },
      "dependencies": {
        "scikit_learn": "1.9.1",
        "numpy": "2.5.5",
        "joblib": "1.6.0"
      }
    }

Validation is strict: schema version/hash, exact feature names and order,
component versions, calibration method, and sklearn/numpy major.minor
compatibility (``version_policy="warn"`` by default, ``"raise"`` to refuse).
Artifact paths are never taken from metadata; a metadata field pointing outside
the fixed names is rejected.

Runtime behaviour
-----------------
* lazy loading once per process is guaranteed by a module-level cache; repeated
  predictors pointing at the same directory share one loaded model;
* ``predict()`` returns :class:`AiAnalysis` with ``status="available"`` on
  success and never raises for a missing/broken artefact: it degrades to
  ``status="model_unavailable"`` (set ``raise_on_unavailable=True`` to raise a
  :class:`ModelArtifactError` instead);
* feature values that are ``NaN`` are *not* imputed here: they are passed to the
  sklearn pipelines, whose ``SimpleImputer`` handles missing values exactly as
  during training.  Infinite values and non-numeric feature values are rejected;
* predictions are clipped to ``[0, 1]``; non-finite model output degrades to
  ``model_unavailable``;
* ``significant_lines`` below ``schema.MIN_SIGNIFICANT_LINES`` yields
  ``status="insufficient_code"``;
* the remaining statuses (``syntax_error``, ``unsupported_language``) are
  produced by the API layer using the exported constants.

This module performs no network I/O.
"""

from __future__ import annotations

import importlib.metadata
import json
import math
import threading
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from .classifier import (
    CALIBRATION_METHODS,
    CLASSIFIER_MODEL_VERSION,
    features_to_vector,
    predict_ai_probabilities,
)
from .hurdle import HURDLE_MODEL_VERSION, HurdleModel
from .schema import (
    FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    MIN_SIGNIFICANT_LINES,
    schema_hash,
)

__all__ = [
    "ANALYSIS_STATUSES",
    "ARTIFACT_SCHEMA_VERSION",
    "CLASSIFIER_ARTIFACT",
    "METADATA_ARTIFACT",
    "MIN_SIGNIFICANT_LINES",
    "REGRESSOR_ARTIFACT",
    "STATUS_AVAILABLE",
    "STATUS_INSUFFICIENT_CODE",
    "STATUS_MODEL_UNAVAILABLE",
    "STATUS_SYNTAX_ERROR",
    "STATUS_UNSUPPORTED_LANGUAGE",
    "AICodePredictor",
    "AiAnalysis",
    "ModelArtifactError",
    "PredictorError",
    "clear_artifact_cache",
    "load_predictor",
    "status_for_significant_lines",
    "unavailable_analysis",
]

#: Version of the metadata contract validated by :class:`AICodePredictor`.
ARTIFACT_SCHEMA_VERSION = "1"

CLASSIFIER_ARTIFACT = "classifier.joblib"
REGRESSOR_ARTIFACT = "regressor.joblib"
METADATA_ARTIFACT = "metadata.json"

#: Status values of the product ``ai_analysis`` block.
STATUS_AVAILABLE = "available"
STATUS_MODEL_UNAVAILABLE = "model_unavailable"
STATUS_INSUFFICIENT_CODE = "insufficient_code"
STATUS_SYNTAX_ERROR = "syntax_error"
STATUS_UNSUPPORTED_LANGUAGE = "unsupported_language"
ANALYSIS_STATUSES = frozenset(
    {
        STATUS_AVAILABLE,
        STATUS_MODEL_UNAVAILABLE,
        STATUS_INSUFFICIENT_CODE,
        STATUS_SYNTAX_ERROR,
        STATUS_UNSUPPORTED_LANGUAGE,
    }
)

#: Policies for a sklearn/numpy major.minor mismatch with the trained artefact.
VERSION_POLICIES = frozenset({"warn", "raise"})

_METADATA_REQUIRED_KEYS = (
    "artifact_schema_version",
    "model_version",
    "feature_schema_version",
    "feature_schema_hash",
    "feature_names",
    "classifier",
    "regressor",
    "dependencies",
)
_COMPONENT_REQUIRED_KEYS = ("artifact", "model_version")
_DEPENDENCY_KEYS = ("scikit_learn", "numpy")


class ModelArtifactError(RuntimeError):
    """Raised when trusted model artefacts are missing, invalid or incompatible."""


class PredictorError(RuntimeError):
    """Raised when inference fails unexpectedly (strict mode only)."""


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AiAnalysis:
    """One ML prediction for the API ``ai_analysis`` block.

    ``status`` is one of :data:`ANALYSIS_STATUSES`.  Numeric fields are ``None``
    whenever the status is not ``available``; when available they are in
    ``[0, 1]`` and ``estimated_ai_ratio == ai_probability * conditional_ai_ratio``
    (up to floating-point rounding).
    """

    status: str
    ai_probability: float | None = None
    conditional_ai_ratio: float | None = None
    estimated_ai_ratio: float | None = None
    model_version: str | None = None

    def __post_init__(self) -> None:
        if self.status not in ANALYSIS_STATUSES:
            raise ValueError(f"unknown ai_analysis status: {self.status!r}")
        values = (
            self.ai_probability,
            self.conditional_ai_ratio,
            self.estimated_ai_ratio,
        )
        if self.status == STATUS_AVAILABLE:
            if any(value is None for value in values):
                raise ValueError(
                    "an available analysis requires all three numeric estimates"
                )
            for name, value in zip(
                ("ai_probability", "conditional_ai_ratio", "estimated_ai_ratio"),
                values,
            ):
                if not math.isfinite(float(value)) or not 0.0 <= float(value) <= 1.0:
                    raise ValueError(f"{name} must be finite and in [0, 1]")
        else:
            if any(value is not None for value in values):
                raise ValueError(
                    f"status {self.status!r} must not carry numeric estimates"
                )

    def as_dict(self) -> dict[str, Any]:
        """JSON-friendly representation (``None`` stays ``None``)."""
        return {
            "status": self.status,
            "ai_probability": self.ai_probability,
            "conditional_ai_ratio": self.conditional_ai_ratio,
            "estimated_ai_ratio": self.estimated_ai_ratio,
            "model_version": self.model_version,
        }

    #: Alias mirroring ``HurdlePrediction.to_dict`` for report/API layers.
    to_dict = as_dict


def status_for_significant_lines(significant_lines: int) -> str:
    """Module-level alias for :meth:`AICodePredictor.significant_lines_status`."""
    return AICodePredictor.significant_lines_status(significant_lines)


def unavailable_analysis(
    status: str, *, model_version: str | None = None
) -> AiAnalysis:
    """Build a non-``available`` analysis for statuses decided outside the model.

    ``syntax_error`` / ``unsupported_language`` / ``insufficient_code`` /
    ``model_unavailable`` are all represented with ``None`` numeric fields so a
    degraded response can never look like a genuine ``0.0`` prediction.
    """
    return AiAnalysis(status=status, model_version=model_version)


# ---------------------------------------------------------------------------
# Loaded artefacts (per model directory, cached per process)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _LoadedArtifacts:
    model_dir: Path
    metadata: dict[str, Any]
    classifier: Any
    regressor: Any
    hurdle_model: HurdleModel
    model_version: str

    def predict_vector(self, vector: np.ndarray) -> tuple[float, float, float]:
        """Return ``(p, r, q)`` for one schema-ordered feature vector.

        ``NaN`` features are passed through to the sklearn pipelines so their
        ``SimpleImputer`` applies the training-time imputation; the ``HurdleModel``
        itself requires finite features, so it is used only on the finite path
        and the identical ``q = clip(p * r)`` formula is applied otherwise.
        """
        matrix = vector.reshape(1, -1)
        if np.all(np.isfinite(matrix)):
            prediction = self.hurdle_model.predict(matrix)
            return (
                float(prediction.ai_probability),
                float(prediction.conditional_ai_ratio),
                float(prediction.estimated_ai_ratio),
            )
        p = float(predict_ai_probabilities(self.classifier, matrix)[0])
        raw_r = np.asarray(self.regressor.predict(matrix), dtype=float).ravel()
        if raw_r.size != 1:
            raise PredictorError(
                f"regressor.predict() returned {raw_r.size} values for one sample"
            )
        r = float(np.clip(raw_r[0], 0.0, 1.0))
        if not math.isfinite(p) or not math.isfinite(r):
            raise PredictorError("model produced non-finite p/r values")
        p = float(np.clip(p, 0.0, 1.0))
        q = float(np.clip(p * r, 0.0, 1.0))
        return p, r, q


_ARTIFACT_CACHE: dict[tuple[Path, str], _LoadedArtifacts] = {}
_CACHE_LOCK = threading.Lock()


def clear_artifact_cache() -> None:
    """Drop the process-wide artefact cache (tests / model hot-swap)."""
    with _CACHE_LOCK:
        _ARTIFACT_CACHE.clear()


# ---------------------------------------------------------------------------
# Metadata / artefact validation
# ---------------------------------------------------------------------------
def _expected_artifact_path(model_dir: Path, filename: str) -> Path:
    """Resolve one of the fixed artefact names inside ``model_dir`` only.

    Metadata never supplies paths; this function refuses symlinks/relative
    escapes so a malicious directory cannot redirect joblib to another file.
    """
    if filename not in (CLASSIFIER_ARTIFACT, REGRESSOR_ARTIFACT, METADATA_ARTIFACT):
        raise ModelArtifactError(f"unexpected artifact name: {filename!r}")
    root = model_dir.resolve()
    path = (root / filename).resolve()
    if path.parent != root:
        raise ModelArtifactError(
            f"artifact {filename!r} resolves outside the model directory"
        )
    if not path.is_file():
        raise ModelArtifactError(f"missing required model artifact: {path}")
    return path


def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ModelArtifactError(f"metadata field {name!r} must be an object")
    return value


def _require_string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ModelArtifactError(f"metadata field {name!r} must be a non-empty string")
    return value


def _major_minor(version: str) -> tuple[int, int]:
    parts = str(version).split(".")
    if len(parts) < 2:
        raise ModelArtifactError(f"cannot parse version {version!r}")
    try:
        return int(parts[0]), int(parts[1])
    except ValueError as error:
        raise ModelArtifactError(f"cannot parse version {version!r}") from error


def _installed_version(distribution: str) -> str:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError as error:  # pragma: no cover
        raise ModelArtifactError(
            f"required package {distribution!r} is not installed"
        ) from error


def _check_dependency_compatibility(
    metadata: Mapping[str, Any], version_policy: str
) -> None:
    dependencies = _require_mapping(
        metadata.get("dependencies"), "dependencies"
    )
    installed = {
        "numpy": np.__version__,
        "scikit_learn": _installed_version("scikit-learn"),
    }
    for key in _DEPENDENCY_KEYS:
        if key not in dependencies:
            raise ModelArtifactError(
                f"metadata dependencies are missing {key!r}"
            )
        recorded = _require_string(dependencies[key], f"dependencies.{key}")
        if _major_minor(recorded) == _major_minor(installed[key]):
            continue
        message = (
            f"{key} version mismatch: model was trained with {recorded}, "
            f"running with {installed[key]}"
        )
        if version_policy == "raise":
            raise ModelArtifactError(message)
        warnings.warn(message, RuntimeWarning, stacklevel=3)


def _validate_metadata(
    model_dir: Path, version_policy: str
) -> dict[str, Any]:
    """Load and validate ``metadata.json`` (never loads model weights)."""
    if version_policy not in VERSION_POLICIES:
        raise ValueError(
            f"version_policy must be one of {sorted(VERSION_POLICIES)}"
        )
    metadata_path = _expected_artifact_path(model_dir, METADATA_ARTIFACT)
    try:
        with metadata_path.open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)
    except (OSError, json.JSONDecodeError) as error:
        raise ModelArtifactError(
            f"cannot read metadata {metadata_path}: {error}"
        ) from error
    if not isinstance(metadata, dict):
        raise ModelArtifactError("metadata.json must contain a JSON object")
    missing = [key for key in _METADATA_REQUIRED_KEYS if key not in metadata]
    if missing:
        raise ModelArtifactError(f"metadata is missing required keys: {missing}")

    if metadata["artifact_schema_version"] != ARTIFACT_SCHEMA_VERSION:
        raise ModelArtifactError(
            "unsupported artifact schema version: "
            f"{metadata['artifact_schema_version']!r} != {ARTIFACT_SCHEMA_VERSION!r}"
        )
    _require_string(metadata["model_version"], "model_version")
    if metadata["feature_schema_version"] != FEATURE_SCHEMA_VERSION:
        raise ModelArtifactError(
            "feature schema version mismatch: model="
            f"{metadata['feature_schema_version']!r}, code={FEATURE_SCHEMA_VERSION!r}"
        )
    if metadata["feature_schema_hash"] != schema_hash():
        raise ModelArtifactError(
            "feature schema hash mismatch: the model was trained with a "
            "different feature schema"
        )
    feature_names = metadata["feature_names"]
    if not isinstance(feature_names, list) or list(feature_names) != list(FEATURE_NAMES):
        raise ModelArtifactError(
            "feature_names in metadata do not match schema.FEATURE_NAMES order"
        )
    hurdle_version = metadata.get("hurdle_model_version")
    if hurdle_version is not None and hurdle_version != HURDLE_MODEL_VERSION:
        raise ModelArtifactError(
            f"hurdle model version mismatch: {hurdle_version!r} != "
            f"{HURDLE_MODEL_VERSION!r}"
        )

    classifier = _require_mapping(metadata["classifier"], "classifier")
    regressor = _require_mapping(metadata["regressor"], "regressor")
    for role, component, expected_artifact in (
        ("classifier", classifier, CLASSIFIER_ARTIFACT),
        ("regressor", regressor, REGRESSOR_ARTIFACT),
    ):
        for key in _COMPONENT_REQUIRED_KEYS:
            if key not in component:
                raise ModelArtifactError(
                    f"metadata field {role!r} is missing {key!r}"
                )
        model_version = _require_string(
            component["model_version"], f"{role}.model_version"
        )
        artifact = _require_string(component["artifact"], f"{role}.artifact")
        if artifact != expected_artifact:
            raise ModelArtifactError(
                f"{role}.artifact must be {expected_artifact!r}, got {artifact!r}; "
                "artifact paths are fixed and never taken from metadata"
            )
        if role == "classifier":
            if model_version != CLASSIFIER_MODEL_VERSION:
                raise ModelArtifactError(
                    f"classifier model version mismatch: {model_version!r} != "
                    f"{CLASSIFIER_MODEL_VERSION!r}"
                )
            method = component.get("calibration")
            if method not in CALIBRATION_METHODS:
                raise ModelArtifactError(
                    f"unknown classifier calibration method: {method!r}; "
                    f"expected one of {list(CALIBRATION_METHODS)}"
                )
    _check_dependency_compatibility(metadata, version_policy)
    return metadata


def _load_artifacts(model_dir: Path, version_policy: str) -> _LoadedArtifacts:
    """Cache-aware trusted load of metadata + classifier + regressor."""
    key = (model_dir.resolve(), version_policy)
    with _CACHE_LOCK:
        cached = _ARTIFACT_CACHE.get(key)
    if cached is not None:
        return cached
    if not model_dir.is_dir():
        raise ModelArtifactError(f"model directory does not exist: {model_dir}")
    metadata = _validate_metadata(model_dir, version_policy)
    classifier_path = _expected_artifact_path(model_dir, CLASSIFIER_ARTIFACT)
    regressor_path = _expected_artifact_path(model_dir, REGRESSOR_ARTIFACT)
    try:
        classifier = joblib.load(classifier_path)
        regressor = joblib.load(regressor_path)
    except Exception as error:
        raise ModelArtifactError(
            f"cannot load model artifacts from {model_dir}: {error}"
        ) from error
    if not hasattr(classifier, "predict_proba"):
        raise ModelArtifactError(
            "classifier artifact must expose predict_proba()"
        )
    if not hasattr(regressor, "predict"):
        raise ModelArtifactError("regressor artifact must expose predict()")
    try:
        hurdle_model = HurdleModel(classifier, regressor)
    except (TypeError, ValueError) as error:
        raise ModelArtifactError(
            f"artifacts are incompatible with HurdleModel: {error}"
        ) from error
    loaded = _LoadedArtifacts(
        model_dir=model_dir.resolve(),
        metadata=metadata,
        classifier=classifier,
        regressor=regressor,
        hurdle_model=hurdle_model,
        model_version=_require_string(metadata["model_version"], "model_version"),
    )
    with _CACHE_LOCK:
        _ARTIFACT_CACHE[key] = loaded
    return loaded


# ---------------------------------------------------------------------------
# Public predictor
# ---------------------------------------------------------------------------
class AICodePredictor:
    """Load trusted Hurdle artefacts once and answer ``AiAnalysis`` queries.

    Parameters
    ----------
    model_dir : str | Path
        Explicit directory with ``classifier.joblib``, ``regressor.joblib`` and
        ``metadata.json`` (application configuration, never user input).
    version_policy : {"warn", "raise"}, default="warn"
        Behaviour on a sklearn/numpy major.minor mismatch with the metadata.
    raise_on_unavailable : bool, default=False
        When ``True``, a missing/broken artefact raises
        :class:`ModelArtifactError` from :meth:`predict` instead of returning a
        ``model_unavailable`` analysis.  Production default degrades gracefully.

    Loading is lazy and happens at most once per process and model directory
    (module-level cache); ``is_available()`` triggers the same validated load.
    """

    def __init__(
        self,
        model_dir: str | Path,
        *,
        version_policy: str = "warn",
        raise_on_unavailable: bool = False,
    ) -> None:
        if version_policy not in VERSION_POLICIES:
            raise ValueError(
                f"version_policy must be one of {sorted(VERSION_POLICIES)}"
            )
        if not isinstance(raise_on_unavailable, bool):
            raise TypeError("raise_on_unavailable must be a boolean")
        try:
            self._model_dir = Path(model_dir)
        except TypeError as error:
            raise TypeError("model_dir must be a path-like object") from error
        self.version_policy = version_policy
        self.raise_on_unavailable = raise_on_unavailable
        self._loaded: _LoadedArtifacts | None = None
        self._load_attempted = False
        self._load_error: ModelArtifactError | None = None
        self.last_error: str | None = None

    # ------------------------------------------------------------------ state
    @property
    def model_dir(self) -> Path:
        return self._model_dir

    @property
    def model_version(self) -> str | None:
        """Artefact version when already loaded, else ``None`` (no side effect)."""
        return None if self._loaded is None else self._loaded.model_version

    @property
    def metadata(self) -> dict[str, Any] | None:
        """Validated metadata when already loaded, else ``None`` (no side effect)."""
        return None if self._loaded is None else dict(self._loaded.metadata)

    def _ensure_loaded(self) -> _LoadedArtifacts:
        if self._loaded is not None:
            return self._loaded
        if self._load_attempted and self._load_error is not None:
            raise self._load_error
        self._load_attempted = True
        try:
            self._loaded = _load_artifacts(self._model_dir, self.version_policy)
        except ModelArtifactError as error:
            self._load_error = error
            self.last_error = str(error)
            raise
        return self._loaded

    def load(self) -> HurdleModel:
        """Return the validated :class:`HurdleModel`, loading artefacts if needed."""
        return self._ensure_loaded().hurdle_model

    def is_available(self) -> bool:
        """``True`` when the artefacts load and pass all validations."""
        try:
            self._ensure_loaded()
        except ModelArtifactError:
            return False
        return True

    # -------------------------------------------------------------- statuses
    @staticmethod
    def significant_lines_status(significant_lines: int) -> str:
        """Status implied by the significant-line count alone."""
        if isinstance(significant_lines, bool) or not isinstance(
            significant_lines, (int, np.integer)
        ):
            raise TypeError("significant_lines must be an integer")
        if significant_lines < 0:
            raise ValueError("significant_lines must be >= 0")
        if significant_lines < MIN_SIGNIFICANT_LINES:
            return STATUS_INSUFFICIENT_CODE
        return STATUS_AVAILABLE

    def status(self, *, significant_lines: int | None = None) -> str:
        """Current availability status, optionally gated by significant lines."""
        if significant_lines is not None:
            lines_status = self.significant_lines_status(significant_lines)
            if lines_status != STATUS_AVAILABLE:
                return lines_status
        return STATUS_AVAILABLE if self.is_available() else STATUS_MODEL_UNAVAILABLE

    # ------------------------------------------------------------- inference
    @staticmethod
    def _feature_vector(features: Mapping[str, float]) -> np.ndarray:
        # Reuses the classifier contract: missing keys raise ValueError, extra
        # keys are ignored, NaN is preserved for the pipeline's imputer.
        if not isinstance(features, Mapping):
            raise TypeError(
                "features must be a mapping name -> value, "
                f"got {type(features).__name__}"
            )
        vector = features_to_vector(features)
        if not np.all(np.isfinite(vector) | np.isnan(vector)):
            raise ValueError("features must be finite or NaN")
        return vector

    def predict(
        self,
        features: Mapping[str, float],
        significant_lines: int | None = None,
    ) -> AiAnalysis:
        """Predict ``p``, ``r`` and ``q = p * r`` for one file.

        Parameters
        ----------
        features : mapping name -> value
            Exactly the ``schema.FEATURE_NAMES`` keys (extra keys ignored);
            ``NaN`` values are allowed and imputed by the fitted pipelines.
        significant_lines : int, optional
            Significant code lines of the file.  When provided and below
            ``schema.MIN_SIGNIFICANT_LINES`` the file is too small for a
            meaningful ML estimate and ``status="insufficient_code"`` is
            returned without touching the model.

        Raises
        ------
        ValueError, TypeError
            Malformed feature mapping (integration bug, not a degraded model).
        ModelArtifactError
            Only when ``raise_on_unavailable=True`` and the artefacts are bad.
        """
        if significant_lines is not None:
            lines_status = self.significant_lines_status(significant_lines)
            if lines_status != STATUS_AVAILABLE:
                # Do not touch (or report) the model for a file that is too
                # small: the gate is deterministic and independent of artefacts.
                return AiAnalysis(status=lines_status)
        vector = self._feature_vector(features)
        try:
            loaded = self._ensure_loaded()
        except ModelArtifactError:
            if self.raise_on_unavailable:
                raise
            return AiAnalysis(status=STATUS_MODEL_UNAVAILABLE)
        try:
            p, r, q = loaded.predict_vector(vector)
        except PredictorError as error:
            self.last_error = str(error)
            if self.raise_on_unavailable:
                raise
            return AiAnalysis(status=STATUS_MODEL_UNAVAILABLE)
        except Exception as error:
            self.last_error = f"{type(error).__name__}: {error}"
            if self.raise_on_unavailable:
                raise PredictorError(
                    f"model inference failed: {self.last_error}"
                ) from error
            return AiAnalysis(status=STATUS_MODEL_UNAVAILABLE)
        if not all(math.isfinite(value) for value in (p, r, q)):
            self.last_error = "model returned non-finite estimates"
            if self.raise_on_unavailable:
                raise PredictorError(self.last_error)
            return AiAnalysis(status=STATUS_MODEL_UNAVAILABLE)
        p = float(np.clip(p, 0.0, 1.0))
        r = float(np.clip(r, 0.0, 1.0))
        q = float(np.clip(p * r, 0.0, 1.0))
        return AiAnalysis(
            status=STATUS_AVAILABLE,
            ai_probability=p,
            conditional_ai_ratio=r,
            estimated_ai_ratio=q,
            model_version=loaded.model_version,
        )


def load_predictor(
    model_dir: str | Path,
    *,
    version_policy: str = "warn",
    raise_on_unavailable: bool = False,
) -> AICodePredictor:
    """Factory for the production predictor (lazy; artefacts load on first use)."""
    return AICodePredictor(
        model_dir,
        version_policy=version_policy,
        raise_on_unavailable=raise_on_unavailable,
    )
