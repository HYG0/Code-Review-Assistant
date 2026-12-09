"""Finalise the production Hurdle artefacts after explicit approval (not run automatically).

This script refits the two frozen components on **train+val** (never test),
checks convergence and writes the exact directory contract expected by
``code_review_assistant.ml.predictor.AICodePredictor``::

    models/classifier.joblib
    models/regressor.joblib
    models/metadata.json

It is intentionally not executed by the validation protocol: the one-shot test approval must
come first. The CLI refuses to touch an existing model directory unless
``--force`` is passed.

Calibration note: the frozen candidate selected on validation uses
``calibration="none"``. Non-``none`` calibration is rejected by this script with
a clear error rather than silently refitting a calibrator on data the base model
was trained on; supporting it requires an explicitly approved out-of-fold calibration
protocol.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from code_review_assistant.ml.classifier import (  # noqa: E402
    CLASSIFIER_MODEL_VERSION,
)
from code_review_assistant.ml.hurdle import HURDLE_MODEL_VERSION  # noqa: E402
from code_review_assistant.ml.schema import (  # noqa: E402
    FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    schema_hash,
)
from training import config, experiment_settings as es  # noqa: E402
from training import frozen_config, train_classifier, train_regressor  # noqa: E402

REGRESSOR_MODEL_VERSION = "hca-fractional-logit-v1"
FINAL_MODEL_VERSION = "1.0.0"


class FinalizeError(RuntimeError):
    """Raised when finalisation cannot produce a contract-compliant model."""


# ---------------------------------------------------------------------------
# Metadata contract
# ---------------------------------------------------------------------------
def build_model_metadata(
    *,
    calibration: str,
    dependencies: Mapping[str, str],
    metrics: Mapping[str, Any] | None = None,
    limitations: list[str] | None = None,
) -> dict[str, Any]:
    """Build ``metadata.json`` exactly as validated by ``AICodePredictor``.

    Required keys (see ``ml/predictor.py``): artifact_schema_version,
    model_version, feature_schema_version, feature_schema_hash, feature_names,
    classifier{artifact,model_version,calibration}, regressor{artifact,
    model_version}, dependencies{scikit_learn,numpy,...}.
    """
    if calibration not in {"none", "sigmoid", "isotonic"}:
        raise FinalizeError(f"unsupported calibration method: {calibration!r}")
    for key in ("scikit_learn", "numpy", "joblib"):
        if key not in dependencies:
            raise FinalizeError(f"dependencies missing required key {key!r}")
    return {
        "artifact_schema_version": "1",
        "model_version": FINAL_MODEL_VERSION,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_schema_hash": schema_hash(),
        "feature_names": list(FEATURE_NAMES),
        "hurdle_model_version": HURDLE_MODEL_VERSION,
        "classifier": {
            "artifact": "classifier.joblib",
            "model_version": CLASSIFIER_MODEL_VERSION,
            "calibration": calibration,
        },
        "regressor": {
            "artifact": "regressor.joblib",
            "model_version": REGRESSOR_MODEL_VERSION,
        },
        "dependencies": {
            **{key: str(value) for key, value in dependencies.items()},
            "scikit_learn": str(dependencies["scikit_learn"]),
            "numpy": str(dependencies["numpy"]),
            "joblib": str(dependencies["joblib"]),
            "python": str(dependencies.get("python", "")),
        },
        "metrics": dict(metrics or {}),
        "limitations": list(limitations or [
            "Probability is prior-dependent (trained on HybridCodeAuthorship).",
            "HCA contains mixed authorship, not fully AI-generated files.",
            "Cross-LLM generalisation is limited (see LOMM validation report).",
            "Small AI-share detection is weak; do not overstate sensitivity.",
        ]),
        "random_seed": int(config.RANDOM_STATE),
    }


# ---------------------------------------------------------------------------
# Atomic artifact writing
# ---------------------------------------------------------------------------
def _atomic_joblib_dump(payload: Any, path: Path) -> None:
    import joblib

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    try:
        joblib.dump(payload, temporary)
        Path(temporary).replace(path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def _atomic_json_dump(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=1, ensure_ascii=False)
        Path(temporary).replace(path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


# ---------------------------------------------------------------------------
# Refit
# ---------------------------------------------------------------------------
def _training_frame(frame, frozen: frozen_config.FrozenConfig):
    train_mask = es.split_mask(frame, "train")
    val_mask = es.split_mask(frame, "val")
    if not train_mask.any() or not val_mask.any():
        raise FinalizeError("train or val split is empty")
    return frame[train_mask | val_mask].reset_index(drop=True)


def refit_components(frozen: frozen_config.FrozenConfig):
    """Refit classifier and regressor on train+val with the frozen parameters."""
    import warnings

    from sklearn.exceptions import ConvergenceWarning

    # Use the frozen data paths (no default paths), then apply the frozen headline population.
    dataset = pd.read_parquet(frozen.dataset_path)
    features = pd.read_parquet(frozen.features_path)
    keys = list(es.KEY_COLUMNS)
    frame = dataset.merge(
        features[keys + list(frozen.feature_names)], on=keys, how="inner", validate="one_to_one"
    )
    population_path = Path(frozen.eval_population_path)
    if population_path.is_file():
        population = pd.read_parquet(population_path)
        flag_map = {"full": "population_full", "admissible": "population_admissible",
                    "clean_available": "population_clean_available"}
        flag = flag_map[frozen.headline_population]
        frame = frame.merge(population[keys + [flag]], on=keys, how="inner", validate="one_to_one")
        frame = frame[frame[flag].astype(int) == 1].reset_index(drop=True)
    data = _training_frame(frame, frozen)
    feature_names = list(frozen.feature_names)
    X = es.feature_matrix(data, feature_names)
    y_classifier = data["has_ai"].to_numpy(dtype=int)

    params = dict(frozen.classifier_hyperparams)
    C = float(es.classifier_param_value(params, "C", 1.0))
    penalty = str(es.classifier_param_value(params, "penalty", "l2"))
    class_weight = frozen.class_weight
    pipeline = train_classifier.build_pipeline(
        len(feature_names), C=C, penalty=penalty, class_weight=class_weight
    )
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        pipeline.fit(X, y_classifier)
    convergence_warnings = [w for w in captured if issubclass(w.category, ConvergenceWarning)]
    if convergence_warnings:
        raise FinalizeError(
            "classifier fit issued ConvergenceWarning: "
            + "; ".join(str(w.message)[:160] for w in convergence_warnings[:3])
        )
    if frozen.calibration != "none":
        raise FinalizeError(
            "non-'none' calibration is not implemented in finalize_model: fitting a "
            "calibrator on train+val would leak. Frozen candidate uses calibration='none'; "
            "an OOF-calibration protocol must be approved first."
        )

    positive_mask = data["has_ai"].to_numpy(dtype=int) == 1
    if positive_mask.sum() == 0:
        raise FinalizeError("no positive rows in train+val for the regressor")
    regressor = train_regressor.build_fractional_pipeline(alpha=float(frozen.regressor_alpha))
    regressor.fit(X[positive_mask], data.loc[positive_mask, "ai_ratio"].to_numpy(dtype=float))
    train_regressor.require_regressor_convergence(regressor, context="finalize regressor")
    return pipeline, regressor, {
        "n_train_val": int(len(data)),
        "n_positive_regressor": int(positive_mask.sum()),
        "feature_set": frozen.feature_set,
    }


def finalize_model(
    frozen_config_path: Path | str,
    *,
    models_dir: Path | str = config.MODELS,
    force: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Refit frozen components and write the production model directory."""
    frozen = frozen_config.load_frozen_config(frozen_config_path)
    frozen_config.validate_frozen_config(frozen)
    models_dir = Path(models_dir)
    metadata_path = models_dir / "metadata.json"
    if metadata_path.exists() and not force:
        raise FinalizeError(
            f"model directory already contains metadata.json: {metadata_path}; pass --force"
        )
    metadata = build_model_metadata(
        calibration=frozen.calibration,
        dependencies=frozen.dependencies,
        metrics=frozen.notes.get("validation_metrics", {}),
    )
    if dry_run:
        return {"dry_run": True, "metadata": metadata, "frozen_config_sha256": frozen.sha256()}
    classifier, regressor, details = refit_components(frozen)
    _atomic_joblib_dump(classifier, models_dir / "classifier.joblib")
    _atomic_joblib_dump(regressor, models_dir / "regressor.joblib")
    metadata["training"] = details
    metadata["frozen_config_sha256"] = frozen.sha256()
    _atomic_json_dump(metadata, metadata_path)
    # production-contract smoke check through the REAL public predictor API
    from code_review_assistant.ml.predictor import load_predictor
    from code_review_assistant.ml.schema import FEATURE_NAMES

    feature_names = list(FEATURE_NAMES)
    predictor = load_predictor(models_dir, version_policy="raise")
    analysis = predictor.predict({name: 0.0 for name in feature_names})
    if analysis.status != "available":
        raise FinalizeError(
            f"production predictor smoke test returned status={analysis.status!r}"
        )
    return {
        "dry_run": False,
        "models_dir": str(models_dir),
        "metadata": metadata,
        "training": details,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Refit frozen Hurdle components on train+val and write models/. "
        "Do not run without explicit approval."
    )
    parser.add_argument("--frozen-config", default=str(frozen_config.DEFAULT_FROZEN_CONFIG))
    parser.add_argument("--models-dir", default=str(config.MODELS))
    parser.add_argument("--force", action="store_true", help="overwrite existing model dir")
    parser.add_argument("--dry-run", action="store_true", help="build metadata only; no fit")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        result = finalize_model(
            args.frozen_config, models_dir=args.models_dir, force=args.force,
            dry_run=args.dry_run,
        )
    except (frozen_config.FrozenConfigError, FinalizeError) as error:
        print(f"[finalize_model] BLOCKED: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=1, default=str)[:2000])
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
