"""Frozen final-evaluation configuration: provenance, hashes, one-shot state.

``evaluate --final`` must not pick runs implicitly or re-derive anything from the
test split.  This module materialises the immutable, hashable snapshot that the
final evaluation and the production finalisation need:

* run ids and artifact paths for classifier/regressor + their sha256;
* dataset and split-manifest sha256;
* feature schema version/hash/name order;
* population/filter label (e.g. ``v2_no_dup/all``);
* frozen threshold, calibration method, class_weight;
* selected hyper-parameters and random seed;
* dependency versions.

Everything is validated *before* the test split is touched.  Any mismatch raises
:class:`FrozenConfigError`; there is no silent fallback to "latest run".

The one-shot rule lives in :func:`load_final_state` / :func:`claim_final_state`:
once ``experiments/final_evaluation.json`` exists, a second final evaluation is
refused unless ``force_new_version=True`` (which archives the previous state and
increments the version).
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import platform
import tempfile
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from code_review_assistant.ml.schema import (
    FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    schema_hash,
)
from training import config

FROZEN_CONFIG_SCHEMA_VERSION = "frozen-config/v1"
FINAL_STATE_SCHEMA_VERSION = "final-evaluation/v1"

DEFAULT_FROZEN_CONFIG = config.EXPERIMENTS / "frozen_config.json"
DEFAULT_FINAL_STATE = config.EXPERIMENTS / "final_evaluation.json"

DEPENDENCY_KEYS = ("scikit_learn", "numpy", "scipy", "pandas", "joblib")


class FrozenConfigError(RuntimeError):
    """Raised when the frozen snapshot is missing, malformed or inconsistent."""


# ---------------------------------------------------------------------------
# Hashing / environment helpers
# ---------------------------------------------------------------------------
def file_sha256(path: str | Path) -> str:
    """Stable sha256 of a file (read from disk; never from user input)."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def installed_dependencies() -> dict[str, str]:
    """Versions of the training/inference dependency stack."""
    import joblib
    import pandas
    import scipy
    import sklearn

    return {
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pandas.__version__,
        "joblib": joblib.__version__,
    }


def canonical_json(payload: Mapping[str, Any]) -> str:
    """Deterministic JSON used for the config hash."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def payload_sha256(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=1, ensure_ascii=False)
            handle.flush()
            os.fsync(handle.fileno())
        Path(temporary).replace(path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


# ---------------------------------------------------------------------------
# Frozen configuration
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FrozenConfig:
    """Immutable snapshot required for the one-shot final evaluation."""

    schema_version: str
    created_at: str
    classifier_run: str
    regressor_run: str
    classifier_artifact: str
    classifier_artifact_sha256: str
    regressor_artifact: str
    regressor_artifact_sha256: str
    dataset_path: str
    dataset_sha256: str
    features_path: str
    features_sha256: str
    eval_population_path: str
    eval_population_sha256: str
    split_manifest: str
    split_sha256: str
    models_dir: str
    metadata_artifact: str
    metadata_sha256: str
    headline_population: str
    bootstrap_n: int
    feature_set: str
    feature_schema_version: str
    feature_schema_hash: str
    feature_names: tuple[str, ...]
    filter: str
    population: str
    threshold: float
    calibration: str
    class_weight: str | None
    classifier_hyperparams: dict[str, Any]
    regressor_alpha: float
    random_seed: int
    dependencies: dict[str, str]
    lomm_runs: tuple[str, ...] = ()
    notes: dict[str, Any] = field(default_factory=dict)
    sealed: bool = False
    lomm_hashes: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "created_at": self.created_at,
            "classifier_run": self.classifier_run,
            "regressor_run": self.regressor_run,
            "classifier_artifact": self.classifier_artifact,
            "classifier_artifact_sha256": self.classifier_artifact_sha256,
            "regressor_artifact": self.regressor_artifact,
            "regressor_artifact_sha256": self.regressor_artifact_sha256,
            "dataset_path": self.dataset_path,
            "dataset_sha256": self.dataset_sha256,
            "features_path": self.features_path,
            "features_sha256": self.features_sha256,
            "eval_population_path": self.eval_population_path,
            "eval_population_sha256": self.eval_population_sha256,
            "split_manifest": self.split_manifest,
            "split_sha256": self.split_sha256,
            "models_dir": self.models_dir,
            "metadata_artifact": self.metadata_artifact,
            "metadata_sha256": self.metadata_sha256,
            "headline_population": self.headline_population,
            "bootstrap_n": self.bootstrap_n,
            "feature_set": self.feature_set,
            "feature_schema_version": self.feature_schema_version,
            "feature_schema_hash": self.feature_schema_hash,
            "feature_names": list(self.feature_names),
            "filter": self.filter,
            "population": self.population,
            "threshold": self.threshold,
            "calibration": self.calibration,
            "class_weight": self.class_weight,
            "classifier_hyperparams": self.classifier_hyperparams,
            "regressor_alpha": self.regressor_alpha,
            "random_seed": self.random_seed,
            "dependencies": self.dependencies,
            "lomm_runs": list(self.lomm_runs),
            "notes": self.notes,
            "sealed": bool(self.sealed),
            "lomm_hashes": dict(self.lomm_hashes),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "FrozenConfig":
        required = {
            "schema_version", "created_at", "classifier_run", "regressor_run",
            "classifier_artifact", "classifier_artifact_sha256",
            "regressor_artifact", "regressor_artifact_sha256",
            "dataset_path", "dataset_sha256", "features_path", "features_sha256",
            "eval_population_path", "eval_population_sha256",
            "split_manifest", "split_sha256", "headline_population", "bootstrap_n",
            "feature_set", "feature_schema_version", "feature_schema_hash",
            "feature_names", "filter", "population", "threshold", "calibration",
            "class_weight", "classifier_hyperparams", "regressor_alpha",
            "random_seed", "dependencies",
        }
        missing = sorted(required - set(payload))
        if missing:
            raise FrozenConfigError(f"frozen config is missing keys: {missing}")
        names = tuple(str(name) for name in payload["feature_names"])
        return cls(
            schema_version=str(payload["schema_version"]),
            created_at=str(payload["created_at"]),
            classifier_run=str(payload["classifier_run"]),
            regressor_run=str(payload["regressor_run"]),
            classifier_artifact=str(payload.get("classifier_artifact", "")),
            classifier_artifact_sha256=str(payload.get("classifier_artifact_sha256", "")),
            regressor_artifact=str(payload.get("regressor_artifact", "")),
            regressor_artifact_sha256=str(payload.get("regressor_artifact_sha256", "")),
            dataset_path=str(payload["dataset_path"]),
            dataset_sha256=str(payload["dataset_sha256"]),
            features_path=str(payload["features_path"]),
            features_sha256=str(payload["features_sha256"]),
            eval_population_path=str(payload["eval_population_path"]),
            eval_population_sha256=str(payload["eval_population_sha256"]),
            split_manifest=str(payload["split_manifest"]),
            split_sha256=str(payload["split_sha256"]),
            models_dir=str(payload.get("models_dir", "")),
            metadata_artifact=str(payload.get("metadata_artifact", "")),
            metadata_sha256=str(payload.get("metadata_sha256", "")),
            headline_population=str(payload["headline_population"]),
            bootstrap_n=int(payload["bootstrap_n"]),
            feature_set=str(payload["feature_set"]),
            feature_schema_version=str(payload["feature_schema_version"]),
            feature_schema_hash=str(payload["feature_schema_hash"]),
            feature_names=names,
            filter=str(payload["filter"]),
            population=str(payload["population"]),
            threshold=float(payload["threshold"]),
            calibration=str(payload["calibration"]),
            class_weight=None if payload.get("class_weight") is None else str(payload["class_weight"]),
            classifier_hyperparams=dict(payload["classifier_hyperparams"]),
            regressor_alpha=float(payload["regressor_alpha"]),
            random_seed=int(payload["random_seed"]),
            dependencies={str(k): str(v) for k, v in dict(payload["dependencies"]).items()},
            lomm_runs=tuple(str(item) for item in payload.get("lomm_runs", [])),
            notes=dict(payload.get("notes", {})),
            sealed=bool(payload.get("sealed", False)),
            lomm_hashes={str(k): str(v) for k, v in dict(payload.get("lomm_hashes", {})).items()},
        )

    def sha256(self) -> str:
        return payload_sha256(self.to_dict())

    def save(self, path: Path | str = DEFAULT_FROZEN_CONFIG) -> Path:
        path = Path(path)
        _atomic_write_json(path, self.to_dict())
        return path


def load_frozen_config(path: Path | str = DEFAULT_FROZEN_CONFIG) -> FrozenConfig:
    path = Path(path)
    if not path.is_file():
        raise FrozenConfigError(f"frozen config not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise FrozenConfigError(f"cannot parse frozen config {path}: {error}") from error
    if not isinstance(payload, dict):
        raise FrozenConfigError("frozen config must be a JSON object")
    config_obj = FrozenConfig.from_dict(payload)
    if config_obj.schema_version != FROZEN_CONFIG_SCHEMA_VERSION:
        raise FrozenConfigError(
            f"unsupported frozen config schema: {config_obj.schema_version!r}"
        )
    return config_obj


def validate_frozen_config(
    config_obj: FrozenConfig,
    *,
    root: Path | str = config.ROOT,
    check_environment: bool = True,
    check_artifacts: bool = True,
    require_sealed: bool = False,
) -> None:
    """Validate the frozen snapshot *before* any test data is loaded.

    Raises :class:`FrozenConfigError` on any mismatch; never silently fixes.
    """
    if not 0.0 <= config_obj.threshold <= 1.0:
        raise FrozenConfigError("frozen threshold must be in [0, 1]")
    if config_obj.feature_schema_version != FEATURE_SCHEMA_VERSION:
        raise FrozenConfigError(
            f"feature schema version mismatch: frozen={config_obj.feature_schema_version!r}, "
            f"code={FEATURE_SCHEMA_VERSION!r}"
        )
    if config_obj.feature_schema_hash != schema_hash():
        raise FrozenConfigError("feature schema hash changed since the frozen snapshot")
    if config_obj.feature_names != tuple(FEATURE_NAMES):
        raise FrozenConfigError("frozen feature_names differ from schema.FEATURE_NAMES order")
    if config_obj.calibration not in {"none", "sigmoid", "isotonic"}:
        raise FrozenConfigError(f"unsupported calibration method: {config_obj.calibration!r}")
    if config_obj.class_weight not in {None, "balanced"}:
        raise FrozenConfigError(f"unsupported class_weight: {config_obj.class_weight!r}")
    if config_obj.headline_population not in {"clean_available", "full", "admissible"}:
        raise FrozenConfigError(
            f"unsupported headline_population: {config_obj.headline_population!r}"
        )
    if int(config_obj.bootstrap_n) < 2000:
        raise FrozenConfigError(
            f"bootstrap_n must be >= 2000 (protocol), got {config_obj.bootstrap_n}"
        )
    superseded = [run_id for run_id in config_obj.lomm_runs
                  if "SUPERSEDE" in run_id.upper()]
    if superseded:
        raise FrozenConfigError(
            f"frozen config references superseded LOMM runs: {superseded}"
        )
    if check_environment:
        installed = installed_dependencies()
        mismatches = {
            key: (config_obj.dependencies.get(key), installed.get(key))
            for key in DEPENDENCY_KEYS + ("python",)
            if config_obj.dependencies.get(key) != installed.get(key)
        }
        if mismatches:
            raise FrozenConfigError(
                "frozen dependency versions do not match the current environment: "
                + json.dumps(mismatches, sort_keys=True)
            )
        if int(config_obj.random_seed) != int(config.RANDOM_STATE):
            raise FrozenConfigError(
                f"frozen random_seed {config_obj.random_seed} != config.RANDOM_STATE "
                f"{config.RANDOM_STATE}"
            )
    _validate_lomm(config_obj)
    root = Path(root)
    dataset_path = root / config_obj.dataset_path if not Path(config_obj.dataset_path).is_absolute() \
        else Path(config_obj.dataset_path)
    split_path = root / config_obj.split_manifest if not Path(config_obj.split_manifest).is_absolute() \
        else Path(config_obj.split_manifest)
    features_path = root / config_obj.features_path if not Path(config_obj.features_path).is_absolute() \
        else Path(config_obj.features_path)
    population_path = root / config_obj.eval_population_path \
        if not Path(config_obj.eval_population_path).is_absolute() else Path(config_obj.eval_population_path)
    if check_artifacts:
        for path, expected, label in (
            (dataset_path, config_obj.dataset_sha256, "dataset"),
            (features_path, config_obj.features_sha256, "features_v2"),
            (population_path, config_obj.eval_population_sha256, "eval_population"),
            (split_path, config_obj.split_sha256, "split manifest"),
        ):
            if not path.is_file():
                raise FrozenConfigError(f"{label} file missing: {path}")
            actual = file_sha256(path)
            if actual != expected:
                raise FrozenConfigError(
                    f"{label} sha256 mismatch: expected {expected}, got {actual}"
                )
        if not config_obj.sealed:
            if require_sealed:
                raise FrozenConfigError(
                    "frozen config is stage-1 (unsealed): run finalize_model then "
                    "`frozen_config --seal`"
                )
            return
        for path_text, expected, label in (
            (config_obj.classifier_artifact, config_obj.classifier_artifact_sha256, "classifier"),
            (config_obj.regressor_artifact, config_obj.regressor_artifact_sha256, "regressor"),
            (config_obj.metadata_artifact, config_obj.metadata_sha256, "metadata"),
        ):
            path = Path(path_text)
            if not path.is_file():
                raise FrozenConfigError(f"{label} artifact missing: {path}")
            actual = file_sha256(path)
            if actual != expected:
                raise FrozenConfigError(
                    f"{label} artifact sha256 mismatch: expected {expected}, got {actual}"
                )
        models_dir = Path(config_obj.models_dir)
        if not models_dir.is_dir():
            raise FrozenConfigError(f"production models directory missing: {models_dir}")
        for fixed in ("classifier.joblib", "regressor.joblib", "metadata.json"):
            if not (models_dir / fixed).is_file():
                raise FrozenConfigError(f"production artifact missing: {models_dir / fixed}")
        # the model directory must match the frozen artifact paths exactly
        if Path(config_obj.classifier_artifact).resolve() != (models_dir / "classifier.joblib").resolve():
            raise FrozenConfigError("classifier_artifact is not models_dir/classifier.joblib")
        if Path(config_obj.regressor_artifact).resolve() != (models_dir / "regressor.joblib").resolve():
            raise FrozenConfigError("regressor_artifact is not models_dir/regressor.joblib")
        if Path(config_obj.metadata_artifact).resolve() != (models_dir / "metadata.json").resolve():
            raise FrozenConfigError("metadata_artifact is not models_dir/metadata.json")


def _validate_lomm(config_obj: FrozenConfig) -> None:
    if not config_obj.lomm_runs:
        raise FrozenConfigError("frozen config has no LOMM evidence")
    superseded = superseded_lomm_ids()
    for run_id in config_obj.lomm_runs:
        if run_id in superseded:
            raise FrozenConfigError(f"superseded LOMM run referenced: {run_id}")
        run_path = config.EXPERIMENTS / "runs" / f"{run_id}.json"
        if not run_path.is_file():
            raise FrozenConfigError(f"LOMM evidence run missing: {run_path}")
        expected = config_obj.lomm_hashes.get(run_id)
        if expected is None:
            raise FrozenConfigError(f"LOMM run {run_id} has no frozen content sha256")
        actual = file_sha256(run_path)
        if actual != expected:
            raise FrozenConfigError(
                f"LOMM run {run_id} content sha256 mismatch: expected {expected}, got {actual}"
            )
        payload = json.loads(run_path.read_text(encoding="utf-8"))
        if payload.get("stage") != "canonical_lomm":
            raise FrozenConfigError(
                f"LOMM run {run_id} is not canonical_lomm (stage={payload.get('stage')!r})"
            )
        for section, metric in (("classifier_ci", "roc_auc"), ("regressor_ci", "mae"),
                                ("hurdle_ci", "mae")):
            evidence = payload.get("summary", {}).get(section) or payload.get("canonical_metrics", {}).get(section) or {}
            n_boot = evidence.get(metric, {}).get("n_boot")
            if not isinstance(n_boot, (int, float)) or not np.isfinite(n_boot) or n_boot < 2000:
                raise FrozenConfigError(
                    f"LOMM run {run_id} {section} bootstrap_n={n_boot}; protocol requires >= 2000"
                )

def build_frozen_config(
    *,
    classifier_run: str,
    regressor_run: str,
    classifier_payload: Mapping[str, Any],
    regressor_payload: Mapping[str, Any],
    filter_name: str,
    threshold: float,
    calibration: str,
    class_weight: str | None,
    feature_set: str,
    classifier_hyperparams: Mapping[str, Any],
    regressor_alpha: float,
    models_dir: Path | str = config.MODELS,
    headline_population: str = "clean_available",
    bootstrap_n: int = 2000,
    lomm_runs: tuple[str, ...] = (),
    notes: Mapping[str, Any] | None = None,
    features_path: Path | str = config.DATA_PROCESSED / "features_v2.parquet",
    eval_population_path: Path | str = config.DATA_PROCESSED / "eval_population.parquet",
) -> FrozenConfig:
    """Assemble a frozen config from the two selected run payloads."""
    models_dir = Path(models_dir)
    classifier_artifact = models_dir / "classifier.joblib"
    regressor_artifact = models_dir / "regressor.joblib"
    metadata_artifact = models_dir / "metadata.json"
    lomm_hashes = {
        run_id: file_sha256(config.EXPERIMENTS / "runs" / f"{run_id}.json")
        for run_id in lomm_runs
    }
    dataset_path = Path(classifier_payload["config"].get("dataset_path", config.DATASET_PARQUET))
    if not dataset_path.is_file():
        dataset_path = config.DATASET_PARQUET
    split_path = Path(classifier_payload["config"].get("split_manifest", config.SPLIT_MANIFEST))
    if not split_path.is_file():
        split_path = config.SPLIT_MANIFEST
    features_path = Path(features_path)
    eval_population_path = Path(eval_population_path)
    for path, label in ((dataset_path, "dataset"), (split_path, "split manifest"),
                        (features_path, "features_v2"), (eval_population_path, "eval_population")):
        if not path.is_file():
            raise FrozenConfigError(f"{label} missing: {path}")
    return FrozenConfig(
        schema_version=FROZEN_CONFIG_SCHEMA_VERSION,
        created_at=datetime.now(timezone.utc).isoformat(),
        classifier_run=classifier_run,
        regressor_run=regressor_run,
        classifier_artifact="",
        classifier_artifact_sha256="",
        regressor_artifact="",
        regressor_artifact_sha256="",
        dataset_path=str(dataset_path),
        dataset_sha256=file_sha256(dataset_path),
        features_path=str(features_path),
        features_sha256=file_sha256(features_path),
        eval_population_path=str(eval_population_path),
        eval_population_sha256=file_sha256(eval_population_path),
        split_manifest=str(split_path),
        split_sha256=file_sha256(split_path),
        models_dir=str(models_dir),
        metadata_artifact="",
        metadata_sha256="",
        headline_population=str(headline_population),
        bootstrap_n=int(bootstrap_n),
        feature_set=feature_set,
        feature_schema_version=FEATURE_SCHEMA_VERSION,
        feature_schema_hash=schema_hash(),
        feature_names=tuple(FEATURE_NAMES),
        filter=filter_name,
        population=f"{classifier_payload['config'].get('variant', 'unknown')}/{filter_name}",
        threshold=float(threshold),
        calibration=str(calibration),
        class_weight=None if class_weight is None else str(class_weight),
        classifier_hyperparams=dict(classifier_hyperparams),
        regressor_alpha=float(regressor_alpha),
        random_seed=int(config.RANDOM_STATE),
        dependencies=installed_dependencies(),
        lomm_runs=tuple(lomm_runs),
        notes=dict(notes or {}),
        sealed=False,
        lomm_hashes=lomm_hashes,
    )


# ---------------------------------------------------------------------------
# One-shot final-state guard
# ---------------------------------------------------------------------------
def load_final_state(path: Path | str = DEFAULT_FINAL_STATE) -> dict[str, Any] | None:
    path = Path(path)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise FrozenConfigError(f"cannot parse final state {path}: {error}") from error
    if not isinstance(payload, dict):
        raise FrozenConfigError("final state must be a JSON object")
    return payload


def claim_final_state(
    config_obj: FrozenConfig,
    *,
    path: Path | str = DEFAULT_FINAL_STATE,
    force_new_version: bool = False,
) -> dict[str, Any]:
    """Claim the one-shot final evaluation.

    Returns the state skeleton to be filled by the final report. Refuses a second
    final evaluation unless ``force_new_version`` is set; in that case the
    previous state is archived into ``history`` and ``version`` is incremented.
    """
    path = Path(path)
    existing = load_final_state(path)
    version = 1
    history: list[dict[str, Any]] = []
    if existing is not None:
        if not force_new_version:
            raise FrozenConfigError(
                f"final evaluation already exists at {path} "
                f"(version {existing.get('version')}); refusing a second one-shot test. "
                "Pass --force-new-version only with explicit approval."
            )
        version = int(existing.get("version", 1)) + 1
        history = list(existing.get("history", []))
        history.append({key: value for key, value in existing.items() if key != "history"})
    return {
        "schema_version": FINAL_STATE_SCHEMA_VERSION,
        "version": version,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "frozen_config_sha256": config_obj.sha256(),
        "frozen_config": config_obj.to_dict(),
        "history": history,
    }


def write_final_state(state: Mapping[str, Any], path: Path | str = DEFAULT_FINAL_STATE) -> Path:
    path = Path(path)
    _atomic_write_json(path, state)
    return path


# ---------------------------------------------------------------------------
# CLI: create the frozen snapshot from two selected runs
# ---------------------------------------------------------------------------

def superseded_lomm_ids() -> set[str]:
    """Collect superseded LOMM run ids from the canonical supersession records."""
    superseded: set[str] = set()
    for path in config.EXPERIMENTS.glob("runs/*.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if payload.get("stage") != "lomm_supersession":
            continue
        summary = payload.get("summary") or {}
        for run_id in summary.get("superseded_run_ids", []) or []:
            superseded.add(str(run_id))
        for item in payload.get("superseded", []) or []:
            if isinstance(item, dict) and item.get("run_id"):
                superseded.add(str(item["run_id"]))
    return superseded


def seal_config(
    config_obj: FrozenConfig,
    *,
    models_dir: Path | str = config.MODELS,
) -> FrozenConfig:
    """Stage-2 seal: attach production model/metadata hashes to a stage-1 config."""
    models_dir = Path(models_dir)
    classifier = models_dir / "classifier.joblib"
    regressor = models_dir / "regressor.joblib"
    metadata = models_dir / "metadata.json"
    for path in (classifier, regressor, metadata):
        if not path.is_file():
            raise FrozenConfigError(f"production artifact missing for seal: {path}")
    if not config_obj.lomm_runs:
        raise FrozenConfigError("cannot seal: LOMM evidence is empty")
    if config_obj.sealed:
        raise FrozenConfigError("seal requires a stage-1 unsealed snapshot")
    from training.finalize_model import build_model_metadata
    expected_metadata = build_model_metadata(calibration=config_obj.calibration,
                                             dependencies=config_obj.dependencies)
    expected_metadata.update({
        "frozen_config_sha256": config_obj.sha256(),
        "feature_schema_version": config_obj.feature_schema_version,
        "feature_schema_hash": config_obj.feature_schema_hash,
        "feature_names": list(config_obj.feature_names),
    })
    content = json.loads(metadata.read_text(encoding="utf-8"))
    for key in ("frozen_config_sha256", "feature_schema_version", "feature_schema_hash",
                "feature_names", "dependencies", "artifact_schema_version", "model_version",
                "hurdle_model_version", "classifier", "regressor"):
        if content.get(key) != expected_metadata[key]:
            raise FrozenConfigError(f"production metadata {key} does not match stage-1 snapshot")
    sealed = replace(
        config_obj,
        classifier_artifact=str(classifier),
        classifier_artifact_sha256=file_sha256(classifier),
        regressor_artifact=str(regressor),
        regressor_artifact_sha256=file_sha256(regressor),
        models_dir=str(models_dir),
        metadata_artifact=str(metadata),
        metadata_sha256=file_sha256(metadata),
        sealed=True,
    )
    return sealed

def create_from_runs(
    *,
    classifier_run: str,
    regressor_run: str,
    output: Path | str = DEFAULT_FROZEN_CONFIG,
    lomm_runs: tuple[str, ...] = (),
    models_dir: Path | str = config.MODELS,
    headline_population: str = "clean_available",
    bootstrap_n: int = 2000,
) -> FrozenConfig:
    """Build + save the frozen config from the two selected experiment runs."""
    from training import experiment_settings as es

    if not lomm_runs:
        raise FrozenConfigError(
            "stage-1 frozen config requires canonical LOMM runs (--lomm-run x3); "
            "empty LOMM evidence is refused before any scoring"
        )
    classifier_payload = es.load_run_payload(classifier_run)
    regressor_payload = es.load_run_payload(regressor_run)
    classifier_artifact = classifier_payload["model_artifact"]
    import joblib

    artifact = joblib.load(classifier_artifact)
    threshold = artifact.get("threshold")
    if threshold is None:
        raise FrozenConfigError(
            "classifier artifact has no frozen threshold; select it on validation first"
        )
    config_obj = build_frozen_config(
        classifier_run=classifier_run,
        regressor_run=regressor_run,
        classifier_payload=classifier_payload,
        regressor_payload=regressor_payload,
        filter_name=classifier_payload["config"].get("filter", "none"),
        threshold=float(threshold),
        calibration=classifier_payload["config"].get("calibration_method", "none"),
        class_weight=(None if classifier_payload["config"].get("class_weight_mode", "none") == "none"
                      else classifier_payload["config"]["class_weight_mode"]),
        feature_set=classifier_payload["config"].get("feature_set", "v2_43"),
        classifier_hyperparams=classifier_payload["cv"].get("best_params", {}),
        regressor_alpha=float(regressor_payload["cv"]["best_alpha"]),
        models_dir=models_dir,
        headline_population=headline_population,
        bootstrap_n=bootstrap_n,
        lomm_runs=tuple(lomm_runs),
    )
    validate_frozen_config(config_obj, require_sealed=False)
    config_obj.save(output)
    return config_obj


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Two-stage frozen snapshot: create (stage-1) then seal after finalize_model"
    )
    parser.add_argument("--mode", choices=("create", "seal"), default="create")
    parser.add_argument("--classifier-run", default=None)
    parser.add_argument("--regressor-run", default=None)
    parser.add_argument("--input", default=str(DEFAULT_FROZEN_CONFIG),
                        help="stage-1 config for --mode seal")
    parser.add_argument("--output", default=str(DEFAULT_FROZEN_CONFIG))
    parser.add_argument("--lomm-run", action="append", default=[])
    parser.add_argument("--models-dir", default=str(config.MODELS))
    parser.add_argument("--headline-population", default="clean_available",
                        choices=("clean_available", "full", "admissible"))
    parser.add_argument("--bootstrap-n", type=int, default=2000)
    args = parser.parse_args(argv)
    try:
        if args.mode == "seal":
            config_obj = load_frozen_config(args.input)
            validate_frozen_config(config_obj, require_sealed=False)
            sealed = seal_config(config_obj, models_dir=args.models_dir)
            validate_frozen_config(sealed, require_sealed=True)
            sealed.save(args.output)
            print(f"[frozen_config] SEALED {args.output}; sha256={sealed.sha256()}")
            return 0
        if not args.classifier_run or not args.regressor_run:
            raise FrozenConfigError("--mode create requires --classifier-run and --regressor-run")
        config_obj = create_from_runs(
            classifier_run=args.classifier_run, regressor_run=args.regressor_run,
            output=args.output, lomm_runs=tuple(args.lomm_run),
            models_dir=args.models_dir, headline_population=args.headline_population,
            bootstrap_n=args.bootstrap_n,
        )
        validate_frozen_config(config_obj, require_sealed=False)
    except (FrozenConfigError, FileNotFoundError) as error:
        print(f"[frozen_config] BLOCKED: {error}", file=__import__("sys").stderr)
        return 2
    print(f"[frozen_config] STAGE-1 written {args.output}; sha256={config_obj.sha256()}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


# ---------------------------------------------------------------------------
# Durable one-shot claim (O_CREAT|O_EXCL) — BEFORE any test access
# ---------------------------------------------------------------------------
def _state_skeleton(config_obj: FrozenConfig, version: int,
                    history: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "schema_version": FINAL_STATE_SCHEMA_VERSION,
        "version": version,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "pid": os.getpid(),
        "status": "claimed",
        "frozen_config_sha256": config_obj.sha256(),
        "frozen_config": config_obj.to_dict(),
        "history": history,
    }


def claim_final_state_exclusive(config_obj: FrozenConfig, *, path=DEFAULT_FINAL_STATE,
                                force_new_version=False) -> dict[str, Any]:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_name(path.name + ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        return _claim_final_state_locked(config_obj, path=path,
                                         force_new_version=force_new_version)


def _claim_final_state_locked(
    config_obj: FrozenConfig,
    *,
    path: Path | str = DEFAULT_FINAL_STATE,
    force_new_version: bool = False,
) -> dict[str, Any]:
    """Atomically claim the one-shot final evaluation.

    The claim file is created with ``O_CREAT|O_EXCL`` **before** the test split
    is loaded. A concurrent second invocation fails on ``FileExistsError``. If a
    previous state exists and is ``failed``/``claimed``/``completed``, the claim
    is refused unless ``force_new_version`` is set (archive + increment).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    version = 1
    history: list[dict[str, Any]] = []
    if path.exists():
        existing = load_final_state(path)
        if existing is not None and not force_new_version:
            status = existing.get("status", "unknown")
            raise FrozenConfigError(
                f"final evaluation state already exists at {path} (version "
                f"{existing.get('version')}, status={status!r}); refusing a second "
                "one-shot test. Explicit --force-new-version with explicit approval is required."
            )
        if existing is not None:
            status = existing.get("status", "unknown")
            if status == "claimed":
                pid = existing.get("pid")
                alive = True
                if isinstance(pid, int):
                    try:
                        os.kill(pid, 0)
                        alive = True
                    except ProcessLookupError:
                        alive = False
                    except PermissionError:
                        alive = True
                if alive:
                    raise FrozenConfigError(
                        "active claimed final evaluation is running (live pid); "
                        "refusing --force-new-version"
                    )
            version = int(existing.get("version", 1)) + 1
            history = list(existing.get("history", []))
            history.append({key: value for key, value in existing.items() if key != "history"})
            # durable archive BEFORE removing the existing state
            archive = path.with_name(f"{path.name}.history.{version - 1}.json")
            _atomic_write_json(archive, existing)
            path.unlink(missing_ok=True)
    payload = _state_skeleton(config_obj, version, history)
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as error:
        raise FrozenConfigError(
            f"concurrent final evaluation detected at {path}; refusing"
        ) from error
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=1, ensure_ascii=False)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return payload


def update_final_state(
    path: Path | str,
    *,
    status: str,
    report: Mapping[str, Any] | None = None,
    error: str | None = None,
    frozen_config_sha256: str | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Update the durable state (claimed -> completed/failed)."""
    if status not in {"claimed", "completed", "failed"}:
        raise FrozenConfigError(f"unknown final-state status: {status!r}")
    path = Path(path)
    existing = load_final_state(path)
    if existing is None:
        raise FrozenConfigError(f"final state not found at {path}; claim first")
    if frozen_config_sha256 is not None and existing.get("frozen_config_sha256") != frozen_config_sha256:
        raise FrozenConfigError("final state belongs to a different frozen config")
    existing["status"] = status
    existing["updated_at"] = datetime.now(timezone.utc).isoformat()
    if status == "completed":
        existing["completed_at"] = existing["updated_at"]
    if status == "failed":
        existing["failed_at"] = existing["updated_at"]
        existing["error"] = str(error or "unknown error")
    if report is not None:
        existing["report"] = dict(report)
    if extra:
        existing.update(dict(extra))
    _atomic_write_json(path, existing)
    return existing


def fail_final_state(path: Path | str, error: BaseException | str) -> dict[str, Any]:
    """Persist ``status=failed``; retries are refused (terminal failure)."""
    return update_final_state(path, status="failed", error=str(error))
