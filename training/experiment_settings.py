"""Settings and shared plumbing for classifier / regressor / Hurdle experiments .

This module is the single place for experiment grids, thresholds, feature-set
definitions, paths and the small, unit-tested helpers shared by
``train_classifier.py``, ``train_regressor.py`` and ``evaluate.py``.

Design principles
-----------------
* **No dataset is loaded at import time.** Scripts and tests can import this
  module even when ``data/processed/features_v2.parquet`` is still being built by
  dataset-agent; missing-data errors are raised by :func:`require_data_files`.
* **No test-set use for selection.** All helpers accept explicit ``split``
  masks; the CLI scripts only evaluate ``val`` unless ``--split test --final``
  is passed.
* **Append-safe metrics.** :func:`append_metrics` mirrors the convention used by
  ``training/prepare_dataset.py``: a ``flock``-guarded read-modify-write of
  ``experiments/metrics.json`` that appends one ``history`` entry and stores the
  full run payload under ``experiments/runs/<run_id>.json``. Nothing is deleted.
* **No fabricated metrics.** Runs are only written when a real dataset and
  feature matrix were loaded; otherwise the scripts fail with a clear message.
"""

from __future__ import annotations

import fcntl
import json
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from code_review_assistant.ml.schema import (
    ABLATION_FEATURE_NAMES,
    CATALOG_FEATURE_NAMES,
    FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    schema_hash,
)
from training import config

# ---------------------------------------------------------------------------
# Paths and versions
# ---------------------------------------------------------------------------
FEATURES_V2_PATH = config.DATA_PROCESSED / "features_v2.parquet"
FEATURES_CATALOG_PATH = config.DATA_PROCESSED / "features_catalog.parquet"
RUNS_DIR = config.EXPERIMENTS / "runs"
PLOTS_DIR = config.EXPERIMENTS / "plots"

RANDOM_STATE = config.RANDOM_STATE
METRICS_SCHEMA_VERSION = "experiment-run/v1"
N_CV_FOLDS = 5

#: Feature sets used by the training protocol. ``v1_37`` = the first 37 schema
#: features (the v1 block), ``semeval_3`` = the 3 deterministic SemEval-inspired
#: features, ``v2_43`` = the full production vector. ``catalog_60`` is available
#: only when ``features_catalog.parquet`` exists (ablation experiments).
V1_FEATURE_NAMES: tuple[str, ...] = tuple(FEATURE_NAMES[:37])
SEMEVAL_FEATURE_NAMES: tuple[str, ...] = tuple(FEATURE_NAMES[37:40])
V2_FEATURE_NAMES: tuple[str, ...] = tuple(FEATURE_NAMES)
assert len(V1_FEATURE_NAMES) == 37 and len(SEMEVAL_FEATURE_NAMES) == 3
assert len(V2_FEATURE_NAMES) == 43

FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "v1_37": V1_FEATURE_NAMES,
    "semeval_3": SEMEVAL_FEATURE_NAMES,
    "v2_43": V2_FEATURE_NAMES,
}
CATALOG_FEATURE_SET = "catalog_60"

#: Key columns shared by ``dataset.parquet`` and the features parquet files.
KEY_COLUMNS: tuple[str, ...] = ("part", "row", "source_column")

#: Target / metadata columns that must never be used as features.
FORBIDDEN_FEATURE_PREFIXES = (
    "attribution",
    "triviality",
    "ailineproportion",
    "has_ai",
    "ai_ratio",
    "modelid",
    "recordid",
    "githuburl",
    "repo",
    "group_id",
    "split",
)

# ---------------------------------------------------------------------------
# Experiment configuration (grids / thresholds / calibration)
# ---------------------------------------------------------------------------
CALIBRATION_METHODS: tuple[str, ...] = ("none", "sigmoid", "isotonic")

#: Calibration hold-out fraction of *train groups* used only to fit the
#: calibrator; val is never used to fit it.
CALIBRATION_HOLDOUT_FRACTION = 0.2

#: Accepted fractions for the grouped calibration split sanity check.
CALIBRATION_FRACTION_TOLERANCE = 0.10

CLASSIFIER_C_GRID: tuple[float, ...] = tuple(float(x) for x in np.logspace(-3, 3, 7))
CLASSIFIER_PENALTIES: tuple[str, ...] = ("l2", "l1")
CLASSIFIER_SOLVERS: dict[str, str] = {"l2": "lbfgs", "l1": "liblinear"}
CLASSIFIER_CLASS_WEIGHTS: tuple[Any, ...] = (None, "balanced")
CLASSIFIER_MAX_ITER = 5000
CLASSIFIER_ECE_BINS = 15

#: Threshold policies reported for diagnostics (product uses probabilities).
THRESHOLD_POLICIES: tuple[str, ...] = ("max_f1", "youden", "0.5")
DEFAULT_THRESHOLD_POLICY = "max_f1"

#: Low ai_ratio evaluation subgroups (true target, positives *and* zeros).
LOW_RATIO_THRESHOLDS: tuple[float, ...] = (0.01, 0.05, 0.10)

#: Regressor hyper-parameter grid (L2 strength of the fractional model).
REGRESSOR_ALPHA_GRID: tuple[float, ...] = (0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)
REGRESSOR_ECE_BINS = 15

#: Bootstrap defaults. Small values are used by tests; scripts pass larger ones.
DEFAULT_N_BOOTSTRAP = 500
BOOTSTRAP_SEED = RANDOM_STATE

#: Repo-holdout / subgroup minimum sample sizes for diagnostics.
MIN_REPO_METRIC_ROWS = 5
LEAVE_TOP_K_REPOS = 5

#: Plot defaults.
PLOT_DPI = 120
PLOT_FORMAT = "png"


# ---------------------------------------------------------------------------
# Missing-data guards
# ---------------------------------------------------------------------------
class MissingDependencyError(RuntimeError):
    """Raised when a data artifact or teammate module needed to run is absent."""


def require_data_files(
    features_path: Path = FEATURES_V2_PATH,
    dataset_path: Path = config.DATASET_PARQUET,
    *,
    catalog: bool = False,
) -> None:
    """Fail clearly (instead of fabricating) when the processed data is absent."""
    missing: list[str] = []
    if not Path(dataset_path).is_file():
        missing.append(str(dataset_path))
    if not Path(features_path).is_file():
        missing.append(str(features_path))
    if catalog and not FEATURES_CATALOG_PATH.is_file():
        missing.append(str(FEATURES_CATALOG_PATH))
    if missing:
        raise MissingDependencyError(
            "missing processed data file(s): "
            + ", ".join(missing)
            + ". Run "
            "`python -m training.prepare_dataset` and "
            "`python -m training.prepare_features` first; no metrics are written."
        )


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def _normalise_keys(frame: pd.DataFrame) -> pd.DataFrame:
    for column in ("part", "row"):
        if column in frame:
            frame[column] = frame[column].astype("int64")
    if "source_column" in frame:
        frame["source_column"] = frame["source_column"].astype("string")
    return frame


def load_experiment_frame(
    *,
    variant: str = "v2_no_dup",
    filter_name: str = "none",
    features_path: Path = FEATURES_V2_PATH,
    dataset_path: Path = config.DATASET_PARQUET,
    catalog: bool = False,
    require_all_features: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    """Load dataset+features, apply variant/filter masks and return (frame, features).

    ``variant``:
      * ``v1``        -- only original HCA rows (``in_v1 == 1``, 10 488 rows)
      * ``v2_no_dup`` -- main variant (``in_v2_no_dup == 1``, 13 395 rows)

    ``filter_name`` (from ``training/config.py`` flags):
      * ``none``            -- no additional filter (matches split_v1 statistics)
      * ``admissible_100k`` -- ``admissible_100k == 1``
      * ``admissible_30k``  -- ``admissible_30k == 1``
    """
    require_data_files(features_path=features_path, dataset_path=dataset_path, catalog=catalog)
    dataset = pd.read_parquet(dataset_path)
    features = pd.read_parquet(features_path)
    dataset = _normalise_keys(dataset)
    features = _normalise_keys(features)
    for column in KEY_COLUMNS:
        if column not in dataset.columns:
            raise KeyError(f"dataset.parquet is missing key column {column!r}")
        if column not in features.columns:
            raise KeyError(f"features parquet is missing key column {column!r}")

    feature_names = list(V2_FEATURE_NAMES)
    if catalog:
        catalog_path = FEATURES_CATALOG_PATH
        if not catalog_path.is_file():
            raise MissingDependencyError(
                f"catalog feature matrix is missing: {catalog_path}"
            )
        extra = pd.read_parquet(catalog_path)
        extra = _normalise_keys(extra)
        features = features.merge(
            extra[list(KEY_COLUMNS) + list(ABLATION_FEATURE_NAMES)],
            on=list(KEY_COLUMNS),
            how="left",
            validate="one_to_one",
        )
        feature_names = list(CATALOG_FEATURE_NAMES)

    missing_features = [name for name in feature_names if name not in features.columns]
    if require_all_features and missing_features:
        raise MissingDependencyError(
            "features parquet does not contain the agreed schema columns: "
            + ", ".join(missing_features[:10])
            + (" ..." if len(missing_features) > 10 else "")
        )

    merged = dataset.merge(
        features[list(KEY_COLUMNS) + feature_names],
        on=list(KEY_COLUMNS),
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != len(dataset):
        raise RuntimeError(
            f"dataset/features alignment failed: dataset={len(dataset)} rows, "
            f"merged={len(merged)} rows (inner join). Fix the key columns."
        )

    if variant == "v1":
        merged = merged[merged["in_v1"].astype(int) == 1]
    elif variant == "v2_no_dup":
        merged = merged[merged["in_v2_no_dup"].astype(int) == 1]
    else:
        raise ValueError(f"unknown variant {variant!r}; expected 'v1' or 'v2_no_dup'")

    if filter_name == "none":
        pass
    elif filter_name in {"admissible_100k", "admissible_30k"}:
        merged = merged[merged[filter_name].astype(int) == 1]
    else:
        raise ValueError(
            f"unknown filter {filter_name!r}; expected none/admissible_100k/admissible_30k"
        )

    merged = merged.reset_index(drop=True)
    if merged["group_id"].isna().any():
        raise RuntimeError("group_id contains NaN; split invariants cannot be checked")
    return merged, feature_names


def split_mask(frame: pd.DataFrame, split: str) -> pd.Series:
    """Boolean mask for a split name (``train``/``val``/``test``)."""
    if split not in config.SPLIT_NAMES:
        raise ValueError(f"split must be one of {config.SPLIT_NAMES}, got {split!r}")
    return (frame["split"].astype(str) == split).to_numpy()


def feature_matrix(frame: pd.DataFrame, feature_names: Sequence[str]) -> np.ndarray:
    """Float matrix with NaN preserved (imputation happens inside the Pipeline)."""
    return frame[list(feature_names)].to_numpy(dtype=float, copy=True)


def feature_set_names(name: str) -> tuple[str, ...]:
    """Resolve a feature-set name to the ordered tuple of column names."""
    if name in FEATURE_SETS:
        return FEATURE_SETS[name]
    if name == CATALOG_FEATURE_SET:
        return tuple(CATALOG_FEATURE_NAMES)
    raise ValueError(
        f"unknown feature set {name!r}; expected one of "
        f"{sorted(list(FEATURE_SETS) + [CATALOG_FEATURE_SET])}"
    )


# ---------------------------------------------------------------------------
# Grouped calibration split
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CalibrationSplit:
    """Indices of a group-disjoint train/calibration split of the *train* rows."""

    fit_indices: np.ndarray
    calibration_indices: np.ndarray
    fit_groups: np.ndarray
    calibration_groups: np.ndarray


def make_calibration_split(
    frame: pd.DataFrame,
    *,
    fraction: float = CALIBRATION_HOLDOUT_FRACTION,
    random_state: int = RANDOM_STATE,
) -> CalibrationSplit:
    """Split **train** rows into a base-fit part and a calibration part by group.

    The calibrator is fitted on the calibration part only; the base model is
    fitted on the fit part only. Neither the fit part nor the calibration part
    includes any validation/test group, and the two parts are group-disjoint,
    so a calibrator is never evaluated on objects it was fitted on.

    Raises during data preparation if the calibration part happens to contain a
    single class (probability calibration would be undefined).
    """
    if not 0.0 < fraction < 1.0:
        raise ValueError("fraction must be in (0, 1)")
    train = frame[split_mask(frame, "train")]
    if train.empty:
        raise RuntimeError("no train rows; check the split manifest")
    groups = train["group_id"].to_numpy()
    unique_groups = np.unique(groups)
    splitter = GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=random_state)
    dummy = np.zeros(len(unique_groups))
    _, calibration_positions = next(splitter.split(dummy, groups=unique_groups))
    calibration_groups = set(unique_groups[calibration_positions].tolist())
    in_calibration = np.isin(groups, list(calibration_groups))
    fit_positions = train.index.to_numpy()[~in_calibration]
    calibration_positions_rows = train.index.to_numpy()[in_calibration]
    y_calibration = train.loc[calibration_positions_rows, "has_ai"].to_numpy()
    if len(np.unique(y_calibration)) < 2:
        raise RuntimeError(
            "calibration split contains a single class; increase the calibration "
            "fraction or use grouped OOF cross-fitting instead"
        )
    return CalibrationSplit(
        fit_indices=fit_positions,
        calibration_indices=calibration_positions_rows,
        fit_groups=train.loc[fit_positions, "group_id"].to_numpy(),
        calibration_groups=train.loc[calibration_positions_rows, "group_id"].to_numpy(),
    )


# ---------------------------------------------------------------------------
# Metrics helpers (unit-tested on synthetic tiny arrays)
# ---------------------------------------------------------------------------
def _safe_logit(probability: np.ndarray, epsilon: float = 1e-6) -> np.ndarray:
    probability = np.asarray(probability, dtype=float)
    return np.log(np.clip(probability, epsilon, 1.0 - epsilon) / (
        1.0 - np.clip(probability, epsilon, 1.0 - epsilon)
    ))


def ece_score(
    y_true: Sequence[float],
    y_prob: Sequence[float],
    n_bins: int = CLASSIFIER_ECE_BINS,
) -> tuple[float, list[dict[str, float]]]:
    """Expected calibration error with equal-frequency bins.

    Returns ``(ece, bins)`` where ``bins`` is a compact reliability table
    (``n``, ``mean_probability``, ``positive_rate``, ``weight``).
    """
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_prob = np.asarray(y_prob, dtype=float).ravel()
    if y_true.size != y_prob.size:
        raise ValueError("y_true and y_prob must have the same length")
    if y_true.size == 0:
        return float("nan"), []
    order = np.argsort(y_prob, kind="mergesort")
    sorted_prob = y_prob[order]
    sorted_true = y_true[order]
    edges = np.unique(np.quantile(sorted_prob, np.linspace(0, 1, n_bins + 1)))
    if edges.size < 2:
        mean_prob = float(y_prob.mean())
        positive_rate = float(y_true.mean())
        return float(abs(mean_prob - positive_rate)), [
            {"n": float(y_true.size), "mean_probability": mean_prob,
             "positive_rate": positive_rate, "weight": 1.0}
        ]
    bins: list[dict[str, float]] = []
    total = float(y_true.size)
    ece = 0.0
    for lower, upper in zip(edges[:-1], edges[1:]):
        mask = (sorted_prob >= lower) & (sorted_prob < upper) if upper < edges[-1] else (
            (sorted_prob >= lower) & (sorted_prob <= upper)
        )
        count = int(mask.sum())
        if count == 0:
            continue
        mean_prob = float(sorted_prob[mask].mean())
        positive_rate = float(sorted_true[mask].mean())
        weight = count / total
        ece += weight * abs(mean_prob - positive_rate)
        bins.append({"n": float(count), "mean_probability": mean_prob,
                     "positive_rate": positive_rate, "weight": weight})
    return float(ece), bins


def calibration_slope_intercept(
    y_true: Sequence[float],
    y_prob: Sequence[float],
) -> tuple[float, float]:
    """Calibration slope/intercept from regressing y on logit(p) (both classes only)."""
    y_true = np.asarray(y_true, dtype=float).ravel()
    if y_true.size == 0 or len(np.unique(y_true)) < 2:
        return float("nan"), float("nan")
    logits = _safe_logit(np.asarray(y_prob, dtype=float).ravel()).reshape(-1, 1)
    from sklearn.linear_model import LogisticRegression

    labels = y_true.astype(int)
    if len(np.unique(labels)) < 2:
        return float("nan"), float("nan")
    model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    try:
        model.fit(logits, labels)
    except ValueError:
        return float("nan"), float("nan")
    return float(model.coef_.ravel()[0]), float(model.intercept_.ravel()[0])


def select_threshold(
    y_true: Sequence[float],
    y_prob: Sequence[float],
    policy: str = DEFAULT_THRESHOLD_POLICY,
) -> float:
    """Choose a diagnostic threshold on the given data (val only in the protocol).

    ``max_f1`` -- threshold maximising F1 (ties broken towards the larger
    threshold, then towards 0.5 for determinism); ``youden`` -- maximising
    TPR - FPR; ``"0.5"`` -- literal ``0.5``.
    """
    if policy == "0.5":
        return 0.5
    y_true = np.asarray(y_true, dtype=int).ravel()
    y_prob = np.asarray(y_prob, dtype=float).ravel()
    if y_true.size == 0 or len(np.unique(y_true)) < 2:
        return 0.5
    if policy == "max_f1":
        candidates = np.unique(np.clip(y_prob, 0.0, 1.0))
        # include 0.5 as a candidate even when no probability equals it
        candidates = np.unique(np.concatenate([candidates, [0.5]]))
        predicted = y_prob >= candidates[:, None]
        tp = (predicted & (y_true == 1)[None, :]).sum(axis=1)
        fp = (predicted & (y_true == 0)[None, :]).sum(axis=1)
        fn = (~predicted & (y_true == 1)[None, :]).sum(axis=1)
        denom = 2 * tp + fp + fn
        f1 = np.divide(2 * tp, denom, out=np.zeros_like(denom, dtype=float), where=denom > 0)
        best = np.flatnonzero(f1 == f1.max())
        # deterministic tie-break: larger threshold among the best, then 0.5
        best_threshold = candidates[best].max()
        return float(best_threshold)
    if policy == "youden":
        fpr, tpr, thresholds = roc_curve(y_true, y_prob)
        finite = np.isfinite(thresholds)
        if not finite.any():
            return 0.5
        scores = tpr[finite] - fpr[finite]
        return float(thresholds[finite][int(np.argmax(scores))])
    raise ValueError(f"unknown threshold policy {policy!r}")


def binary_metrics(
    y_true: Sequence[float],
    y_prob: Sequence[float],
    threshold: float | None = None,
    *,
    threshold_policy: str = DEFAULT_THRESHOLD_POLICY,
    n_bins: int = CLASSIFIER_ECE_BINS,
    include_policy_thresholds: bool = True,
) -> dict[str, Any]:
    """Complete diagnostic metric bundle for the `has_ai` classifier.

    ``ap_baseline`` is the prevalence of the **exact evaluation set**, which is
    the reference level of PR-AUC (``average_precision``) for that set.

    ``include_policy_thresholds=False`` disables *any* threshold optimisation
    (max-F1/Youden/0.5 sweep) inside this function. The one-shot final
    evaluation must pass ``False`` and an explicit frozen ``threshold``: it is
    not allowed to derive a threshold from the evaluation labels.
    """
    y_true = np.asarray(y_true, dtype=int).ravel()
    y_prob = np.asarray(y_prob, dtype=float).ravel()
    if y_true.size != y_prob.size:
        raise ValueError("y_true and y_prob must have the same length")
    result: dict[str, Any] = {"n": int(y_true.size)}
    if y_true.size == 0:
        return result
    prevalence = float(y_true.mean())
    result["n_positive"] = int(y_true.sum())
    result["n_negative"] = int((y_true == 0).sum())
    result["prevalence"] = prevalence
    both_classes = len(np.unique(y_true)) == 2
    result["roc_auc"] = float(roc_auc_score(y_true, y_prob)) if both_classes else float("nan")
    result["pr_auc"] = float(average_precision_score(y_true, y_prob)) if both_classes else float("nan")
    result["pr_auc_baseline"] = prevalence
    result["pr_auc_uplift"] = (
        float(result["pr_auc"] - prevalence) if both_classes else float("nan")
    )
    result["log_loss"] = float(log_loss(y_true, np.clip(y_prob, 1e-12, 1 - 1e-12),
                                       labels=[0, 1]))
    result["brier"] = float(brier_score_loss(y_true, np.clip(y_prob, 0.0, 1.0)))
    ece, reliability = ece_score(y_true, y_prob, n_bins=n_bins)
    result["ece"] = float(ece)
    result["reliability_bins"] = reliability
    slope, intercept = calibration_slope_intercept(y_true, y_prob)
    result["calibration_slope"] = slope
    result["calibration_intercept"] = intercept
    if threshold is None:
        threshold = select_threshold(y_true, y_prob, policy=threshold_policy)
    result["threshold"] = float(threshold)
    predicted = (y_prob >= threshold).astype(int)
    tp = int(((predicted == 1) & (y_true == 1)).sum())
    fp = int(((predicted == 1) & (y_true == 0)).sum())
    tn = int(((predicted == 0) & (y_true == 0)).sum())
    fn = int(((predicted == 0) & (y_true == 1)).sum())
    result["confusion_matrix"] = {"tp": tp, "fp": fp, "tn": tn, "fn": fn}
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, predicted, average="binary", zero_division=0
    )
    result["precision"] = float(precision)
    result["recall"] = float(recall)
    result["f1"] = float(f1)
    result["macro_f1"] = float(f1_score(y_true, predicted, average="macro", zero_division=0))
    result["balanced_accuracy"] = float(
        0.5 * (recall + (tn / (tn + fp) if (tn + fp) else 0.0))
    )
    # per-policy thresholds are reported for diagnostics (not used by product)
    if include_policy_thresholds:
        result["thresholds"] = {
            policy: float(select_threshold(y_true, y_prob, policy=policy))
            for policy in ("max_f1", "youden", "0.5")
        }
    else:
        result["thresholds"] = {"frozen": float(threshold)}
    return result


def regression_metrics(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    *,
    n_bins: int = REGRESSOR_ECE_BINS,
) -> dict[str, Any]:
    """Metrics for the conditional regressor / the Hurdle point estimate."""
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    if y_true.size != y_pred.size:
        raise ValueError("y_true and y_pred must have the same length")
    result: dict[str, Any] = {"n": int(y_true.size)}
    if y_true.size == 0:
        return result
    residual = y_true - y_pred
    result["mae"] = float(np.mean(np.abs(residual)))
    result["mse"] = float(np.mean(residual ** 2))
    result["rmse"] = float(np.sqrt(result["mse"]))
    total_ss = float(np.sum((y_true - y_true.mean()) ** 2))
    result["r2"] = float(1.0 - np.sum(residual ** 2) / total_ss) if total_ss > 0 else float("nan")
    clipped_true = np.clip(y_true, 0.0, 1.0)
    clipped_pred = np.clip(y_pred, 0.0, 1.0)
    result["brier"] = float(np.mean((clipped_true - clipped_pred) ** 2))
    ece, reliability = ece_score(clipped_true, clipped_pred, n_bins=n_bins)
    result["ece"] = float(ece)
    result["reliability_bins"] = reliability
    result["spearman"] = float(_spearman(y_true, y_pred))
    result["std_pred"] = float(np.std(y_pred))
    result["std_true"] = float(np.std(y_true))
    result["std_ratio"] = (
        float(result["std_pred"] / result["std_true"]) if result["std_true"] > 0 else float("nan")
    )
    result["residual_mean"] = float(np.mean(residual))
    result["residual_std"] = float(np.std(residual))
    result["n_unique_predictions"] = int(np.unique(y_pred).size)
    result["share_clipped"] = float(np.mean((y_pred < 0.0) | (y_pred > 1.0)))
    result["prediction_min"] = float(np.min(y_pred))
    result["prediction_max"] = float(np.max(y_pred))
    return result


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    from scipy.stats import spearmanr

    if x.size < 2 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(spearmanr(x, y).statistic)


def delta_with_ci(
    y_true: Sequence[float],
    pred_a: Sequence[float],
    pred_b: Sequence[float],
    groups: Sequence[Any],
    metric: Callable[[np.ndarray, np.ndarray], float],
    *,
    n_boot: int = DEFAULT_N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Cluster-bootstrap CI for ``metric(a) - metric(b)`` and for both metrics.

    ``metric`` takes ``(y_true, prediction)`` and returns a scalar (e.g. MAE).
    Resampling is done at the group level so rows of one repo/RecordId stay
    together; the same resamples are used for A and B (paired bootstrap).
    """
    y_true = np.asarray(y_true, dtype=float).ravel()
    pred_a = np.asarray(pred_a, dtype=float).ravel()
    pred_b = np.asarray(pred_b, dtype=float).ravel()
    groups = np.asarray(groups)
    if not (y_true.size == pred_a.size == pred_b.size == groups.size):
        raise ValueError("all arrays must have the same length")
    unique_groups = np.unique(groups)
    rng = np.random.default_rng(seed)
    deltas: list[float] = []
    a_values: list[float] = []
    b_values: list[float] = []
    indices_by_group = {group: np.flatnonzero(groups == group) for group in unique_groups}
    for _ in range(int(n_boot)):
        sampled = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        indices = np.concatenate([indices_by_group[group] for group in sampled])
        try:
            a = float(metric(y_true[indices], pred_a[indices]))
            b = float(metric(y_true[indices], pred_b[indices]))
        except (ValueError, ZeroDivisionError):
            continue
        a_values.append(a)
        b_values.append(b)
        deltas.append(a - b)
    result: dict[str, Any] = {"n_boot": len(deltas), "n_groups": int(unique_groups.size)}
    if not deltas:
        result.update({"metric_a": float("nan"), "metric_b": float("nan"),
                       "delta": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")})
        return result
    delta = float(np.mean(deltas))
    result.update(
        {
            "metric_a": float(np.mean(a_values)),
            "metric_b": float(np.mean(b_values)),
            "delta": delta,
            "ci_low": float(np.percentile(deltas, 2.5)),
            "ci_high": float(np.percentile(deltas, 97.5)),
            "share_positive": float(np.mean(np.asarray(deltas) > 0)),
        }
    )
    return result


def hurdle_decomposition(
    y_true: Sequence[float],
    probability: Sequence[float],
    conditional: Sequence[float],
) -> dict[str, Any]:
    """Exact Hurdle error decomposition ``e = E_cls + E_reg``.

    ``E_cls = r (p - z)``, ``E_reg = z (r - Y)`` with ``z = 1[Y > 0]`` and
    ``q = p * r``. Reported terms are descriptive; they are not used for model
    selection.
    """
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.asarray(probability, dtype=float).ravel()
    r = np.asarray(conditional, dtype=float).ravel()
    if not (y.size == p.size == r.size):
        raise ValueError("y_true, probability and conditional must have the same length")
    z = (y > 0).astype(float)
    q = p * r
    error = q - y
    e_cls = r * (p - z)
    e_reg = z * (r - y)
    identity_error = float(np.max(np.abs(error - (e_cls + e_reg)))) if y.size else 0.0
    sq_total = float(np.sum(error ** 2))
    result: dict[str, Any] = {
        "n": int(y.size),
        "mae": float(np.mean(np.abs(error))) if y.size else float("nan"),
        "mse": float(np.mean(error ** 2)) if y.size else float("nan"),
        "rmse": float(np.sqrt(np.mean(error ** 2))) if y.size else float("nan"),
        "mae_classifier_term": float(np.mean(np.abs(e_cls))) if y.size else float("nan"),
        "mae_regressor_term": float(np.mean(np.abs(e_reg))) if y.size else float("nan"),
        "mean_error": float(np.mean(error)) if y.size else float("nan"),
        "sq_share_classifier": float(np.sum(e_cls ** 2) / sq_total) if sq_total > 0 else float("nan"),
        "sq_share_regressor": float(np.sum(e_reg ** 2) / sq_total) if sq_total > 0 else float("nan"),
        "sq_share_cross": float(2.0 * np.sum(e_cls * e_reg) / sq_total) if sq_total > 0 else float("nan"),
        "identity_max_abs_error": identity_error,
        "mae_zeros": float(np.mean(np.abs(error[z == 0]))) if np.any(z == 0) else float("nan"),
        "mae_positives": float(np.mean(np.abs(error[z == 1]))) if np.any(z == 1) else float("nan"),
    }
    return result


def hurdle_ablations(
    y_true: Sequence[float],
    probability: Sequence[float],
    conditional: Sequence[float],
    positive_mean: float,
) -> dict[str, dict[str, Any]]:
    """Ablation ladder for the Hurdle model: p*mean, r-only, p*r, oracle-p.

    ``oracle-p`` uses the evaluation labels only as a *diagnostic* upper bound
    (``z * r``); it is never used for selection.
    """
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.asarray(probability, dtype=float).ravel()
    r = np.asarray(conditional, dtype=float).ravel()
    z = (y > 0).astype(float)
    return {
        "p_times_mean": regression_metrics(y, np.clip(p * positive_mean, 0.0, 1.0)),
        "r_only": regression_metrics(y, np.clip(r, 0.0, 1.0)),
        "full_hurdle": regression_metrics(y, np.clip(p * r, 0.0, 1.0)),
        "oracle_p": regression_metrics(y, np.clip(z * r, 0.0, 1.0)),
    }


# ---------------------------------------------------------------------------
# Subgroup helpers
# ---------------------------------------------------------------------------
def low_ratio_masks(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    """Masks for true ``ai_ratio`` below the small-share thresholds.

    The masks include zero-ratio rows (``ai_ratio == 0``) because they are part
    of the full evaluation distribution; ``positives`` recall diagnostics are
    reported separately by the scripts.
    """
    ratio = frame["ai_ratio"].to_numpy(dtype=float)
    return {
        f"ai_ratio_lt_{int(threshold * 100)}pct": ratio < threshold
        for threshold in LOW_RATIO_THRESHOLDS
    }


def size_bucket_labels(frame: pd.DataFrame) -> np.ndarray:
    """Deterministic file-size buckets (bytes), aligned with config limits."""
    sizes = frame["size_bytes"].to_numpy(dtype=float)
    labels = np.full(sizes.shape, "medium_30_100k", dtype=object)
    labels[sizes <= config.SIZE_LIMIT_EXPERIMENTS[0]] = "small_le_30k"
    labels[sizes > config.SIZE_LIMIT_EXPERIMENTS[1]] = "large_gt_100k"
    return labels


def metric_by_mask(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    mask: np.ndarray,
    *,
    metric: Callable[[np.ndarray, np.ndarray], dict[str, Any]],
    threshold: float | None = None,
) -> dict[str, Any]:
    """Compute a metric bundle on a subset (returns ``n`` even for tiny subsets)."""
    mask = np.asarray(mask, dtype=bool)
    if mask.sum() == 0:
        return {"n": 0}
    return metric(y_true[mask], y_prob[mask], threshold=threshold)


def repo_holdout_summary(
    y_true: Sequence[float],
    y_prob: Sequence[float],
    repos: Sequence[Any],
    *,
    min_rows: int = MIN_REPO_METRIC_ROWS,
) -> dict[str, Any]:
    """Per-repo diagnostic summary and leave-top-k-repos-out sensitivity."""
    y = np.asarray(y_true, dtype=int).ravel()
    p = np.asarray(y_prob, dtype=float).ravel()
    repos = np.asarray(repos)
    rows: list[dict[str, Any]] = []
    for repo in pd.unique(repos):
        mask = repos == repo
        if int(mask.sum()) < min_rows or len(np.unique(y[mask])) < 2:
            continue
        rows.append(
            {
                "repo": str(repo),
                "n": int(mask.sum()),
                "roc_auc": float(roc_auc_score(y[mask], p[mask])),
                "pr_auc": float(average_precision_score(y[mask], p[mask])),
                "brier": float(brier_score_loss(y[mask], np.clip(p[mask], 0, 1))),
            }
        )
    rows.sort(key=lambda item: item["n"], reverse=True)
    top_repos = [row["repo"] for row in rows[:LEAVE_TOP_K_REPOS]]
    leave_out: dict[str, Any] = {}
    for repo in top_repos:
        mask = repos != repo
        if len(np.unique(y[mask])) < 2:
            continue
        leave_out[repo] = {
            "n": int(mask.sum()),
            "roc_auc": float(roc_auc_score(y[mask], p[mask])),
            "pr_auc": float(average_precision_score(y[mask], p[mask])),
            "brier": float(brier_score_loss(y[mask], np.clip(p[mask], 0, 1))),
        }
    return {
        "n_repos_evaluated": len(rows),
        "per_repo": rows[:50],
        "mean_repo_roc_auc": float(np.mean([row["roc_auc"] for row in rows])) if rows else float("nan"),
        "mean_repo_pr_auc": float(np.mean([row["pr_auc"] for row in rows])) if rows else float("nan"),
        "leave_top_k_repos_out": leave_out,
        "top_repos_by_n": top_repos,
    }


# ---------------------------------------------------------------------------
# Safe artifact writing
# ---------------------------------------------------------------------------
def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=1, ensure_ascii=False)
        Path(temporary).replace(path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def new_run_id(stage: str, *parts: str) -> str:
    """Deterministic-ish run id: ``stage-<parts>-<UTC timestamp>``."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    safe_parts = [str(part).replace(" ", "_").replace("/", "-") for part in parts if part]
    return "-".join([stage, *safe_parts, stamp])


def append_metrics(
    *,
    run_id: str,
    stage: str,
    summary: Mapping[str, Any],
    payload: Mapping[str, Any],
    metrics_path: Path | None = None,
    runs_dir: Path | None = None,
) -> Path:
    """Append one experiment run to ``metrics.json`` and ``runs/<run_id>.json``.

    Uses the same flock convention as ``training/prepare_dataset.py``; existing
    keys and history entries are preserved (append-only). Returns the path of
    the full run artifact.
    """
    metrics_path = Path(metrics_path or config.METRICS_JSON)
    runs_dir = Path(runs_dir or RUNS_DIR)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)
    run_path = runs_dir / f"{run_id}.json"
    _atomic_write_json(
        run_path,
        {
            "schema_version": METRICS_SCHEMA_VERSION,
            "run_id": run_id,
            "stage": stage,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "summary": dict(summary),
            **dict(payload),
        },
    )
    lock_path = metrics_path.with_suffix(metrics_path.suffix + ".lock")
    with lock_path.open("w", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            if metrics_path.is_file():
                try:
                    data = json.loads(metrics_path.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    data = {"_legacy_non_json": metrics_path.read_text(encoding="utf-8")}
            else:
                data = {}
            if not isinstance(data, dict):
                data = {"_legacy": data}
            history = data.get("history")
            if not isinstance(history, list):
                history = []
            history.append(
                {
                    "stage": stage,
                    "run_id": run_id,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    **dict(summary),
                }
            )
            data["history"] = history
            runs = data.get("runs")
            if not isinstance(runs, dict):
                runs = {}
            runs[run_id] = {
                "stage": stage,
                "run_path": str(run_path),
                **dict(summary),
            }
            data["runs"] = runs
            data["schema_version"] = data.get("schema_version", METRICS_SCHEMA_VERSION)
            _atomic_write_json(metrics_path, data)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
    return run_path


def load_run_payload(run_id: str, *, runs_dir: Path | None = None) -> dict[str, Any]:
    """Load a full run payload written by :func:`append_metrics`."""
    runs_dir = Path(runs_dir or RUNS_DIR)
    path = runs_dir / f"{run_id}.json"
    if not path.is_file():
        raise FileNotFoundError(f"run artifact not found: {path} (run the training script first)")
    return json.loads(path.read_text(encoding="utf-8"))


def latest_run_id(stage: str, *, runs_dir: Path | None = None) -> str:
    """Latest run id for a stage, used as a convenience default for evaluate.py."""
    runs_dir = Path(runs_dir or RUNS_DIR)
    candidates = sorted(
        (path.stem for path in runs_dir.glob("*.json")),
        key=lambda name: runs_dir.joinpath(f"{name}.json").stat().st_mtime,
    )
    for name in reversed(candidates):
        try:
            payload = json.loads((runs_dir / f"{name}.json").read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if payload.get("stage") == stage:
            return name
    raise FileNotFoundError(f"no completed run for stage {stage!r} in {runs_dir}")


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------
def save_figure(figure: Any, name: str, *, plots_dir: Path | None = None) -> Path:
    """Save a matplotlib figure to ``experiments/plots/<name>.png`` and close it."""
    import matplotlib

    matplotlib.use("Agg")
    plots_dir = Path(plots_dir or PLOTS_DIR)
    plots_dir.mkdir(parents=True, exist_ok=True)
    path = plots_dir / f"{name}.{PLOT_FORMAT}"
    figure.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(figure)
    return path


def schema_metadata() -> dict[str, Any]:
    """Schema provenance written into every run payload."""
    return {
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_schema_hash": schema_hash(),
        "feature_names": list(FEATURE_NAMES),
        "n_features": len(FEATURE_NAMES),
    }



# ---------------------------------------------------------------------------
# Final acceptance criteria (parameters; frozen before the one-shot test)
# ---------------------------------------------------------------------------
#: Proposed acceptance thresholds (see `.research/hurdle_protocol.md` §7 and
#: the validation protocol). They are *parameters*, not results: the final report compares the
#: frozen metrics against them and records explicit pass/fail.
ACCEPTANCE = {
    "classifier": {
        "roc_auc_min": 0.65,
        "roc_auc_target": 0.75,
        "pr_auc_uplift_min": 0.05,
        "pr_auc_uplift_target": 0.10,
        "brier_rel_gain_min": 0.10,
        "brier_rel_gain_target": 0.20,
        "log_loss_rel_gain_min": 0.05,
        "log_loss_rel_gain_target": 0.10,
        "ece_max": 0.05,
        "ece_target": 0.03,
        "slope_low": 0.70,
        "slope_high": 1.30,
        "bias_abs_max": 0.03,
        "subgroup_auc_min": 0.60,
        "lomm_min_folds": 2,
    },
    "regressor": {
        "mae_rel_gain_min": 0.10,
        "mae_rel_gain_target": 0.15,
        "r2_min": 0.0,
        "r2_target": 0.05,
        "spearman_min": 0.20,
        "std_ratio_min": 0.30,
        "slope_low": 0.70,
        "slope_high": 1.30,
        "lomm_min_folds": 2,
    },
    "hurdle": {
        "mae_rel_gain_min": 0.15,
        "mae_rel_gain_target": 0.25,
        "r2_min": 0.0,
        "r2_target": 0.05,
        "rmse_rel_gain_min": 0.15,
        "lomm_min_folds": 2,
    },
}
ACCEPTANCE_VERSION = "acceptance/v1"


def _gate(gate_id: str, criterion: str, value: Any, threshold: Any,
          passed: bool, population: str, detail: str = "") -> dict[str, Any]:
    return {
        "id": gate_id,
        "criterion": criterion,
        "value": value,
        "threshold": threshold,
        "passed": bool(passed),
        "population": population,
        "detail": detail,
        "n_samples": 0,
        "bootstrap_n": 0,
    }


def _finite(value: Any) -> bool:
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def size_bucket_labels_kib(frame: pd.DataFrame) -> np.ndarray:
    """Final-report size buckets: <=10 KiB, 10-30, 30-100, >100 KiB."""
    sizes = frame["size_bytes"].to_numpy(dtype=float)
    labels = np.full(sizes.shape, "30_100KiB", dtype=object)
    labels[sizes <= 10 * 1024] = "le_10KiB"
    labels[(sizes > 10 * 1024) & (sizes <= 30 * 1024)] = "10_30KiB"
    labels[sizes > 100 * 1024] = "gt_100KiB"
    return labels


def bootstrap_ci(
    y_true: Sequence[float],
    score: Sequence[float],
    groups: Sequence[Any],
    metric: Callable[[np.ndarray, np.ndarray], float],
    *,
    n_boot: int = DEFAULT_N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Cluster-bootstrap CI for one metric.

    Returns the original point estimate separately from the bootstrap mean
    (``point`` vs ``bootstrap_mean``) so the final report cannot confuse them.
    """
    y = np.asarray(y_true, dtype=float).ravel()
    s = np.asarray(score, dtype=float).ravel()
    groups = np.asarray(groups)
    if not (y.size == s.size == groups.size):
        raise ValueError("y_true, score and groups must have the same length")
    try:
        point = float(metric(y, s))
    except (ValueError, ZeroDivisionError):
        point = float("nan")
    unique = np.unique(groups)
    rng = np.random.default_rng(seed)
    indices_by_group = {group: np.flatnonzero(groups == group) for group in unique}
    values: list[float] = []
    for _ in range(int(n_boot)):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        indices = np.concatenate([indices_by_group[group] for group in sampled])
        try:
            value = float(metric(y[indices], s[indices]))
        except (ValueError, ZeroDivisionError):
            continue
        if np.isfinite(value):
            values.append(value)
    if not values:
        return {"n_boot": 0, "point": point, "bootstrap_mean": float("nan"),
                "ci_low": float("nan"), "ci_high": float("nan")}
    return {
        "n_boot": len(values),
        "point": point,
        "bootstrap_mean": float(np.mean(values)),
        "ci_low": float(np.percentile(values, 2.5)),
        "ci_high": float(np.percentile(values, 97.5)),
    }


def classifier_param_value(best_params: Mapping[str, Any], name: str, default: Any = None) -> Any:
    """Read a parameter with the ``clf__``/``classifier__`` step-name fallback."""
    for prefix in ("clf__", "classifier__"):
        key = prefix + name
        if key in best_params:
            return best_params[key]
    return default


def acceptance_classifier(
    metrics: Mapping[str, Any], *, baselines: Mapping[str, Any],
    subgroups: Mapping[str, Any], lomm: Mapping[str, Any], population: str,
) -> list[dict[str, Any]]:
    """A-gates for the probability classifier (explicit numbers + pass/fail)."""
    thresholds = ACCEPTANCE["classifier"]
    prevalence = float(baselines["prevalence"])
    roc_auc = float(metrics.get("roc_auc", float("nan")))
    pr_auc = float(metrics.get("pr_auc", float("nan")))
    pr_uplift = float(metrics.get("pr_auc_uplift", pr_auc - prevalence))
    brier = float(metrics.get("brier", float("nan")))
    brier_baseline = prevalence * (1.0 - prevalence)
    logloss = float(metrics.get("log_loss", float("nan")))
    logloss_baseline = float("nan")
    if 0.0 < prevalence < 1.0:
        logloss_baseline = -(prevalence * np.log(prevalence)
                             + (1 - prevalence) * np.log(1 - prevalence))
    ece = float(metrics.get("ece", float("nan")))
    slope = float(metrics.get("calibration_slope", float("nan")))
    bias = float(baselines.get("mean_bias", float("nan")))
    gates = [
        _gate("A1", "roc_auc >= min", roc_auc, thresholds["roc_auc_min"],
              _finite(roc_auc) and roc_auc >= thresholds["roc_auc_min"], population,
              f"target {thresholds['roc_auc_target']}"),
        _gate("A2", "pr_auc_uplift_over_prevalence >= min", pr_uplift,
              thresholds["pr_auc_uplift_min"],
              _finite(pr_uplift) and pr_uplift >= thresholds["pr_auc_uplift_min"],
              population, f"AP={pr_auc}, baseline={prevalence}; target "
                          f"{thresholds['pr_auc_uplift_target']}"),
        _gate("A3", "brier_relative_gain >= min",
              (brier_baseline - brier) / brier_baseline if _finite(brier) else float("nan"),
              thresholds["brier_rel_gain_min"],
              _finite(brier) and brier < brier_baseline
              and (brier_baseline - brier) / brier_baseline >= thresholds["brier_rel_gain_min"],
              population, f"Brier={brier}, constant-baseline={brier_baseline}"),
        _gate("A4", "log_loss_relative_gain >= min",
              (logloss_baseline - logloss) / logloss_baseline
              if _finite(logloss) and _finite(logloss_baseline) else float("nan"),
              thresholds["log_loss_rel_gain_min"],
              _finite(logloss) and _finite(logloss_baseline)
              and (logloss_baseline - logloss) / logloss_baseline
              >= thresholds["log_loss_rel_gain_min"],
              population, f"LogLoss={logloss}, baseline={logloss_baseline}"),
        _gate("A5", "ece <= max", ece, thresholds["ece_max"],
              _finite(ece) and ece <= thresholds["ece_max"], population,
              f"target {thresholds['ece_target']}"),
        _gate("A5b", "calibration_slope in range", slope,
              [thresholds["slope_low"], thresholds["slope_high"]],
              _finite(slope) and thresholds["slope_low"] <= slope <= thresholds["slope_high"],
              population, "calibration-in-the-large slope from y~logit(p)"),
        _gate("A5c", "abs(mean_probability_bias) <= max", abs(bias)
              if _finite(bias) else float("nan"), thresholds["bias_abs_max"],
              _finite(bias) and abs(bias) <= thresholds["bias_abs_max"], population,
              "mean predicted probability - prevalence"),
    ]
    for name in ("ai_ratio_lt_1pct", "ai_ratio_lt_5pct", "ai_ratio_lt_10pct"):
        subgroup = subgroups.get(name) or {}
        auc = subgroup.get("roc_auc")
        if name == "ai_ratio_lt_1pct":
            gates.append(_gate("A6_lt1pct", "small-share subgroup reported", auc, "n/a",
                               _finite(auc), population,
                               "diagnostic only: too few positives for a gate"))
        else:
            gates.append(_gate(f"A6_{name}", "subgroup roc_auc >= min", auc,
                               thresholds["subgroup_auc_min"],
                               _finite(auc) and auc >= thresholds["subgroup_auc_min"],
                               population, "small AI-share subgroup"))
    passing_lomm = [
        fold for fold in (lomm or {}).values()
        if isinstance(fold, Mapping) and _finite(fold.get("classifier_roc_auc"))
        and fold["classifier_roc_auc"] >= thresholds["roc_auc_min"]
    ]
    gates.append(_gate("A7", f"lomm folds >= roc_auc_min (>= {thresholds['lomm_min_folds']})",
                       len(passing_lomm), thresholds["lomm_min_folds"],
                       len(passing_lomm) >= thresholds["lomm_min_folds"], population,
                       "strict leave-one-model-out, validation population"))
    return gates


def acceptance_regressor(
    metrics: Mapping[str, Any], *, baselines: Mapping[str, Any],
    lomm: Mapping[str, Any], population: str,
) -> list[dict[str, Any]]:
    """B-gates for the conditional regressor on positives."""
    thresholds = ACCEPTANCE["regressor"]
    mae = float(metrics.get("mae", float("nan")))
    better_baseline_mae = min(
        float(baselines.get("const_mean_mae", float("nan"))),
        float(baselines.get("const_median_mae", float("nan"))),
    )
    gain = ((better_baseline_mae - mae) / better_baseline_mae
            if _finite(mae) and _finite(better_baseline_mae) and better_baseline_mae > 0
            else float("nan"))
    r2 = float(metrics.get("r2", float("nan")))
    spearman = float(metrics.get("spearman", float("nan")))
    std_ratio = float(metrics.get("std_ratio", float("nan")))
    bias = float(metrics.get("residual_mean", float("nan")))
    bias_ci = baselines.get("bias_ci") or {}
    bias_covered = (
        bias_ci.get("ci_low", float("-inf")) <= 0 <= bias_ci.get("ci_high", float("inf"))
        if bias_ci else _finite(bias)
    )
    slope = float(metrics.get("calibration_slope", float("nan")))
    gates = [
        _gate("B1", "mae_relative_gain_vs_best_constant >= min", gain,
              thresholds["mae_rel_gain_min"],
              _finite(gain) and gain >= thresholds["mae_rel_gain_min"], population,
              f"model MAE={mae}, best constant MAE={better_baseline_mae}; target "
              f"{thresholds['mae_rel_gain_target']}"),
        _gate("B2", "r2 > min", r2, thresholds["r2_min"],
              _finite(r2) and r2 > thresholds["r2_min"], population,
              f"target {thresholds['r2_target']}"),
        _gate("B3a", "spearman >= min", spearman, thresholds["spearman_min"],
              _finite(spearman) and spearman >= thresholds["spearman_min"], population),
        _gate("B3b", "std(pred)/std(y) >= min", std_ratio, thresholds["std_ratio_min"],
              _finite(std_ratio) and std_ratio >= thresholds["std_ratio_min"], population,
              "collapse check"),
        _gate("B4", "residual bias CI covers 0 / abs(bias) small", bias, "CI covers 0",
              bias_covered, population, f"bias CI={bias_ci}"),
        _gate("B4b", "conditional calibration slope in range", slope,
              [thresholds["slope_low"], thresholds["slope_high"]],
              _finite(slope) and thresholds["slope_low"] <= slope <= thresholds["slope_high"],
              population),
    ]
    passing_lomm = [
        fold for fold in (lomm or {}).values()
        if isinstance(fold, Mapping) and _finite(fold.get("regressor_mae"))
        and _finite(fold.get("const_median_mae", float("nan")))
        and fold["regressor_mae"] < fold["const_median_mae"]
    ]
    gates.append(_gate("B6", f"lomm folds beating constant (>= {thresholds['lomm_min_folds']})",
                       len(passing_lomm), thresholds["lomm_min_folds"],
                       len(passing_lomm) >= thresholds["lomm_min_folds"], population))
    return gates


def acceptance_hurdle(
    metrics: Mapping[str, Any], *, baselines: Mapping[str, Any],
    ablations: Mapping[str, Any], lomm: Mapping[str, Any], population: str,
) -> list[dict[str, Any]]:
    """C-gates for the full Hurdle model."""
    thresholds = ACCEPTANCE["hurdle"]
    mae = float(metrics.get("mae", float("nan")))
    rmse = float(metrics.get("rmse", float("nan")))
    better_baseline_mae = min(
        float(baselines.get("dummy_mean_mae", float("nan"))),
        float(baselines.get("dummy_median_mae", float("nan"))),
    )
    better_baseline_rmse = min(
        float(baselines.get("dummy_mean_rmse", float("nan"))),
        float(baselines.get("dummy_median_rmse", float("nan"))),
    )
    mae_gain = ((better_baseline_mae - mae) / better_baseline_mae
                if _finite(mae) and _finite(better_baseline_mae) and better_baseline_mae > 0
                else float("nan"))
    rmse_gain = ((better_baseline_rmse - rmse) / better_baseline_rmse
                 if _finite(rmse) and _finite(better_baseline_rmse) and better_baseline_rmse > 0
                 else float("nan"))
    r2 = float(metrics.get("r2", float("nan")))
    ablation_maes = {
        name: float((ablations.get(name) or {}).get("mae", float("nan")))
        for name in ("p_times_mean", "r_only", "full_hurdle")
    }
    gates = [
        _gate("C1", "mae_relative_gain_vs_best_dummy >= min", mae_gain,
              thresholds["mae_rel_gain_min"],
              _finite(mae_gain) and mae_gain >= thresholds["mae_rel_gain_min"],
              population, f"model MAE={mae}, best dummy MAE={better_baseline_mae}; target "
                          f"{thresholds['mae_rel_gain_target']}"),
        _gate("C2", "r2 > min", r2, thresholds["r2_min"],
              _finite(r2) and r2 > thresholds["r2_min"], population,
              f"target {thresholds['r2_target']}"),
        _gate("C2b", "rmse_relative_gain >= min", rmse_gain,
              thresholds["rmse_rel_gain_min"],
              _finite(rmse_gain) and rmse_gain >= thresholds["rmse_rel_gain_min"],
              population),
    ]
    full_mae = ablation_maes["full_hurdle"]
    for name in ("p_times_mean", "r_only"):
        value = ablation_maes[name]
        gates.append(_gate(
            f"C3_{name}", f"full_hurdle MAE <= {name} MAE", full_mae, value,
            _finite(full_mae) and _finite(value) and full_mae <= value, population,
            f"full={full_mae}, ablation={value}",
        ))
    passing_lomm = [
        fold for fold in (lomm or {}).values()
        if isinstance(fold, Mapping) and _finite(fold.get("hurdle_mae"))
        and _finite(fold.get("dummy_median_mae", float("nan")))
        and fold["hurdle_mae"] < fold["dummy_median_mae"]
    ]
    gates.append(_gate("C5", f"lomm folds beating dummy (>= {thresholds['lomm_min_folds']})",
                       len(passing_lomm), thresholds["lomm_min_folds"],
                       len(passing_lomm) >= thresholds["lomm_min_folds"], population))
    return gates


def acceptance_integration(*, artifacts_ok: bool, threshold_frozen: bool,
                           schema_ok: bool, dependencies_ok: bool,
                           metadata_present: bool, population: str) -> list[dict[str, Any]]:
    """D-gates (integration readiness) with explicit placeholders."""
    checks = [
        ("D1", "artifacts exist and hashes match", artifacts_ok, "frozen config"),
        ("D2", "threshold is frozen (no test-derived threshold)", threshold_frozen,
         "frozen config"),
        ("D3", "feature schema version/hash/order match", schema_ok, "frozen config"),
        ("D4", "dependency versions match", dependencies_ok, "frozen config"),
        ("D5", "models/metadata.json present (pending finalize_model approval)",
         metadata_present, "models/"),
    ]
    return [
        _gate(gate_id, criterion, "pass" if value else "fail", "required",
              bool(value), population, "")
        for gate_id, criterion, value, _ in checks
    ]


def format_ci(value: Any, ci: Mapping[str, Any] | None, digits: int = 4) -> str:
    """Format a point estimate together with the bootstrap mean and CI."""
    try:
        point = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if not ci or not ci.get("n_boot"):
        return f"{point:.{digits}f} (no CI)"
    return (f"{point:.{digits}f} (boot-mean {float(ci['bootstrap_mean']):.{digits}f}, "
            f"95% CI [{float(ci['ci_low']):.{digits}f}, {float(ci['ci_high']):.{digits}f}])")


# ---------------------------------------------------------------------------
# Continuous-target diagnostics : calibration for the regressor
# ---------------------------------------------------------------------------
def continuous_calibration(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    *,
    n_bins: int = 15,
    strategy: str = "quantile",
) -> dict[str, Any]:
    """Calibration of a continuous prediction (no binary casting).

    OLS ``y = a + b * pred`` gives slope/intercept/R²; equal-frequency (or
    equal-width) bins give a continuous reliability table and ECE; residual bias
    is ``mean(pred - y)`` (positive = over-prediction). Never casts y to int.
    """
    from sklearn.linear_model import LinearRegression
    from scipy.stats import spearmanr

    y = np.asarray(y_true, dtype=float).ravel()
    pred = np.asarray(y_pred, dtype=float).ravel()
    if not (y.size == pred.size) or y.size == 0:
        raise ValueError("y_true and y_pred must be non-empty and same length")
    design = pred.reshape(-1, 1)
    regression = LinearRegression().fit(design, y)
    slope = float(regression.coef_.ravel()[0])
    intercept = float(regression.intercept_)
    r2 = float(regression.score(design, y))
    # reliability bins on the continuous target
    if strategy == "quantile":
        edges = np.unique(np.quantile(pred, np.linspace(0, 1, n_bins + 1)))
    elif strategy == "width":
        edges = np.linspace(float(pred.min()), float(pred.max()), n_bins + 1)
    else:
        raise ValueError("strategy must be 'quantile' or 'width'")
    bins: list[dict[str, float]] = []
    ece = 0.0
    if edges.size >= 2:
        for lower, upper in zip(edges[:-1], edges[1:]):
            mask = (pred >= lower) & (pred <= upper if upper == edges[-1] else pred < upper)
            if not mask.any():
                continue
            weight = float(mask.mean())
            mean_pred = float(pred[mask].mean())
            mean_true = float(y[mask].mean())
            ece += weight * abs(mean_pred - mean_true)
            bins.append({"n": float(mask.sum()), "weight": weight,
                         "mean_prediction": mean_pred, "mean_target": mean_true})
    else:
        mean_pred = float(pred.mean()); mean_true = float(y.mean())
        ece = abs(mean_pred - mean_true)
        bins.append({"n": float(y.size), "weight": 1.0,
                     "mean_prediction": mean_pred, "mean_target": mean_true})
    return {
        "slope": slope,
        "intercept": intercept,
        "r2": r2,
        "ece": float(ece),
        "residual_bias": float(np.mean(pred - y)),
        "reliability_bins": bins,
        "n": int(y.size),
        "spearman": float(spearmanr(pred, y).statistic) if y.size > 2 else float("nan"),
    }


def paired_bootstrap_delta(
    y_true: Sequence[float],
    score_a: Sequence[float],
    score_b: Sequence[float],
    groups: Sequence[Any],
    metric: Callable[[np.ndarray, np.ndarray], float],
    *,
    n_boot: int = 2000,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Paired cluster bootstrap for ``metric(a) - metric(b)``.

    The same group resample is applied to A and B (paired), so the CI reflects
    the paired difference; ``delta > 0`` means A is better for "higher is
    better" metrics or worse for error metrics — callers pass a metric where
    positive delta has the intended direction.
    """
    y = np.asarray(y_true, dtype=float).ravel()
    ya = np.asarray(score_a, dtype=float).ravel()
    yb = np.asarray(score_b, dtype=float).ravel()
    groups = np.asarray(groups)
    unique = np.unique(groups)
    rng = np.random.default_rng(seed)
    indices_by_group = {group: np.flatnonzero(groups == group) for group in unique}
    deltas: list[float] = []
    for _ in range(int(n_boot)):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        indices = np.concatenate([indices_by_group[group] for group in sampled])
        try:
            a = float(metric(y[indices], ya[indices]))
            b = float(metric(y[indices], yb[indices]))
        except (ValueError, ZeroDivisionError):
            continue
        deltas.append(a - b)
    try:
        point_a = float(metric(y, ya)); point_b = float(metric(y, yb))
    except (ValueError, ZeroDivisionError):
        point_a = point_b = float("nan")
    if not deltas:
        return {"n_boot": 0, "point_a": point_a, "point_b": point_b,
                "delta": point_a - point_b, "ci_low": float("nan"),
                "ci_high": float("nan"), "bootstrap_mean": float("nan")}
    delta = point_a - point_b
    return {
        "n_boot": len(deltas),
        "point_a": point_a, "point_b": point_b, "delta": delta,
        "bootstrap_mean": float(np.mean(deltas)),
        "ci_low": float(np.percentile(deltas, 2.5)),
        "ci_high": float(np.percentile(deltas, 97.5)),
    }


# ---------------------------------------------------------------------------
# Acceptance gates A1-A10 / B1-B7 / C1-C6 / D1-D4
# ---------------------------------------------------------------------------
def _gate_status(gate_id: str, criterion: str, value: Any, threshold: Any,
                 status: str, population: str, detail: str = "",
                 n_samples: int = 0, bootstrap_n: int = 0) -> dict[str, Any]:
    if status not in {"PASS", "FAIL", "UNKNOWN"}:
        raise ValueError(f"bad gate status: {status}")
    return {"id": gate_id, "criterion": criterion, "value": value,
            "threshold": threshold, "status": status,
            "passed": status == "PASS", "population": population, "detail": detail,
            "n_samples": int(n_samples), "bootstrap_n": int(bootstrap_n)}


def _status_from_bool(value: bool) -> str:
    return "PASS" if value else "FAIL"


def acceptance_classifier(
    metrics: Mapping[str, Any], *, baselines: Mapping[str, Any],
    subgroups: Mapping[str, Any], lomm: Mapping[str, Any], population: str,
    evidence: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """A1-A10 with explicit PASS/FAIL/UNKNOWN and bootstrap-n annotations."""
    evidence = dict(evidence or {})
    gates: list[dict[str, Any]] = []
    def add(gate_id, criterion, value, threshold, status, detail=""):
        gates.append(_gate_status(gate_id, criterion, value, threshold, status,
                                  population, detail, evidence.get("n_samples", 0),
                                  evidence.get("bootstrap_n", 0)))
    prevalence = float(baselines.get("prevalence", float("nan")))
    roc_auc = float(metrics.get("roc_auc", float("nan")))
    roc_ci = evidence.get("roc_auc_ci") or {}
    if _finite(roc_auc) and roc_ci:
        status = _status_from_bool(roc_auc >= 0.65 and float(roc_ci.get("ci_low", -1)) > 0.5)
        add("A1", "ROC-AUC >= 0.65 and CI lower > 0.5", roc_auc, 0.65, status,
            f"CI=[{roc_ci.get('ci_low')}, {roc_ci.get('ci_high')}], n_boot={roc_ci.get('n_boot')}")
    else:
        add("A1", "ROC-AUC >= 0.65 and CI lower > 0.5", roc_auc, 0.65, "UNKNOWN", "CI evidence missing")
    pr_auc = float(metrics.get("pr_auc", float("nan")))
    pr_uplift = float(metrics.get("pr_auc_uplift", pr_auc - prevalence))
    add("A2", "PR-AUC >= prevalence + 0.05", pr_uplift, 0.05,
        "UNKNOWN" if not _finite(pr_uplift) else _status_from_bool(pr_uplift >= 0.05),
        f"PR-AUC={pr_auc}, prevalence={prevalence}")
    brier = float(metrics.get("brier", float("nan")))
    brier_baseline = prevalence * (1 - prevalence)
    paired_brier = evidence.get("brier_paired") or {}
    if paired_brier:
        baseline_brier = float(paired_brier.get("point_a", float("nan")))
        model_brier = float(paired_brier.get("point_b", float("nan")))
        rel_gain = ((baseline_brier - model_brier) / baseline_brier
                    if _finite(baseline_brier) and baseline_brier > 0 else float("nan"))
        add("A3", "paired Brier gain >= 10% (paired CI > 0)",
            rel_gain, 0.10,
            _status_from_bool(_finite(rel_gain) and rel_gain >= 0.10
                              and float(paired_brier.get("ci_low", -1)) > 0),
            f"paired baseline={baseline_brier}, model={model_brier}, "
            f"delta={paired_brier.get('delta')}, CI=[{paired_brier.get('ci_low')}, "
            f"{paired_brier.get('ci_high')}], n_boot={paired_brier.get('n_boot')}")
    else:
        add("A3", "paired Brier gain >= 10%", float("nan"), 0.10, "UNKNOWN", "paired evidence missing")
    logloss = float(metrics.get("log_loss", float("nan")))
    logloss_baseline = float("nan")
    if 0 < prevalence < 1:
        logloss_baseline = -(prevalence * np.log(prevalence) + (1 - prevalence) * np.log(1 - prevalence))
    logloss_baseline = float(baselines.get("const_prior_log_loss", logloss_baseline))
    rel = ((logloss_baseline - logloss) / logloss_baseline
           if _finite(logloss) and _finite(logloss_baseline) and logloss_baseline > 0 else float("nan"))
    add("A4", "LogLoss gain >= 5%", rel, 0.05,
        "UNKNOWN" if not _finite(rel) else _status_from_bool(rel >= 0.05),
        f"LogLoss={logloss}, baseline={logloss_baseline}")
    ece = float(metrics.get("ece", float("nan")))
    slope = float(metrics.get("calibration_slope", float("nan")))
    bias = float(baselines.get("mean_bias", float("nan")))
    add("A5", "ECE <= 0.05, slope in [0.7,1.3], |bias| <= 0.03", ece, 0.05,
        "UNKNOWN" if not (_finite(ece) and _finite(slope) and _finite(bias))
        else _status_from_bool(ece <= 0.05 and 0.7 <= slope <= 1.3 and abs(bias) <= 0.03),
        f"ECE={ece}, slope={slope}, bias={bias}")
    cv = evidence.get("cv_stability") or {}
    auc_paired = evidence.get("auc_paired") or {}
    if cv and auc_paired and len(cv.get("fold_deltas", [])) == 5 and all(_finite(x) for x in cv["fold_deltas"]):
        fold_wins = sum(delta > 0 for delta in cv["fold_deltas"]); folds = len(cv["fold_deltas"])
        ci_ok = float(auc_paired.get("ci_low", -1)) > 0 and float(auc_paired.get("delta", -1)) > 0
        add("A6", "grouped-CV improvement >=4/5 folds and bootstrap DeltaAUC CI > 0",
            {"fold_wins": fold_wins, "delta_auc": auc_paired.get("delta")},
            ">=4/5 + CI>0",
            _status_from_bool(fold_wins >= 4 and ci_ok),
            f"n_folds={folds}, auc_delta={auc_paired.get('delta')}, "
            f"CI=[{auc_paired.get('ci_low')}, {auc_paired.get('ci_high')}], "
            f"n_boot={auc_paired.get('n_boot')}")
    else:
        add("A6", "grouped-CV + bootstrap DeltaAUC", None, ">=4/5 + CI>0",
            "UNKNOWN", "fold/paired AUC evidence missing")
    for name in ("ai_ratio_lt_1pct", "ai_ratio_lt_5pct", "ai_ratio_lt_10pct"):
        sub = subgroups.get(name) or {}
        auc = sub.get("roc_auc"); recall = sub.get("recall")
        if name == "ai_ratio_lt_1pct":
            add("A7_lt1pct", "small-share subgroup reported (diagnostic)", auc, "n/a",
                "UNKNOWN" if not _finite(auc) else "PASS", f"recall@threshold={recall}")
        else:
            add(f"A7_{name}", "subgroup ROC-AUC >= 0.60", auc, 0.60,
                "UNKNOWN" if not _finite(auc) else _status_from_bool(auc >= 0.60),
                f"recall@threshold={recall}")
    size_only = evidence.get("size_only") or {}
    if size_only and evidence.get("size_buckets"):
        margin = roc_auc - float(size_only.get("roc_auc", float("nan")))
        add("A8", "ROC-AUC >= size-only + 0.05", margin, 0.05,
            _status_from_bool(_finite(margin) and margin >= 0.05),
            f"size_only_auc={size_only.get('roc_auc')}, buckets={bool(evidence.get('size_buckets'))}")
    else:
        add("A8", "size-only supremacy (+0.05)", None, 0.05, "UNKNOWN", "size-only or size-bucket evidence missing")
    lomm_folds = [fold for fold in (lomm or {}).values() if isinstance(fold, Mapping)]
    passing = []
    fold_detail = {}
    for fold in lomm_folds:
        auc = fold.get("classifier_roc_auc")
        matched = float(fold.get("matched_baseline_auc", 0.5))
        if _finite(auc):
            ok = float(auc) >= matched
            fold_detail[fold.get("held_out_model", "?")] = {
                "auc": float(auc), "matched_baseline_auc": matched, "not_worse": ok}
            if ok:
                passing.append(fold)
    reported_all = len(lomm_folds) >= 3
    add("A9", "fold-wise LOMM: classifier AUC not worse than matched baseline, >=2/3 folds",
        len(passing), 2,
        "UNKNOWN" if (not lomm_folds or not reported_all)
        else _status_from_bool(len(passing) >= 2),
        f"folds={fold_detail}")
    threshold_frozen = bool(evidence.get("threshold_frozen"))
    selection_val_only = bool(evidence.get("selection_val_only"))
    add("A10", "threshold/calibration selected on val only (frozen)", 
        {"threshold_frozen": threshold_frozen, "selection_val_only": selection_val_only},
        "both true", _status_from_bool(threshold_frozen and selection_val_only))
    return gates


def acceptance_regressor(
    metrics: Mapping[str, Any], *, baselines: Mapping[str, Any],
    lomm: Mapping[str, Any], population: str,
    evidence: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """B1-B7 with continuous-target calibration (no binary y casting)."""
    evidence = dict(evidence or {})
    gates: list[dict[str, Any]] = []
    def add(gate_id, criterion, value, threshold, status, detail=""):
        gates.append(_gate_status(gate_id, criterion, value, threshold, status,
                                  population, detail, evidence.get("n_samples", 0),
                                  evidence.get("bootstrap_n", 0)))
    mae = float(metrics.get("mae", float("nan")))
    baseline_mae = min(float(baselines.get("const_mean_mae", float("nan"))),
                       float(baselines.get("const_median_mae", float("nan"))))
    paired = evidence.get("mae_paired") or {}
    if paired:
        paired_baseline = float(paired.get("point_a", float("nan")))
        baseline_mae = paired_baseline if _finite(paired_baseline) else baseline_mae
        gain = ((baseline_mae - mae) / baseline_mae
                if _finite(mae) and _finite(baseline_mae) and baseline_mae > 0 else float("nan"))
        add("B1", "MAE gain >= 10% vs const-median (paired CI > 0)", gain, 0.10,
            _status_from_bool(_finite(gain) and gain >= 0.10
                              and float(paired.get("delta", -1)) > 0
                              and float(paired.get("ci_low", -1)) > 0),
            f"delta={paired.get('delta')}, CI=[{paired.get('ci_low')}, {paired.get('ci_high')}], "
            f"n_boot={paired.get('n_boot')}")
    else:
        add("B1", "MAE gain vs const-median", float("nan"), 0.10, "UNKNOWN", "paired evidence missing")
    r2 = float(metrics.get("r2", float("nan")))
    add("B2", "R2 > 0", r2, 0.0, "UNKNOWN" if not _finite(r2) else _status_from_bool(r2 > 0))
    spearman = float(metrics.get("spearman", float("nan")))
    add("B3", "Spearman >= 0.20", spearman, 0.20,
        "UNKNOWN" if not _finite(spearman) else _status_from_bool(spearman >= 0.20))
    calibration = evidence.get("continuous_calibration") or {}
    std_ratio = float(metrics.get("std_ratio", evidence.get("std_ratio", float("nan"))))
    residual_bias = float(calibration.get("residual_bias", float("nan")))
    bias_ci = evidence.get("residual_bias_ci") or {}
    slope = float(calibration.get("slope", float("nan")))
    if calibration and all(_finite(bias_ci.get(k)) for k in ("ci_low", "ci_high")):
        status = _status_from_bool(
            _finite(std_ratio) and std_ratio >= 0.30
            and _finite(slope) and 0.7 <= slope <= 1.3
            and float(bias_ci["ci_low"]) <= 0 <= float(bias_ci["ci_high"])
        )
        add("B4", "no collapse; continuous slope [0.7,1.3]; residual bias CI covers 0",
            {"std_ratio": std_ratio, "slope": slope, "residual_bias": residual_bias,
             "bias_ci": bias_ci}, "all", status,
            "continuous OLS calibration (not binary)")
    else:
        add("B4", "no collapse / calibration", None, "all", "UNKNOWN", "calibration evidence missing")
    bucket_ok = evidence.get("bucket_degradation_ok")
    add("B5", "no large target bucket worse than constant by >10%", bucket_ok,
        "PASS/FAIL", "UNKNOWN" if bucket_ok is None else _status_from_bool(bool(bucket_ok)),
        f"buckets={evidence.get('bucket_degradation')}")
    passing = [fold for fold in (lomm or {}).values()
               if isinstance(fold, Mapping) and _finite(fold.get("regressor_mae"))
               and _finite(fold.get("const_median_mae", float("nan")))
               and fold["regressor_mae"] < fold["const_median_mae"]]
    stability = evidence.get("coefficient_stability")
    if not lomm or stability is None:
        b6_status = "UNKNOWN"
    else:
        b6_status = _status_from_bool(len(passing) >= 2 and bool(stability))
    add("B6", "LOMM >= 2/3 folds beat constant median AND bootstrap coefficient stability",
        len(passing), 2, b6_status,
        f"folds={list((lomm or {}).keys())}; coefficient_stability={stability}")
    range_ok = evidence.get("prediction_range_ok")
    add("B7", "predictions strictly in (0,1), no boundary 0/1", evidence.get("prediction_range"),
        "(0,1)", "UNKNOWN" if range_ok is None else _status_from_bool(bool(range_ok)))
    return gates


def acceptance_hurdle(
    metrics: Mapping[str, Any], *, baselines: Mapping[str, Any],
    ablations: Mapping[str, Any], lomm: Mapping[str, Any], population: str,
    evidence: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    evidence = dict(evidence or {})
    gates: list[dict[str, Any]] = []
    def add(gate_id, criterion, value, threshold, status, detail=""):
        gates.append(_gate_status(gate_id, criterion, value, threshold, status,
                                  population, detail, evidence.get("n_samples", 0),
                                  evidence.get("bootstrap_n", 0)))
    mae = float(metrics.get("mae", float("nan")))
    best_dummy = min(float(baselines.get("dummy_mean_mae", float("nan"))),
                     float(baselines.get("dummy_median_mae", float("nan"))))
    paired = evidence.get("mae_paired") or {}
    if paired:
        paired_baseline = float(paired.get("point_a", float("nan")))
        gain = ((paired_baseline - mae) / paired_baseline
                if _finite(mae) and _finite(paired_baseline) and paired_baseline > 0 else float("nan"))
        add("C1", "MAE gain >= 15% vs best Dummy (paired CI > 0)", gain, 0.15,
            _status_from_bool(_finite(gain) and gain >= 0.15
                              and float(paired.get("delta", -1)) > 0
                              and float(paired.get("ci_low", -1)) > 0),
            f"paired baseline MAE={paired_baseline}, delta={paired.get('delta')}, "
            f"CI=[{paired.get('ci_low')}, {paired.get('ci_high')}], n_boot={paired.get('n_boot')}")
    else:
        add("C1", "MAE gain vs best Dummy", float("nan"), 0.15, "UNKNOWN", "paired evidence missing")
    r2 = float(metrics.get("r2", float("nan")))
    add("C2", "R2 > 0", r2, 0.0, "UNKNOWN" if not _finite(r2) else _status_from_bool(r2 > 0))
    full_value = (ablations.get("full_hurdle") or {}).get("mae")
    full_mae = float(full_value) if _finite(full_value) else float("nan")
    decomposition = evidence.get("decomposition") or {}
    identity_ok = abs(float(decomposition.get("identity_max_abs_error", 1.0))) < 1e-9
    complete_ablations = all(_finite((ablations.get(name) or {}).get("mae"))
                             for name in ("full_hurdle", "p_times_mean", "r_only"))
    dominant = complete_ablations
    for name in ("p_times_mean", "r_only"):
        raw_value = (ablations.get(name) or {}).get("mae")
        value = float(raw_value) if _finite(raw_value) else float("nan")
        if _finite(value) and _finite(full_mae) and full_mae > value:
            dominant = False
    add("C3", "q beats p*mean and r-only; decomposition identity holds",
        {"full": full_mae, "identity": identity_ok}, "both",
        "UNKNOWN" if not complete_ablations else _status_from_bool(dominant and identity_ok))
    passing = [fold for fold in (lomm or {}).values()
               if isinstance(fold, Mapping) and _finite(fold.get("hurdle_mae"))
               and _finite(fold.get("dummy_median_mae", float("nan")))
               and fold["hurdle_mae"] < fold["dummy_median_mae"]]
    add("C4", "LOMM >= 2/3 folds beat Dummy median", len(passing), 2,
        "UNKNOWN" if not lomm else _status_from_bool(len(passing) >= 2))
    classifier_priority = evidence.get("classifier_priority")
    add("C5", "classifier priority: q does not rescue failed A-gates", classifier_priority,
        "A must pass", "UNKNOWN" if classifier_priority is None
        else _status_from_bool(bool(classifier_priority)))
    calibration_ok = evidence.get("classifier_calibrated")
    small_bias = evidence.get("small_share_bias")
    if calibration_ok is None or small_bias is None:
        c6_status = "UNKNOWN"
    else:
        # no extra tolerance: on the <5% AI-share subgroup q must not over-estimate
        c6_status = _status_from_bool(bool(calibration_ok) and float(small_bias) <= 0.0)
    add("C6", "p calibrated (A5) and mean(q - ai_ratio) <= 0 on ai_ratio<5% subgroup",
        {"classifier_calibrated": calibration_ok, "small_share_bias": small_bias},
        "mean over-estimate <= 0", c6_status)
    return gates


def acceptance_integration(
    *, artifacts_ok: bool, threshold_frozen: bool, schema_ok: bool,
    dependencies_ok: bool, metadata_present: bool, population: str,
    evidence: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    evidence = dict(evidence or {})
    gates: list[dict[str, Any]] = []
    def add(gate_id, criterion, value, threshold, status, detail=""):
        gates.append(_gate_status(gate_id, criterion, value, threshold, status,
                                  population, detail, evidence.get("n_samples", 0),
                                  evidence.get("bootstrap_n", 0)))
    if (not all(_finite(evidence.get(key)) for key in
                ("latency_us", "static_slowdown", "worker_e2e_s"))
            or evidence.get("load_once") is None):
        add("D1", "static slowdown <= 10%, worker <= 4s, ML <= 5 ms, load-once",
            None, "all", "UNKNOWN", "latency/slowdown evidence missing")
    else:
        slowdown = float(evidence["static_slowdown"])
        worker = float(evidence.get("worker_e2e_s", float("nan")))
        latency = float(evidence["latency_us"])
        load_once = bool(evidence.get("load_once"))
        add("D1", "static slowdown <= 10%, worker <= 4s, ML <= 5 ms, load-once",
            {"static_slowdown": slowdown, "worker_e2e_s": worker,
             "latency_us": latency, "load_once": load_once}, "all",
            _status_from_bool(slowdown <= 0.10 and np.isfinite(worker) and worker <= 4.0
                              and latency <= 5000.0 and load_once),
            evidence.get("method", "measured"))
    degradation = evidence.get("degradation")
    add("D2", "API degradation: 200 + model_unavailable + null numbers",
        degradation, "200/model_unavailable/null",
        "UNKNOWN" if degradation is None
        else _status_from_bool(bool(degradation.get("passed")
                                    if isinstance(degradation, Mapping) else degradation)),
        str(degradation))
    tests = evidence.get("tests")
    add("D3", "actual unittest suite green", tests, "returncode 0",
        "UNKNOWN" if tests is None
        else _status_from_bool(bool(tests.get("passed")
                                    if isinstance(tests, Mapping) else tests)),
        str(tests))
    repro = evidence.get("reproducibility")
    if repro is None:
        d4_status = "UNKNOWN"
    elif isinstance(repro, Mapping):
        d4_status = _status_from_bool(bool(repro.get("hash_ok"))
                                      and bool(repro.get("deps_ok"))
                                      and bool(repro.get("schema_ok")))
    else:
        d4_status = _status_from_bool(bool(repro))
    add("D4", "deterministic hash/schema/deps verification", repro, "all hashes match",
        d4_status, str(repro))
    return gates

__all__ = [
    "FEATURES_V2_PATH",
    "FEATURES_CATALOG_PATH",
    "RUNS_DIR",
    "PLOTS_DIR",
    "RANDOM_STATE",
    "FEATURE_SETS",
    "V1_FEATURE_NAMES",
    "SEMEVAL_FEATURE_NAMES",
    "V2_FEATURE_NAMES",
    "KEY_COLUMNS",
    "CALIBRATION_METHODS",
    "CALIBRATION_HOLDOUT_FRACTION",
    "CLASSIFIER_C_GRID",
    "CLASSIFIER_PENALTIES",
    "CLASSIFIER_CLASS_WEIGHTS",
    "THRESHOLD_POLICIES",
    "LOW_RATIO_THRESHOLDS",
    "REGRESSOR_ALPHA_GRID",
    "DEFAULT_N_BOOTSTRAP",
    "MissingDependencyError",
    "CalibrationSplit",
    "require_data_files",
    "load_experiment_frame",
    "split_mask",
    "feature_matrix",
    "feature_set_names",
    "make_calibration_split",
    "ece_score",
    "calibration_slope_intercept",
    "select_threshold",
    "binary_metrics",
    "regression_metrics",
    "delta_with_ci",
    "hurdle_decomposition",
    "hurdle_ablations",
    "low_ratio_masks",
    "size_bucket_labels",
    "metric_by_mask",
    "repo_holdout_summary",
    "new_run_id",
    "append_metrics",
    "load_run_payload",
    "latest_run_id",
    "save_figure",
    "schema_metadata",
    "ACCEPTANCE",
    "ACCEPTANCE_VERSION",
    "size_bucket_labels_kib",
    "bootstrap_ci",
    "classifier_param_value",
    "acceptance_classifier",
    "acceptance_regressor",
    "acceptance_hurdle",
    "acceptance_integration",
    "format_ci",
]
