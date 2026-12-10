"""Series K: classifier experiments for ``has_ai`` (p = P(has_ai=1 | X)).

Training protocol:

* grouped 60/20/20 split from ``experiments/splits/split_v1.json``;
* baselines: DummyClassifier (prior / most_frequent / stratified) and size-only;
* LogisticRegression on feature sets ``v1_37`` / ``semeval_3`` / ``v2_43``;
* GridSearchCV over C / penalty / class_weight inside GroupKFold on train;
* calibration comparison ``none`` / ``sigmoid`` / ``isotonic`` fitted on a
  group-disjoint calibration part of **train** only (val is never used to fit a
  calibrator; test is never used at all by this script);
* metrics on val: ROC-AUC, PR-AUC (``average_precision`` with baseline =
  prevalence of the exact evaluation set), LogLoss, Brier, ECE/reliability,
  calibration slope, P/R/F1/macro-F1 at a val-selected threshold, confusion
  matrix, predicted-probability histogram, subgroups (small ai_ratio, size
  buckets, per-LLM, repo holdout), coefficients.

Design decisions
----------------
* The calibration split is *inside train*: ``GroupShuffleSplit`` over
  ``group_id`` (default 20 % of training groups). The base model is fitted on
  the remaining 80 %; every calibrator is fitted on the calibration part only.
  This satisfies "calibration data not used for its own evaluation" without
  touching val/test. Grouped OOF cross-fitting is a valid alternative but adds
  a second model fit; not needed for the first pass (documented in PLAN §11.1).
* For a fair baseline comparison the DummyClassifier baselines are fitted on the
  full train split (they have no hyper-parameters).
* All artifacts are written with :func:`training.experiment_settings.append_metrics`
  (flock + append-only history); no metrics are fabricated: if the features
  parquet or the teammate ``ml.classifier`` module is absent the script exits
  with a clear message instead of writing numbers.

Usage
-----
    python -m training.train_classifier --help
    python -m training.train_classifier --variant v2_no_dup --feature-sets v1_37,semeval_3,v2_43
    python -m training.train_classifier --variant v1 --feature-sets v2_43 --no-plots
"""

from __future__ import annotations

import argparse
import sys
import warnings
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold

from training import config, experiment_settings as es

#: sklearn's LibLinear does not accept class_weight="balanced" together with
#: multiclass, but has_ai is binary; both penalties are supported.
PENALTY_SOLVERS = {"l2": "lbfgs", "l1": "liblinear"}


class ConvergenceError(RuntimeError):
    """Raised when the classifier search/refit did not converge."""


def require_classifier_convergence(search: Any, captured_warnings: list[Any], *, context: str) -> None:
    """Enforce a successful, converged classifier search (convergence check).

    The search must expose a fitted ``best_estimator_``, finite CV scores and no
    sklearn ConvergenceWarning. Warnings are recorded, never blanket-suppressed.
    """
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.utils.validation import check_is_fitted

    best = getattr(search, "best_estimator_", None)
    if best is None:
        raise ConvergenceError(f"{context}: GridSearchCV has no best_estimator_")
    try:
        check_is_fitted(best)
    except Exception as error:  # noqa: BLE001 - convert to a clear abort
        raise ConvergenceError(f"{context}: best estimator is not fitted: {error}") from error
    scores = getattr(search, "cv_results_", {}).get("mean_test_score", [])
    if not np.all(np.isfinite(np.asarray(scores, dtype=float))):
        raise ConvergenceError(f"{context}: non-finite CV scores; aborting")
    convergence_warnings = [
        warning for warning in captured_warnings
        if issubclass(warning.category, ConvergenceWarning)
    ]
    if convergence_warnings:
        messages = "; ".join(str(warning.message)[:160] for warning in convergence_warnings[:3])
        raise ConvergenceError(
            f"{context}: ConvergenceWarning during search ({len(convergence_warnings)}): "
            f"{messages}"
        )


# ---------------------------------------------------------------------------
# Access to the classifier builders in ml/classifier.py
# ---------------------------------------------------------------------------
def _classifier_module():
    """Import ``code_review_assistant.ml.classifier`` lazily with a clear error."""
    try:
        from code_review_assistant.ml import classifier as classifier_module
    except ImportError as exc:  # pragma: no cover - depends on teammate timing
        raise es.MissingDependencyError(
            "code_review_assistant.ml.classifier is not available yet "
            "(provided by ml.classifier). Wait for it to land, then rerun. "
            "No metrics were written."
        ) from exc
    return classifier_module


def build_pipeline(
    feature_count: int,
    *,
    C: float = 1.0,
    penalty: str = "l2",
    class_weight: Any = None,
) -> Any:
    """Build the agreed classifier Pipeline via the shared ml/classifier builder."""
    classifier_module = _classifier_module()
    if hasattr(classifier_module, "build_classifier_pipeline"):
        return classifier_module.build_classifier_pipeline(
            C=C,
            penalty=penalty,
            class_weight=class_weight,
            solver=PENALTY_SOLVERS[penalty],
            max_iter=es.CLASSIFIER_MAX_ITER,
            random_state=es.RANDOM_STATE,
        )
    # Defensive fallback: keep the documented contract (imputer + scaler + LR)
    # if the teammate builder signature changes. This is NOT used for training
    # once ml.classifier is present; it keeps the script runnable and explicit.
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=C,
                    penalty=penalty,
                    class_weight=class_weight,
                    solver=PENALTY_SOLVERS[penalty],
                    max_iter=es.CLASSIFIER_MAX_ITER,
                    random_state=es.RANDOM_STATE,
                ),
            ),
        ]
    )


def fit_calibrator(estimator: Any, X_cal: np.ndarray, y_cal: np.ndarray, method: str) -> Any:
    """Fit ``none``/``sigmoid``/``isotonic`` calibration on the calibration split."""
    classifier_module = _classifier_module()
    if hasattr(classifier_module, "fit_calibrator"):
        return classifier_module.fit_calibrator(estimator, X_cal, y_cal, method)
    if method == "none":
        return estimator
    raise es.MissingDependencyError(
        "ml.classifier.fit_calibrator is required for calibration; "
        "the teammate module does not expose it yet"
    )


def predict_positive(model: Any, X: np.ndarray) -> np.ndarray:
    """Positive-class probability from a fitted pipeline/calibrated wrapper."""
    try:
        classifier_module = _classifier_module()
        if hasattr(classifier_module, "predict_ai_probabilities"):
            return classifier_module.predict_ai_probabilities(model, X)
    except es.MissingDependencyError:
        pass
    probabilities = model.predict_proba(X)
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.ndim == 1:
        return np.clip(probabilities, 0.0, 1.0)
    return np.clip(probabilities[:, -1], 0.0, 1.0)


def fit_classifier_checked(pipeline: Any, X: np.ndarray, y: np.ndarray, *, context: str):
    """Fit a classifier pipeline, abort on ConvergenceWarning, return (model, warnings)."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.utils.validation import check_is_fitted

    captured: list[Any] = []
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        pipeline.fit(X, y)
    convergence = [w for w in captured if issubclass(w.category, ConvergenceWarning)]
    if convergence:
        raise ConvergenceError(
            f"{context}: ConvergenceWarning during fit: "
            + "; ".join(str(w.message)[:160] for w in convergence[:3])
        )
    try:
        check_is_fitted(pipeline)
    except Exception as error:  # noqa: BLE001
        raise ConvergenceError(f"{context}: classifier not fitted: {error}") from error
    return pipeline, [f"{w.category.__name__}: {str(w.message)[:160]}" for w in captured]


def classifier_step_name(pipeline: Any) -> str:
    """Step name of the LogisticRegression inside the shared classifier builder."""
    steps = getattr(pipeline, "named_steps", {})
    if "classifier" in steps:
        return "classifier"
    if "clf" in steps:
        return "clf"
    raise RuntimeError(f"unexpected classifier pipeline steps: {sorted(steps)}")


# ---------------------------------------------------------------------------
# Grid search
# ---------------------------------------------------------------------------
def run_grid_search(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    groups_fit: np.ndarray,
    *,
    feature_count: int,
    class_weight_mode: str,
    n_jobs: int = -1,
) -> tuple[Any, dict[str, Any]]:
    """GridSearchCV over C/penalty for one class_weight mode (GroupKFold on train)."""
    class_weight = None if class_weight_mode == "none" else class_weight_mode
    estimator = build_pipeline(
        feature_count, C=1.0, penalty="l2", class_weight=class_weight
    )
    step = classifier_step_name(estimator)
    # NOTE: lbfgs cannot solve L1, so the two penalties need different solvers.
    # GridSearchCV cannot vary the solver inside a pipeline step; we therefore
    # run one search per penalty and keep the best CV LogLoss.
    best: tuple[float, Any, dict[str, Any]] | None = None
    for penalty in es.CLASSIFIER_PENALTIES:
        pipeline = build_pipeline(
            feature_count, C=1.0, penalty=penalty, class_weight=class_weight
        )
        grid = {
            f"{step}__C": [float(C) for C in es.CLASSIFIER_C_GRID],
            f"{step}__penalty": [penalty],
        }
        if class_weight is not None:
            grid[f"{step}__class_weight"] = [class_weight]
        # sklearn >= 1.6: use the built-in string scorers (make_scorer's
        # `needs_proba` kwarg was removed in 1.9)
        scorer = {"log_loss": "neg_log_loss", "roc_auc": "roc_auc"}
        captured: list[Any] = []
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=grid,
            cv=GroupKFold(n_splits=es.N_CV_FOLDS),
            scoring=scorer,
            refit="log_loss",
            n_jobs=n_jobs,
            error_score="raise",
        )
        # Record warnings instead of blanket-suppressing them (convergence check).
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            search.fit(X_fit, y_fit, groups=groups_fit)
        require_classifier_convergence(
            search, captured,
            context=f"classifier search penalty={penalty} class_weight={class_weight}",
        )
        warning_messages = [
            f"{warning.category.__name__}: {str(warning.message)[:200]}"
            for warning in captured
        ]
        best_score = float(search.best_score_)
        if best is None or best_score > best[0]:
            best = (best_score, search, {"penalty": penalty})
    assert best is not None
    best_score, search, meta = best
    summary = {
        "best_cv_log_loss_neg": best_score,
        "best_cv_log_loss": -best_score,
        "best_params": {
            key: (value.item() if hasattr(value, "item") else value)
            for key, value in search.best_params_.items()
        },
        "penalty": meta["penalty"],
        "class_weight_mode": class_weight_mode,
        "n_candidates": len(search.cv_results_["params"]),
        "cv_strategy": f"GroupKFold({es.N_CV_FOLDS}) by group_id on train-fit",
        "converged": True,
        "warnings": warning_messages,
    }
    return search, summary


# ---------------------------------------------------------------------------
# Baselines and one calibrated experiment
# ---------------------------------------------------------------------------
def evaluate_baselines(
    frame: pd.DataFrame,
    feature_names: list[str],
    *,
    variant: str,
    filter_name: str,
) -> list[dict[str, Any]]:
    """DummyClassifier baselines + size-only classifier, evaluated on val."""
    train = frame[es.split_mask(frame, "train")]
    val = frame[es.split_mask(frame, "val")]
    X_val = es.feature_matrix(val, feature_names)
    y_val = val["has_ai"].to_numpy(dtype=int)
    runs: list[dict[str, Any]] = []
    for strategy in ("prior", "most_frequent", "stratified"):
        model = DummyClassifier(strategy=strategy, random_state=es.RANDOM_STATE)
        model.fit(train[feature_names].to_numpy(dtype=float), train["has_ai"].to_numpy(dtype=int))
        probability = np.full_like(y_val, float(model.predict_proba(X_val)[0, -1])) if strategy == "prior" else predict_positive(model, X_val)
        # most_frequent/stratified probabilities are degenerate but still valid
        # diagnostics; binary_metrics handles single-valued scores.
        metrics = es.binary_metrics(y_val, probability)
        summary = {
            "variant": variant,
            "filter": filter_name,
            "model": f"dummy_{strategy}",
            "split": "val",
            "n_train": int(len(train)),
            "n_val": int(len(val)),
            "roc_auc": metrics.get("roc_auc"),
            "pr_auc": metrics.get("pr_auc"),
            "brier": metrics.get("brier"),
            "log_loss": metrics.get("log_loss"),
            "ece": metrics.get("ece"),
            "pos_rate_val": metrics.get("prevalence"),
        }
        run_id = es.new_run_id("K1", variant, f"dummy-{strategy}")
        run_path = es.append_metrics(
            run_id=run_id,
            stage="classifier_baseline",
            summary=summary,
            payload={
                "config": {
                    "variant": variant,
                    "filter": filter_name,
                    "feature_schema": es.schema_metadata(),
                    "split_manifest": str(config.SPLIT_MANIFEST),
                },
                "metrics_val": metrics,
                "model_kind": f"dummy_{strategy}",
            },
        )
        runs.append({"run_id": run_id, "run_path": str(run_path), **summary})
    # size-only baseline: logistic regression on log1p(size_bytes) only
    train_size = np.log1p(train["size_bytes"].to_numpy(dtype=float)).reshape(-1, 1)
    val_size = np.log1p(val["size_bytes"].to_numpy(dtype=float)).reshape(-1, 1)
    size_model = LogisticRegression(max_iter=1000, random_state=es.RANDOM_STATE)
    size_model.fit(train_size, train["has_ai"].to_numpy(dtype=int))
    size_probability = np.clip(size_model.predict_proba(val_size)[:, -1], 0.0, 1.0)
    size_metrics = es.binary_metrics(y_val, size_probability)
    size_summary = {
        "variant": variant,
        "filter": filter_name,
        "model": "size_only_log1p_bytes",
        "split": "val",
        "roc_auc": size_metrics.get("roc_auc"),
        "pr_auc": size_metrics.get("pr_auc"),
        "brier": size_metrics.get("brier"),
        "log_loss": size_metrics.get("log_loss"),
        "ece": size_metrics.get("ece"),
        "pos_rate_val": size_metrics.get("prevalence"),
    }
    size_run_id = es.new_run_id("K1", variant, "size-only")
    size_run_path = es.append_metrics(
        run_id=size_run_id,
        stage="classifier_baseline",
        summary=size_summary,
        payload={
            "config": {"variant": variant, "filter": filter_name},
            "metrics_val": size_metrics,
            "model_kind": "size_only_log1p_bytes",
        },
    )
    runs.append({"run_id": size_run_id, "run_path": str(size_run_path), **size_summary})
    return runs


def evaluate_calibrated_model(
    model: Any,
    val: pd.DataFrame,
    feature_names: list[str],
    *,
    threshold_policy: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Predict on val and compute the full metric bundle with all diagnostics."""
    X_val = es.feature_matrix(val, feature_names)
    y_val = val["has_ai"].to_numpy(dtype=int)
    probability = predict_positive(model, X_val)
    metrics = es.binary_metrics(y_val, probability, threshold_policy=threshold_policy)
    threshold = float(metrics["threshold"])
    subgroup: dict[str, Any] = {}
    for name, mask in es.low_ratio_masks(val).items():
        subgroup[name] = es.binary_metrics(
            y_val[mask], probability[mask], threshold=threshold
        ) if mask.sum() else {"n": 0}
    size_labels = es.size_bucket_labels(val)
    subgroup["size"] = {
        label: es.binary_metrics(
            y_val[size_labels == label], probability[size_labels == label], threshold=threshold
        ) if (size_labels == label).sum() else {"n": 0}
        for label in ("small_le_30k", "medium_30_100k", "large_gt_100k")
    }
    # per-LLM (AI-variant rows only; human rows have no ModelId meaning)
    per_model: dict[str, Any] = {}
    for model_id in pd.unique(val["ModelId"].dropna()):
        mask = (val["ModelId"] == model_id).to_numpy()
        if mask.sum() == 0:
            continue
        per_model[str(model_id)] = es.binary_metrics(
            y_val[mask], probability[mask], threshold=threshold
        )
    subgroup["per_model"] = per_model
    subgroup["repo_holdout"] = es.repo_holdout_summary(
        y_val, probability, val["repo"].to_numpy()
    )
    metrics["subgroups"] = subgroup
    return probability, metrics


def _coefficients(base_estimator: Any) -> list[float] | None:
    try:
        step = classifier_step_name(base_estimator)
        classifier = base_estimator.named_steps[step]
    except (AttributeError, KeyError, RuntimeError):
        return None
    coef = getattr(classifier, "coef_", None)
    if coef is None:
        return None
    return [float(value) for value in np.ravel(coef)]


def _save_classifier_plots(
    run_id: str,
    y_val: np.ndarray,
    probability: np.ndarray,
    metrics: dict[str, Any],
    coefficients: list[dict[str, float]] | None,
    feature_names: list[str],
) -> list[str]:
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve, roc_curve

    plots: list[str] = []
    # ROC + PR
    if len(np.unique(y_val)) == 2:
        fpr, tpr, _ = roc_curve(y_val, probability)
        figure, axis = plt.subplots(figsize=(4.5, 4))
        axis.plot(fpr, tpr, label=f"AUC={metrics['roc_auc']:.3f}")
        axis.plot([0, 1], [0, 1], linestyle="--", color="grey")
        axis.set_xlabel("FPR")
        axis.set_ylabel("TPR")
        axis.set_title("ROC (val)")
        axis.legend(loc="lower right")
        plots.append(str(es.save_figure(figure, f"{run_id}-roc")))
        precision, recall, _ = precision_recall_curve(y_val, probability)
        figure, axis = plt.subplots(figsize=(4.5, 4))
        axis.plot(recall, precision, label=f"AP={metrics['pr_auc']:.3f}")
        axis.axhline(metrics["prevalence"], linestyle="--", color="grey",
                     label=f"prevalence={metrics['prevalence']:.3f}")
        axis.set_xlabel("Recall")
        axis.set_ylabel("Precision")
        axis.set_title("PR (val)")
        axis.legend(loc="upper right")
        plots.append(str(es.save_figure(figure, f"{run_id}-pr")))
    # reliability diagram
    reliability = metrics.get("reliability_bins") or []
    if reliability:
        figure, axis = plt.subplots(figsize=(4.5, 4))
        means = [row["mean_probability"] for row in reliability]
        positives = [row["positive_rate"] for row in reliability]
        weights = [row["weight"] for row in reliability]
        axis.plot([0, 1], [0, 1], linestyle="--", color="grey")
        axis.scatter(means, positives, s=[max(6.0, 120 * w) for w in weights])
        axis.set_xlabel("mean predicted probability")
        axis.set_ylabel("positive rate")
        axis.set_title(f"Reliability (ECE={metrics['ece']:.3f})")
        plots.append(str(es.save_figure(figure, f"{run_id}-reliability")))
    # probability distribution
    figure, axis = plt.subplots(figsize=(5, 3.5))
    axis.hist(probability, bins=30, alpha=0.8)
    axis.set_xlabel("p")
    axis.set_ylabel("count")
    axis.set_title("Predicted probability distribution (val)")
    plots.append(str(es.save_figure(figure, f"{run_id}-probability-hist")))
    # coefficients
    if coefficients is not None:
        names = list(feature_names)
        if len(names) != len(coefficients):
            return plots
        order = np.argsort(np.abs(coefficients))[::-1][:20]
        figure, axis = plt.subplots(figsize=(6, 5))
        axis.barh([names[i] for i in order][::-1], [coefficients[i] for i in order][::-1])
        axis.set_title("LogisticRegression coefficients (top 20 by |coef|)")
        figure.tight_layout()
        plots.append(str(es.save_figure(figure, f"{run_id}-coefficients")))
    return plots


# ---------------------------------------------------------------------------
# Main experiment flow
# ---------------------------------------------------------------------------
def run_experiments(args: argparse.Namespace) -> list[dict[str, Any]]:
    variants = ["v1", "v2_no_dup"] if args.variant == "both" else [args.variant]
    feature_sets = [name.strip() for name in args.feature_sets.split(",") if name.strip()]
    calibration_methods = [m.strip() for m in args.calibration_methods.split(",") if m.strip()]
    class_weight_modes = ["none", "balanced"]
    results: list[dict[str, Any]] = []
    for variant in variants:
        frame, available_features = es.load_experiment_frame(
            variant=variant,
            filter_name=args.filter,
            catalog=False,
        )
        print(
            f"[{variant}] loaded {len(frame)} rows, "
            f"split sizes={frame['split'].value_counts().to_dict()}",
            flush=True,
        )
        train = frame[es.split_mask(frame, "train")]
        val = frame[es.split_mask(frame, "val")]
        if train.empty or val.empty:
            raise RuntimeError("train or val split is empty; check split_v1.json")
        calibration_split = es.make_calibration_split(
            frame, fraction=args.calibration_fraction, random_state=es.RANDOM_STATE
        )
        X_fit = es.feature_matrix(frame.loc[calibration_split.fit_indices], available_features)
        y_fit = frame.loc[calibration_split.fit_indices, "has_ai"].to_numpy(dtype=int)
        X_cal = es.feature_matrix(
            frame.loc[calibration_split.calibration_indices], available_features
        )
        y_cal = frame.loc[calibration_split.calibration_indices, "has_ai"].to_numpy(dtype=int)
        print(
            f"[{variant}] calibration split: fit={len(X_fit)} rows / "
            f"{len(np.unique(calibration_split.fit_groups))} groups, "
            f"calibration={len(X_cal)} rows / "
            f"{len(np.unique(calibration_split.calibration_groups))} groups",
            flush=True,
        )
        results.extend(
            evaluate_baselines(frame, available_features, variant=variant, filter_name=args.filter)
        )
        for feature_set in feature_sets:
            feature_names = list(es.feature_set_names(feature_set))
            if feature_set == es.CATALOG_FEATURE_SET:
                raise ValueError(
                    "catalog_60 requires features_catalog.parquet; pass --catalog to load it "
                    "(not needed for the K2-K4 feature sets)"
                )
            missing = [name for name in feature_names if name not in frame.columns]
            if missing:
                raise RuntimeError(
                    f"feature set {feature_set} is missing columns: {missing[:5]}"
                )
            X_fit_set = X_fit[:, [available_features.index(name) for name in feature_names]]
            X_cal_set = X_cal[:, [available_features.index(name) for name in feature_names]]
            for class_weight_mode in class_weight_modes:
                search, cv_summary = run_grid_search(
                    X_fit_set,
                    y_fit,
                    calibration_split.fit_groups,
                    feature_count=len(feature_names),
                    class_weight_mode=class_weight_mode,
                    n_jobs=args.n_jobs,
                )
                base_estimator = search.best_estimator_
                for calibration_method in calibration_methods:
                    calibrated = fit_calibrator(
                        base_estimator, X_cal_set, y_cal, calibration_method
                    )
                    probability, metrics = evaluate_calibrated_model(
                        calibrated,
                        val,
                        feature_names,
                        threshold_policy=args.threshold_policy,
                    )
                    threshold = float(metrics["threshold"])
                    summary = {
                        "variant": variant,
                        "filter": args.filter,
                        "feature_set": feature_set,
                        "n_features": len(feature_names),
                        "model": "logistic_regression",
                        "class_weight_mode": class_weight_mode,
                        "calibration_method": calibration_method,
                        "split": "val",
                        "n_train": int(len(train)),
                        "n_fit": int(len(X_fit_set)),
                        "n_calibration": int(len(X_cal_set)),
                        "n_val": int(len(val)),
                        "threshold": threshold,
                        "roc_auc": metrics.get("roc_auc"),
                        "pr_auc": metrics.get("pr_auc"),
                        "pr_auc_baseline": metrics.get("pr_auc_baseline"),
                        "brier": metrics.get("brier"),
                        "log_loss": metrics.get("log_loss"),
                        "ece": metrics.get("ece"),
                        "calibration_slope": metrics.get("calibration_slope"),
                        "f1": metrics.get("f1"),
                        "macro_f1": metrics.get("macro_f1"),
                        "pos_rate_val": metrics.get("prevalence"),
                        "best_params": cv_summary["best_params"],
                    }
                    run_id = es.new_run_id(
                        "K2", variant, feature_set, class_weight_mode, calibration_method
                    )
                    model_path = es.RUNS_DIR / f"{run_id}.joblib"
                    model_path.parent.mkdir(parents=True, exist_ok=True)
                    import joblib

                    joblib.dump(
                        {
                            "model": calibrated,
                            "calibration_method": calibration_method,
                            "feature_names": feature_names,
                            "threshold": threshold,
                            "variant": variant,
                            "filter": args.filter,
                            "feature_set": feature_set,
                            "class_weight_mode": class_weight_mode,
                            "schema": es.schema_metadata(),
                        },
                        model_path,
                    )
                    plots = (
                        []
                        if args.no_plots
                        else _save_classifier_plots(
                            run_id,
                            val["has_ai"].to_numpy(dtype=int),
                            probability,
                            metrics,
                            _coefficients(base_estimator),
                            feature_names,
                        )
                    )
                    payload = {
                        "config": {
                            "variant": variant,
                            "filter": args.filter,
                            "feature_set": feature_set,
                            "feature_names": feature_names,
                            "n_features": len(feature_names),
                            "class_weight_mode": class_weight_mode,
                            "calibration_method": calibration_method,
                            "calibration_holdout_fraction": args.calibration_fraction,
                            "threshold_policy": args.threshold_policy,
                            "random_state": es.RANDOM_STATE,
                            "split_manifest": str(config.SPLIT_MANIFEST),
                            "schema": es.schema_metadata(),
                        },
                        "calibration_split": {
                            "fit_rows": int(len(X_fit_set)),
                            "calibration_rows": int(len(X_cal_set)),
                            "fit_groups": int(len(np.unique(calibration_split.fit_groups))),
                            "calibration_groups": int(
                                len(np.unique(calibration_split.calibration_groups))
                            ),
                        },
                        "cv": cv_summary,
                        "metrics_val": metrics,
                        "baselines": {
                            "prevalence_val": float(val["has_ai"].mean()),
                            "size_only_roc_auc": next(
                                (
                                    row["roc_auc"]
                                    for row in results
                                    if row.get("model") == "size_only_log1p_bytes"
                                    and row.get("variant") == variant
                                ),
                                None,
                            ),
                        },
                        "model_artifact": str(model_path),
                        "plots": plots,
                    }
                    run_path = es.append_metrics(
                        run_id=run_id,
                        stage="classifier",
                        summary=summary,
                        payload=payload,
                    )
                    result = {
                        "run_id": run_id,
                        "run_path": str(run_path),
                        "model_artifact": str(model_path),
                        **summary,
                    }
                    results.append(result)
                    print(
                        f"[{variant}/{feature_set}/{class_weight_mode}/{calibration_method}] "
                        f"val ROC-AUC={summary['roc_auc']} AP={summary['pr_auc']} "
                        f"Brier={summary['brier']} ECE={summary['ece']} run={run_id}",
                        flush=True,
                    )
    return results


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Series K: has_ai classifier experiments (validation only; test is not touched)."
    )
    parser.add_argument(
        "--variant",
        choices=("v1", "v2_no_dup", "both"),
        default="v2_no_dup",
        help="dataset variant; v2_no_dup is the agreed main variant",
    )
    parser.add_argument(
        "--feature-sets",
        default="v2_43",
        help="comma-separated subset of v1_37,semeval_3,v2_43 (default: v2_43)",
    )
    parser.add_argument(
        "--filter",
        choices=("none", "admissible_100k", "admissible_30k"),
        default="none",
        help="row filter using flags from prepare_dataset (default: none, matches split stats)",
    )
    parser.add_argument(
        "--calibration-methods",
        default="none,sigmoid,isotonic",
        help="comma-separated subset of none,sigmoid,isotonic",
    )
    parser.add_argument(
        "--calibration-fraction",
        type=float,
        default=es.CALIBRATION_HOLDOUT_FRACTION,
        help="fraction of training groups reserved for fitting calibrators",
    )
    parser.add_argument(
        "--threshold-policy",
        choices=es.THRESHOLD_POLICIES,
        default=es.DEFAULT_THRESHOLD_POLICY,
        help="diagnostic threshold policy chosen on val only",
    )
    parser.add_argument("--n-jobs", type=int, default=-1, help="GridSearchCV parallelism")
    parser.add_argument("--no-plots", action="store_true", help="skip matplotlib artifacts")
    parser.add_argument("--dry-run", action="store_true", help="validate configuration only")
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        es.require_data_files()
    except es.MissingDependencyError as exc:
        print(f"[train_classifier] BLOCKED: {exc}", file=sys.stderr)
        return 2
    if args.dry_run:
        print(
            f"config OK: variant={args.variant} feature_sets={args.feature_sets} "
            f"calibration={args.calibration_methods} filter={args.filter} "
            f"split_manifest={config.SPLIT_MANIFEST}"
        )
        return 0
    try:
        results = run_experiments(args)
    except es.MissingDependencyError as exc:
        print(f"[train_classifier] BLOCKED: {exc}", file=sys.stderr)
        return 2
    print(f"\n[train_classifier] completed {len(results)} runs")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
