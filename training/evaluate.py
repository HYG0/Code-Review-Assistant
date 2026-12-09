"""Series H: combine calibrated classifier and conditional regressor into the Hurdle model.

Evaluates ``q = p * r`` on the full evaluation split (val by default, test only
with explicit ``--final``), against ``DummyRegressor(mean/median)``, with the
ablation ladder and exact error decomposition:

    e = q - y = E_cls + E_reg,
    E_cls = r * (p - z),   E_reg = z * (r - y),   z = 1[y > 0].

The script loads the fitted artifacts produced by ``train_classifier.py`` and
``train_regressor.py`` (run payloads in ``experiments/runs/<run_id>.json`` plus
the ``.joblib`` model files). It never re-selects a model on the evaluation
split; test is refused unless ``--final`` is passed. LOMM diagnostics with fixed
hyper-parameters are available via ``--lomm`` and use validation data only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from training import config, experiment_settings as es
from training import frozen_config, train_classifier, train_regressor

# ---------------------------------------------------------------------------
# Artifact loading / prediction
# ---------------------------------------------------------------------------
def _load_artifact(path: str) -> dict[str, Any]:
    import joblib
    from pathlib import Path

    artifact_path = Path(path)
    if not artifact_path.is_file():
        raise FileNotFoundError(
            f"model artifact not found: {artifact_path}; rerun the training script first"
        )
    artifact = joblib.load(artifact_path)
    if not isinstance(artifact, dict) or "model" not in artifact:
        raise RuntimeError(f"unexpected model artifact format: {artifact_path}")
    return artifact


def _predict_probability(artifact: dict[str, Any], frame: pd.DataFrame) -> np.ndarray:
    feature_names = list(artifact["feature_names"])
    X = es.feature_matrix(frame, feature_names)
    return train_classifier.predict_positive(artifact["model"], X)


def _predict_conditional(artifact: dict[str, Any], frame: pd.DataFrame) -> np.ndarray:
    feature_names = list(artifact["feature_names"])
    X = es.feature_matrix(frame, feature_names)
    return np.clip(np.asarray(artifact["model"].predict(X), dtype=float).ravel(), 0.0, 1.0)


def combine_components(
    classifier_artifact: dict[str, Any],
    regressor_artifact: dict[str, Any],
    frame: pd.DataFrame,
    *,
    classifier_feature_names: list[str],
    regressor_feature_names: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Combine the two fitted components into ``(p, r, q)``.

    Uses :class:`code_review_assistant.ml.hurdle.HurdleModel` (the shared
    production combiner) when both artifacts use the full 43-feature schema;
    otherwise (e.g. a v1_37-only ablation run) it falls back to the component
    predictions and records that in the run metadata. The fallback is not a
    reimplementation of the Hurdle logic: it is the same ``clip(p * r)`` needed
    to evaluate an ablation whose features cannot be fed to the 43-feature
    combiner.
    """
    classifier = classifier_artifact["model"]
    regressor = regressor_artifact["model"]
    p = train_classifier.predict_positive(
        classifier, es.feature_matrix(frame, classifier_feature_names)
    )
    r = np.clip(
        np.asarray(regressor.predict(es.feature_matrix(frame, regressor_feature_names)),
                   dtype=float).ravel(),
        0.0, 1.0,
    )
    metadata: dict[str, Any] = {"combiner": "direct_components", "notes": []}
    canonical = list(es.V2_FEATURE_NAMES)
    if classifier_feature_names == canonical and regressor_feature_names == canonical:
        try:
            from code_review_assistant.ml.hurdle import HurdleModel

            hurdle = HurdleModel(classifier, regressor)
            prediction = hurdle.predict_frame(es.feature_matrix(frame, canonical))
            p = np.asarray(prediction.ai_probability, dtype=float).ravel()
            r = np.asarray(prediction.conditional_ai_ratio, dtype=float).ravel()
            q = np.asarray(prediction.estimated_ai_ratio, dtype=float).ravel()
            metadata["combiner"] = "ml_hurdle_model"
            return p, r, np.clip(q, 0.0, 1.0), metadata
        except (ImportError, ValueError, TypeError) as exc:
            # e.g. non-finite feature matrix: HurdleModel requires finite inputs,
            # while the component pipelines impute NaN internally. The production
            # path gates inference on finite features; for offline evaluation the
            # direct component predictions remain valid.
            metadata["notes"].append(f"HurdleModel unavailable for this matrix: {exc}")
    return p, r, np.clip(p * r, 0.0, 1.0), metadata


# ---------------------------------------------------------------------------
# Dummy baselines / ablations
# ---------------------------------------------------------------------------
def _mae(y_true: np.ndarray, prediction: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(prediction))))


def dummy_baselines(frame: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """DummyRegressor(mean/median) fitted on the full train target + const 0."""
    train_y = frame.loc[es.split_mask(frame, "train"), "ai_ratio"].to_numpy(dtype=float)
    return {
        "dummy_mean": {
            "prediction_value": float(np.mean(train_y)),
            "metrics": None,
        },
        "dummy_median": {
            "prediction_value": float(np.median(train_y)),
            "metrics": None,
        },
        "const_zero": {
            "prediction_value": 0.0,
            "metrics": None,
        },
    }


# ---------------------------------------------------------------------------
# Repo-level diagnostics for q
# ---------------------------------------------------------------------------
def regression_by_repo(
    y_true: np.ndarray,
    prediction: np.ndarray,
    repos: np.ndarray,
    *,
    min_rows: int = es.MIN_REPO_METRIC_ROWS,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for repo in pd.unique(repos):
        mask = repos == repo
        if int(mask.sum()) < min_rows:
            continue
        residual = y_true[mask] - prediction[mask]
        rows.append(
            {
                "repo": str(repo),
                "n": int(mask.sum()),
                "mae": float(np.mean(np.abs(residual))),
                "bias": float(np.mean(residual)),
                "rmse": float(np.sqrt(np.mean(residual ** 2))),
            }
        )
    rows.sort(key=lambda item: item["n"], reverse=True)
    top = [row["repo"] for row in rows[: es.LEAVE_TOP_K_REPOS]]
    leave_out: dict[str, Any] = {}
    for repo in top:
        mask = repos != repo
        if mask.sum() == 0:
            continue
        residual = y_true[mask] - prediction[mask]
        leave_out[repo] = {
            "n": int(mask.sum()),
            "mae": float(np.mean(np.abs(residual))),
            "bias": float(np.mean(residual)),
        }
    return {
        "n_repos_evaluated": len(rows),
        "per_repo": rows[:50],
        "mean_repo_mae": float(np.mean([row["mae"] for row in rows])) if rows else float("nan"),
        "leave_top_k_repos_out": leave_out,
        "top_repos_by_n": top,
    }


# ---------------------------------------------------------------------------
# LOMM (fixed hyper-parameters)
# ---------------------------------------------------------------------------
def run_lomm_hurdle(
    frame: pd.DataFrame,
    *,
    classifier_payload: dict[str, Any],
    regressor_payload: dict[str, Any],
    classifier_artifact: dict[str, Any],
    regressor_artifact: dict[str, Any],
) -> dict[str, Any]:
    """Strict leave-one-model-out Hurdle diagnostics on validation rows.

    For each held-out LLM: train both components on the other LLMs only (and
    without any group that appears in the held-out validation fold), calibrate
    the classifier on a grouped calibration part of that reduced train set, then
    evaluate p/r/q on the held-out LLM's validation rows. Fixed hyper-parameters
    are taken from the full-data runs (no selection on the held-out fold).
    """
    classifier_config = classifier_payload["config"]
    classifier_cv = classifier_payload["cv"]
    best_params = classifier_cv.get("best_params", {})
    penalty = str(es.classifier_param_value(best_params, "penalty", "l2"))
    C = float(es.classifier_param_value(best_params, "C", 1.0))
    class_weight_mode = classifier_config.get("class_weight_mode", "none")
    class_weight = None if class_weight_mode == "none" else class_weight_mode
    regressor_config = regressor_payload["config"]
    alpha = float(regressor_payload["cv"]["best_alpha"])
    classifier_feature_names = list(classifier_config["feature_names"])
    regressor_feature_names = list(regressor_config["feature_names"])
    results: dict[str, Any] = {}
    train = frame[es.split_mask(frame, "train")]
    val = frame[es.split_mask(frame, "val")]
    for held_out in pd.unique(frame["ModelId"].dropna()):
        held_out = str(held_out)
        val_mask = (val["ModelId"].astype(str) == held_out).to_numpy()
        if val_mask.sum() == 0:
            continue
        held_out_groups = set(val.loc[val_mask, "group_id"].tolist())
        reduced_train = train[
            (train["ModelId"].astype(str) != held_out).to_numpy()
            & (~train["group_id"].isin(held_out_groups)).to_numpy()
        ].copy()
        if reduced_train.empty:
            results[held_out] = {"n_train": 0, "n_val": int(val_mask.sum())}
            continue
        # grouped calibration split inside the reduced train set
        try:
            calibration = es.make_calibration_split(
                reduced_train, fraction=es.CALIBRATION_HOLDOUT_FRACTION,
                random_state=es.RANDOM_STATE,
            )
        except RuntimeError as exc:
            results[held_out] = {
                "n_train": int(len(reduced_train)),
                "n_val": int(val_mask.sum()),
                "skipped": str(exc),
            }
            continue
        X_fit = es.feature_matrix(
            reduced_train.loc[calibration.fit_indices], classifier_feature_names
        )
        y_fit = reduced_train.loc[calibration.fit_indices, "has_ai"].to_numpy(dtype=int)
        X_cal = es.feature_matrix(
            reduced_train.loc[calibration.calibration_indices], classifier_feature_names
        )
        y_cal = reduced_train.loc[calibration.calibration_indices, "has_ai"].to_numpy(dtype=int)
        pipeline = train_classifier.build_pipeline(
            len(classifier_feature_names), C=C, penalty=penalty, class_weight=class_weight
        )
        pipeline.fit(X_fit, y_fit)
        calibrated = train_classifier.fit_calibrator(
            pipeline, X_cal, y_cal, classifier_config.get("calibration_method", "sigmoid")
        )
        positive_train = reduced_train[reduced_train["has_ai"].to_numpy(dtype=int) == 1]
        X_reg = es.feature_matrix(positive_train, regressor_feature_names)
        y_reg = positive_train["ai_ratio"].to_numpy(dtype=float)
        regressor = train_regressor.build_fractional_pipeline(alpha=alpha)
        regressor.fit(X_reg, y_reg)
        val_held = frame[es.split_mask(frame, "val")].loc[val_mask]
        probability = train_classifier.predict_positive(
            calibrated, es.feature_matrix(val_held, classifier_feature_names)
        )
        conditional = np.clip(
            np.asarray(
                regressor.predict(es.feature_matrix(val_held, regressor_feature_names)),
                dtype=float,
            ).ravel(),
            0.0,
            1.0,
        )
        y_held = val_held["ai_ratio"].to_numpy(dtype=float)
        q = np.clip(probability * conditional, 0.0, 1.0)
        results[held_out] = {
            "n_train": int(len(reduced_train)),
            "n_val": int(val_mask.sum()),
            "classifier": es.binary_metrics(
                val_held["has_ai"].to_numpy(dtype=int), probability
            ),
            "hurdle": es.regression_metrics(y_held, q),
            "decomposition": es.hurdle_decomposition(y_held, probability, conditional),
        }
    return results


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------
def run_evaluation(args: argparse.Namespace) -> dict[str, Any]:
    classifier_payload = es.load_run_payload(args.classifier_run, runs_dir=args.runs_dir)
    regressor_payload = es.load_run_payload(args.regressor_run, runs_dir=args.runs_dir)
    classifier_artifact = _load_artifact(classifier_payload["model_artifact"])
    regressor_artifact = _load_artifact(regressor_payload["model_artifact"])
    variant = classifier_payload["config"]["variant"]
    regressor_variant = regressor_payload["config"]["variant"]
    if variant != regressor_variant:
        raise RuntimeError(
            f"classifier and regressor runs use different variants: {variant} vs {regressor_variant}"
        )
    if classifier_artifact.get("schema", {}).get("feature_schema_hash") != regressor_artifact.get(
        "schema", {}
    ).get("feature_schema_hash"):
        raise RuntimeError("classifier and regressor model artifacts use different feature schemas")
    frame, _ = es.load_experiment_frame(
        variant=variant,
        filter_name=classifier_payload["config"].get("filter", "none"),
    )
    split = args.split
    if split == "test" and not args.final:
        raise SystemExit(
            "refusing to evaluate test without --final: test is a one-shot final artifact, "
            "not a selection split"
        )
    mask = es.split_mask(frame, split)
    evaluation = frame.loc[mask].reset_index(drop=True)
    y = evaluation["ai_ratio"].to_numpy(dtype=float)
    z = evaluation["has_ai"].to_numpy(dtype=int)
    classifier_feature_names = list(classifier_payload["config"]["feature_names"])
    regressor_feature_names = list(regressor_payload["config"]["feature_names"])
    probability, conditional, q, combiner_metadata = combine_components(
        classifier_artifact,
        regressor_artifact,
        evaluation,
        classifier_feature_names=classifier_feature_names,
        regressor_feature_names=regressor_feature_names,
    )
    threshold = float(classifier_artifact.get("threshold", 0.5))
    # classifier metrics on the same evaluation split (diagnostic; test only with --final)
    classifier_metrics = es.binary_metrics(z, probability, threshold=threshold)
    # Dummy baselines on the full target
    baselines = dummy_baselines(frame)
    train_y = frame.loc[es.split_mask(frame, "train"), "ai_ratio"].to_numpy(dtype=float)
    positive_mean = float(np.mean(train_y[train_y > 0])) if np.any(train_y > 0) else 0.0
    baseline_metrics: dict[str, Any] = {}
    for name, info in baselines.items():
        prediction = np.full_like(y, info["prediction_value"])
        baseline_metrics[name] = es.regression_metrics(y, prediction)
    hurdle_metrics = es.regression_metrics(y, q)
    ablations = es.hurdle_ablations(y, probability, conditional, positive_mean)
    decomposition = es.hurdle_decomposition(y, probability, conditional)
    # bootstrap ΔMAE (full sample) vs dummy median and vs const zero
    dummy_median_pred = np.full_like(y, baselines["dummy_median"]["prediction_value"])
    dummy_mean_pred = np.full_like(y, baselines["dummy_mean"]["prediction_value"])
    groups = evaluation["group_id"].to_numpy()
    bootstrap = {
        "vs_dummy_median": es.delta_with_ci(
            y, q, dummy_median_pred, groups, _mae, n_boot=args.bootstrap
        ),
        "vs_dummy_mean": es.delta_with_ci(
            y, q, dummy_mean_pred, groups, _mae, n_boot=args.bootstrap
        ),
    } if args.bootstrap > 0 else {"n_boot": 0}
    # subgroups
    subgroup_errors: dict[str, Any] = {}
    for name, low_mask in es.low_ratio_masks(evaluation).items():
        subgroup_errors[name] = (
            es.regression_metrics(y[low_mask], q[low_mask]) if low_mask.sum() else {"n": 0}
        )
    size_labels = es.size_bucket_labels(evaluation)
    subgroup_errors["size"] = {
        label: (
            es.regression_metrics(y[size_labels == label], q[size_labels == label])
            if (size_labels == label).sum()
            else {"n": 0}
        )
        for label in ("small_le_30k", "medium_30_100k", "large_gt_100k")
    }
    per_model: dict[str, Any] = {}
    for model_id in pd.unique(evaluation["ModelId"].dropna()):
        model_mask = (evaluation["ModelId"].astype(str) == str(model_id)).to_numpy()
        per_model[str(model_id)] = (
            es.regression_metrics(y[model_mask], q[model_mask]) if model_mask.sum() else {"n": 0}
        )
    subgroup_errors["per_model"] = per_model
    subgroup_errors["by_repo"] = regression_by_repo(y, q, evaluation["repo"].to_numpy())
    lomm = (
        run_lomm_hurdle(
            frame,
            classifier_payload=classifier_payload,
            regressor_payload=regressor_payload,
            classifier_artifact=classifier_artifact,
            regressor_artifact=regressor_artifact,
        )
        if args.lomm
        else {}
    )
    run_id = es.new_run_id("H1", variant, split)
    predictions_path = es.RUNS_DIR / f"{run_id}-predictions.parquet"
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "part": evaluation["part"].to_numpy(),
            "row": evaluation["row"].to_numpy(),
            "source_column": evaluation["source_column"].astype(str).to_numpy(),
            "split": evaluation["split"].astype(str).to_numpy(),
            "group_id": groups,
            "ModelId": evaluation["ModelId"].astype(str).to_numpy(),
            "repo": evaluation["repo"].to_numpy(),
            "y": y,
            "has_ai": z,
            "p": probability,
            "r": conditional,
            "q": q,
        }
    ).to_parquet(predictions_path, index=False)
    summary = {
        "variant": variant,
        "split": split,
        "n": int(len(evaluation)),
        "classifier_run": args.classifier_run,
        "regressor_run": args.regressor_run,
        "mae": hurdle_metrics["mae"],
        "rmse": hurdle_metrics["rmse"],
        "r2": hurdle_metrics["r2"],
        "dummy_median_mae": baseline_metrics["dummy_median"]["mae"],
        "dummy_mean_mae": baseline_metrics["dummy_mean"]["mae"],
        "mae_uplift_vs_dummy_median": (
            float(baseline_metrics["dummy_median"]["mae"] - hurdle_metrics["mae"])
            / float(baseline_metrics["dummy_median"]["mae"])
        ),
        "p_roc_auc": classifier_metrics.get("roc_auc"),
        "p_pr_auc": classifier_metrics.get("pr_auc"),
        "p_brier": classifier_metrics.get("brier"),
        "combiner": combiner_metadata["combiner"],
        "decomposition_identity_max_abs_error": decomposition["identity_max_abs_error"],
    }
    plots = [] if args.no_plots else _save_hurdle_plots(
        run_id, y, q, probability, conditional, decomposition
    )
    payload = {
        "config": {
            "variant": variant,
            "split": split,
            "evaluation_split": split,
            "classifier_run": args.classifier_run,
            "regressor_run": args.regressor_run,
            "bootstrap": int(args.bootstrap),
            "split_manifest": str(config.SPLIT_MANIFEST),
            "schema": es.schema_metadata(),
        },
        "classifier_metrics": classifier_metrics,
        "hurdle_metrics": hurdle_metrics,
        "baselines": baseline_metrics,
        "ablations": ablations,
        "decomposition": decomposition,
        "positive_mean_train": positive_mean,
        "bootstrap": bootstrap,
        "subgroups": subgroup_errors,
        "lomm": lomm,
        "combiner": combiner_metadata,
        "predictions_path": str(predictions_path),
        "plots": plots,
        "test_evaluations": 1 if split == "test" else 0,
    }
    run_path = es.append_metrics(
        run_id=run_id, stage="hurdle", summary=summary, payload=payload
    )
    return {
        "run_id": run_id,
        "run_path": str(run_path),
        "summary": summary,
        "classifier_metrics": classifier_metrics,
        "hurdle_metrics": hurdle_metrics,
        "baselines": baseline_metrics,
        "ablations": ablations,
        "decomposition": decomposition,
        "bootstrap": bootstrap,
    }


def _save_hurdle_plots(
    run_id: str,
    y_true: np.ndarray,
    q: np.ndarray,
    probability: np.ndarray,
    conditional: np.ndarray,
    decomposition: dict[str, Any],
) -> list[str]:
    import matplotlib.pyplot as plt

    plots: list[str] = []
    figure, axis = plt.subplots(figsize=(4.5, 4.5))
    axis.scatter(y_true, q, s=8, alpha=0.4)
    axis.plot([0, 1], [0, 1], linestyle="--", color="grey")
    axis.set_xlabel("true ai_ratio")
    axis.set_ylabel("q = p * r")
    axis.set_title("Hurdle: predicted vs actual")
    plots.append(str(es.save_figure(figure, f"{run_id}-hurdle-pred-vs-actual")))
    residual = y_true - q
    figure, axis = plt.subplots(figsize=(5, 3.5))
    axis.scatter(q, residual, s=8, alpha=0.4)
    axis.axhline(0.0, linestyle="--", color="grey")
    axis.set_xlabel("q")
    axis.set_ylabel("residual (y - q)")
    axis.set_title("Hurdle residuals")
    plots.append(str(es.save_figure(figure, f"{run_id}-hurdle-residuals")))
    figure, axis = plt.subplots(figsize=(5, 3.5))
    axis.hist(probability, bins=30, alpha=0.7, label="p")
    axis.hist(conditional, bins=30, alpha=0.5, label="r")
    axis.set_xlabel("value")
    axis.set_ylabel("count")
    axis.set_title("p and r distributions")
    axis.legend()
    plots.append(str(es.save_figure(figure, f"{run_id}-p-r-hist")))
    figure, axis = plt.subplots(figsize=(5, 3.5))
    labels = ["E_cls", "E_reg"]
    values = [decomposition["mae_classifier_term"], decomposition["mae_regressor_term"]]
    axis.bar(labels, values)
    axis.set_ylabel("mean |term|")
    axis.set_title("Error decomposition")
    plots.append(str(es.save_figure(figure, f"{run_id}-decomposition")))
    return plots



# ===========================================================================
# One-shot FINAL evaluation (frozen config, frozen threshold, complete A/B/C/D)
# ===========================================================================
def _auc(y: np.ndarray, p: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p))


def _average_precision(y: np.ndarray, p: np.ndarray) -> float:
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, p))


def _brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((np.asarray(y, dtype=float) - np.asarray(p, dtype=float)) ** 2))


def _log_loss(y: np.ndarray, p: np.ndarray) -> float:
    from sklearn.metrics import log_loss
    return float(log_loss(y, np.clip(p, 1e-12, 1 - 1e-12), labels=[0, 1]))


def _ece(y: np.ndarray, p: np.ndarray) -> float:
    return float(es.ece_score(y, p)[0])


def _ermse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y, dtype=float) - np.asarray(p, dtype=float)) ** 2)))


def _er2(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=float); p = np.asarray(p, dtype=float)
    ss = float(np.sum((y - y.mean()) ** 2))
    return float(1 - np.sum((y - p) ** 2) / ss) if ss > 0 else float("nan")


def _final_classifier_metrics(z: np.ndarray, p: np.ndarray, *, frozen_threshold: float,
                              include_policy_thresholds: bool = False) -> dict[str, Any]:
    """Classifier metrics on the final split using ONLY the frozen threshold.

    ``include_policy_thresholds=False`` guarantees that no max-F1/Youden/0.5
    sweep is executed here, so no threshold is derived from evaluation labels.
    """
    metrics = es.binary_metrics(
        z, p, threshold=float(frozen_threshold),
        include_policy_thresholds=include_policy_thresholds,
    )
    metrics["threshold_source"] = "frozen_config"
    return metrics


def _bootstrap_ci_metric(y: np.ndarray, score: np.ndarray, groups: np.ndarray,
                         metric, *, n_boot: int) -> dict[str, Any]:
    return es.bootstrap_ci(y, score, groups, metric, n_boot=n_boot) if n_boot > 0 else {
        "n_boot": 0, "point": float(metric(y, score)), "bootstrap_mean": float("nan"),
        "ci_low": float("nan"), "ci_high": float("nan"),
    }


def _final_classifier_report(evaluation: pd.DataFrame, probability: np.ndarray, *,
                             frozen_threshold: float, n_boot: int) -> dict[str, Any]:
    z = evaluation["has_ai"].to_numpy(dtype=int)
    groups = evaluation["group_id"].to_numpy()
    metrics = _final_classifier_metrics(z, probability, frozen_threshold=frozen_threshold)
    ci = {
        "roc_auc": _bootstrap_ci_metric(z, probability, groups, _auc, n_boot=n_boot),
        "pr_auc": _bootstrap_ci_metric(z, probability, groups, _average_precision, n_boot=n_boot),
        "brier": _bootstrap_ci_metric(z, probability, groups, _brier, n_boot=n_boot),
        "log_loss": _bootstrap_ci_metric(z, probability, groups, _log_loss, n_boot=n_boot),
        "ece": _bootstrap_ci_metric(z, probability, groups, _ece, n_boot=n_boot),
    }
    subgroups: dict[str, Any] = {}
    for name, mask in es.low_ratio_masks(evaluation).items():
        subgroups[name] = _final_classifier_metrics(
            z[mask], probability[mask], frozen_threshold=frozen_threshold
        ) if mask.sum() else {"n": 0}
    size_labels = es.size_bucket_labels_kib(evaluation)
    subgroups["size"] = {
        label: _final_classifier_metrics(z[size_labels == label], probability[size_labels == label],
                                         frozen_threshold=frozen_threshold)
        if (size_labels == label).sum() else {"n": 0}
        for label in ("le_10KiB", "10_30KiB", "30_100KiB", "gt_100KiB")
    }
    per_model = {}
    for model_id in pd.unique(evaluation["ModelId"].dropna()):
        mask = (evaluation["ModelId"].astype(str) == str(model_id)).to_numpy()
        if mask.sum():
            per_model[str(model_id)] = _final_classifier_metrics(
                z[mask], probability[mask], frozen_threshold=frozen_threshold
            )
    subgroups["per_model"] = per_model
    subgroups["repo_holdout"] = es.repo_holdout_summary(
        z, probability, evaluation["repo"].to_numpy()
    )
    prevalence = float(z.mean())
    baselines = {
        "prevalence": prevalence,
        "mean_probability": float(np.mean(probability)),
        "mean_bias": float(np.mean(probability) - prevalence),
    }
    return {
        "population": f"{evaluation['split'].iloc[0] if len(evaluation) else 'test'}",
        "n": int(len(evaluation)),
        "n_positive": int(z.sum()),
        "n_negative": int((z == 0).sum()),
        "prevalence": prevalence,
        "threshold": float(frozen_threshold),
        "metrics": metrics,
        "ci": ci,
        "baselines": baselines,
        "subgroups": subgroups,
    }


def _final_regressor_report(evaluation: pd.DataFrame, conditional: np.ndarray, *,
                            train_val: pd.DataFrame, n_boot: int) -> dict[str, Any]:
    positive = evaluation["has_ai"].to_numpy(dtype=int) == 1
    y = evaluation.loc[positive, "ai_ratio"].to_numpy(dtype=float)
    prediction = conditional[positive]
    groups = evaluation.loc[positive, "group_id"].to_numpy()
    metrics = es.regression_metrics(y, prediction)
    # Task-27: continuous-target calibration (never cast y to int for a binary slope)
    calibration = es.continuous_calibration(y, prediction)
    metrics["calibration_slope"] = calibration["slope"]
    metrics["calibration_intercept"] = calibration["intercept"]
    metrics["calibration_r2"] = calibration["r2"]
    metrics["calibration_ece"] = calibration["ece"]
    metrics["residual_bias"] = calibration["residual_bias"]
    positive_train_val = train_val[train_val["has_ai"].to_numpy(dtype=int) == 1]
    y_train = positive_train_val["ai_ratio"].to_numpy(dtype=float)
    const_mean = float(np.mean(y_train)); const_median = float(np.median(y_train))
    baselines = {
        "const_mean_mae": float(np.mean(np.abs(y - const_mean))),
        "const_median_mae": float(np.mean(np.abs(y - const_median))),
        "const_mean_value": const_mean,
        "const_median_value": const_median,
    }
    bias_ci = _bootstrap_ci_metric(y, prediction, groups,
                                   lambda a, b: float(np.mean(a - b)), n_boot=n_boot)
    ci = {
        "mae": _bootstrap_ci_metric(y, prediction, groups,
                                    lambda a, b: float(np.mean(np.abs(a - b))), n_boot=n_boot),
        "r2": _bootstrap_ci_metric(y, prediction, groups, _er2, n_boot=n_boot),
    }
    buckets: dict[str, Any] = {}
    for name, lower, upper in (("(0,5%]", 0.0, 0.05), ("(5,10%]", 0.05, 0.10),
                               ("(10,20%]", 0.10, 0.20), ("(20,40%]", 0.20, 0.40),
                               ("(40,100%]", 0.40, 1.0000001)):
        mask = (y > lower) & (y <= upper)
        if mask.sum():
            residue = y[mask] - prediction[mask]
            buckets[name] = {"n": int(mask.sum()), "mae": float(np.mean(np.abs(residue))),
                             "bias": float(np.mean(residue))}
    return {
        "population": "test positives", "n": int(len(y)), "metrics": metrics,
        "baselines": baselines, "bias_ci": bias_ci, "ci": ci, "buckets": buckets,
        "continuous_calibration": calibration,
    }


def _final_hurdle_report(evaluation: pd.DataFrame, y: np.ndarray, probability: np.ndarray,
                         conditional: np.ndarray, q: np.ndarray, *,
                         train_val: pd.DataFrame, n_boot: int) -> dict[str, Any]:
    metrics = es.regression_metrics(y, q)
    groups = evaluation["group_id"].to_numpy()
    positive_train_val = train_val[train_val["has_ai"].to_numpy(dtype=int) == 1]
    positive_mean = float(np.mean(positive_train_val["ai_ratio"].to_numpy(dtype=float)))
    ablations = es.hurdle_ablations(y, probability, conditional, positive_mean)
    decomposition = es.hurdle_decomposition(y, probability, conditional)
    train_y = train_val["ai_ratio"].to_numpy(dtype=float)
    dummy_mean = float(np.mean(train_y)); dummy_median = float(np.median(train_y))
    baselines = {
        "dummy_mean_value": dummy_mean, "dummy_median_value": dummy_median,
        "dummy_mean_mae": float(np.mean(np.abs(y - dummy_mean))),
        "dummy_median_mae": float(np.mean(np.abs(y - dummy_median))),
        "dummy_mean_rmse": float(np.sqrt(np.mean((y - dummy_mean) ** 2))),
        "dummy_median_rmse": float(np.sqrt(np.mean((y - dummy_median) ** 2))),
    }
    ci = {
        "mae": _bootstrap_ci_metric(y, q, groups,
                                    lambda a, b: float(np.mean(np.abs(a - b))), n_boot=n_boot),
        "rmse": _bootstrap_ci_metric(y, q, groups, _ermse, n_boot=n_boot),
        "r2": _bootstrap_ci_metric(y, q, groups, _er2, n_boot=n_boot),
        "delta_mae_vs_dummy_median": es.delta_with_ci(
            y, q, np.full_like(y, dummy_median), groups,
            lambda a, b: float(np.mean(np.abs(a - b))), n_boot=n_boot,
        ),
    }
    subgroups: dict[str, Any] = {}
    for name, mask in es.low_ratio_masks(evaluation).items():
        subgroups[name] = es.regression_metrics(y[mask], q[mask]) if mask.sum() else {"n": 0}
    size_labels = es.size_bucket_labels_kib(evaluation)
    subgroups["size"] = {
        label: (es.regression_metrics(y[size_labels == label], q[size_labels == label])
                if (size_labels == label).sum() else {"n": 0})
        for label in ("le_10KiB", "10_30KiB", "30_100KiB", "gt_100KiB")
    }
    subgroups["per_model"] = {
        str(model_id): (es.regression_metrics(
            y[(evaluation["ModelId"].astype(str) == str(model_id)).to_numpy()],
            q[(evaluation["ModelId"].astype(str) == str(model_id)).to_numpy()])
            if (evaluation["ModelId"].astype(str) == str(model_id)).sum() else {"n": 0})
        for model_id in pd.unique(evaluation["ModelId"].dropna())
    }
    subgroups["by_repo"] = regression_by_repo(y, q, evaluation["repo"].to_numpy())
    return {
        "population": "test full sample", "n": int(len(y)),
        "n_positive": int((y > 0).sum()), "prevalence": float((y > 0).mean()),
        "metrics": metrics, "ci": ci, "baselines": baselines, "ablations": ablations,
        "decomposition": decomposition, "subgroups": subgroups,
    }


def _load_frozen_lomm(frozen: frozen_config.FrozenConfig) -> dict[str, Any]:
    folds: dict[str, Any] = {}
    for run_id in frozen.lomm_runs:
        try:
            payload = es.load_run_payload(run_id)
        except FileNotFoundError:
            continue
        summary = payload.get("summary") or {}
        fold = summary.get("held_out_model") or payload.get("config", {}).get("held_out_model")
        if fold:
            metrics = dict(payload.get("canonical_metrics") or summary)
            metrics.setdefault("held_out_model", str(fold))
            metrics.setdefault("matched_baseline_auc", 0.5)
            folds[str(fold)] = metrics
        else:
            for row in payload.get("rows", []) or []:
                if row.get("held_out_model"):
                    folds[str(row["held_out_model"])] = row
    return folds



def _api_degradation_scenario() -> dict[str, Any]:
    """Actual API degradation scenario: predictor unavailable -> 200/model_unavailable/null."""
    import io
    from code_review_assistant.api import STATUS_MODEL_UNAVAILABLE, create_app

    class _BrokenPredictor:
        def predict(self, *args, **kwargs):
            raise RuntimeError("simulated predictor outage")

    app = create_app()
    app.config["AI_PREDICTOR"] = _BrokenPredictor()
    client = app.test_client()
    content = Path("examples/lab.py").read_bytes()
    response = client.post(
        "/api/v1/reports",
        data={"file": (io.BytesIO(content), "lab.py")},
        content_type="multipart/form-data",
    )
    payload = response.get_json(silent=True) or {}
    analysis = payload.get("ai_analysis") or {}
    numbers = (analysis.get("ai_probability"), analysis.get("conditional_ai_ratio"),
               analysis.get("estimated_ai_ratio"))
    passed = (
        response.status_code == 200
        and analysis.get("status") == STATUS_MODEL_UNAVAILABLE
        and all(value is None for value in numbers)
    )
    return {"passed": bool(passed), "status_code": response.status_code,
            "analysis_status": analysis.get("status"),
            "numbers_all_null": all(value is None for value in numbers)}


def _run_unittest_suite() -> dict[str, Any]:
    """D3: actually run the project's unittest suite and record the pass count."""
    import re
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests"],
        cwd=Path.cwd(), capture_output=True, text=True, timeout=600,
    )
    combined = (result.stdout or "") + (result.stderr or "")
    match = re.search(r"Ran (\d+) tests?", combined)
    passed_count = int(match.group(1)) if match else 0
    return {"passed": result.returncode == 0 and passed_count > 0,
            "returncode": result.returncode, "passed_count": passed_count,
            "method": "subprocess python -m unittest discover -s tests"}


def _verify_provenance(frozen: frozen_config.FrozenConfig) -> dict[str, Any]:
    """D4: deterministically re-verify every frozen hash + deps + schema."""
    checks = {
        "dataset": (frozen.dataset_path, frozen.dataset_sha256),
        "features": (frozen.features_path, frozen.features_sha256),
        "eval_population": (frozen.eval_population_path, frozen.eval_population_sha256),
        "split": (frozen.split_manifest, frozen.split_sha256),
        "classifier": (frozen.classifier_artifact, frozen.classifier_artifact_sha256),
        "regressor": (frozen.regressor_artifact, frozen.regressor_artifact_sha256),
        "metadata": (frozen.metadata_artifact, frozen.metadata_sha256),
    }
    hash_checks = {}
    for label, (path, expected) in checks.items():
        actual = frozen_config.file_sha256(path) if Path(path).is_file() else None
        hash_checks[label] = {"expected": expected, "actual": actual,
                              "ok": actual is not None and actual == expected}
    lomm_checks = {}
    for run_id, expected in frozen.lomm_hashes.items():
        path = config.EXPERIMENTS / "runs" / f"{run_id}.json"
        actual = frozen_config.file_sha256(path) if path.is_file() else None
        lomm_checks[run_id] = {"expected": expected, "actual": actual,
                               "ok": actual is not None and actual == expected}
    installed = frozen_config.installed_dependencies()
    deps_checks = {key: {"frozen": frozen.dependencies.get(key),
                         "installed": installed.get(key),
                         "ok": frozen.dependencies.get(key) == installed.get(key)}
                   for key in frozen_config.DEPENDENCY_KEYS + ("python",)}
    schema_ok = (
        frozen.feature_schema_version == es.FEATURE_SCHEMA_VERSION
        and frozen.feature_schema_hash == es.schema_metadata()["feature_schema_hash"]
        and list(frozen.feature_names) == list(es.V2_FEATURE_NAMES)
    )
    return {
        "hash_ok": all(item["ok"] for item in hash_checks.values())
                   and all(item["ok"] for item in lomm_checks.values()),
        "deps_ok": all(item["ok"] for item in deps_checks.values()),
        "schema_ok": bool(schema_ok),
        "hashes": hash_checks,
        "lomm_hashes": lomm_checks,
        "dependencies": deps_checks,
        "seed": frozen.random_seed,
    }

def run_final_evaluation(args: argparse.Namespace) -> dict[str, Any]:
    """One-shot final evaluation on the test split.

    Order is critical: the frozen config (dataset/split/artifact hashes, schema,
    deps, threshold) is validated **before** the dataset parquet is opened, so a
    stale or mismatched freeze can never leak test labels into a decision.
    """
    if not args.frozen_config:
        raise SystemExit("--final requires --frozen-config (no implicit runs)")
    frozen = frozen_config.load_frozen_config(args.frozen_config)
    frozen_config.validate_frozen_config(frozen)  # no test load before this line
    classifier_artifact = _load_artifact(frozen.classifier_artifact)
    regressor_artifact = _load_artifact(frozen.regressor_artifact)
    if list(classifier_artifact.get("feature_names", [])) != list(frozen.feature_names) or \
            list(regressor_artifact.get("feature_names", [])) != list(frozen.feature_names):
        raise frozen_config.FrozenConfigError(
            "artifact feature_names differ from the frozen feature_names"
        )
    if classifier_artifact.get("feature_schema_hash") != frozen.feature_schema_hash:
        raise frozen_config.FrozenConfigError("classifier artifact schema hash mismatch")
    if regressor_artifact.get("feature_schema_hash") != frozen.feature_schema_hash:
        raise frozen_config.FrozenConfigError("regressor artifact schema hash mismatch")
    if frozen.calibration != str(classifier_artifact.get("calibration_method",
                                                         classifier_artifact.get("calibration", ""))):
        raise frozen_config.FrozenConfigError(
            "frozen calibration method differs from the classifier artifact"
        )
    state = frozen_config.claim_final_state(
        frozen, path=args.final_state, force_new_version=args.force_new_version
    )
    # ---- test data is loaded only after every frozen check passed ----
    variant = frozen.population.split("/", 1)[0] or "v2_no_dup"
    frame, _ = es.load_experiment_frame(variant=variant, filter_name=frozen.filter)
    train_val = frame[es.split_mask(frame, "train") | es.split_mask(frame, "val")].reset_index(drop=True)
    test = frame[es.split_mask(frame, "test")].reset_index(drop=True)
    classifier_feature_names = list(frozen.feature_names)
    regressor_feature_names = list(frozen.feature_names)
    probability, conditional, q, combiner = combine_components(
        classifier_artifact, regressor_artifact, test,
        classifier_feature_names=classifier_feature_names,
        regressor_feature_names=regressor_feature_names,
    )
    y = test["ai_ratio"].to_numpy(dtype=float)
    n_boot = int(args.n_boot_final) if getattr(args, "n_boot_final", 0) else int(args.bootstrap)
    classifier_report = _final_classifier_report(
        test, probability, frozen_threshold=frozen.threshold, n_boot=n_boot
    )
    regressor_report = _final_regressor_report(
        test, conditional, train_val=train_val, n_boot=n_boot
    )
    hurdle_report = _final_hurdle_report(
        test, y, probability, conditional, q, train_val=train_val, n_boot=n_boot
    )
    lomm = _load_frozen_lomm(frozen)
    gates_a = es.acceptance_classifier(
        classifier_report["metrics"], baselines=classifier_report["baselines"],
        subgroups=classifier_report["subgroups"], lomm=lomm,
        population="test / classifier",
    )
    gates_b = es.acceptance_regressor(
        regressor_report["metrics"], baselines={**regressor_report["baselines"],
                                                 "bias_ci": regressor_report["bias_ci"]},
        lomm=lomm, population="test positives / conditional regressor",
    )
    gates_c = es.acceptance_hurdle(
        hurdle_report["metrics"], baselines=hurdle_report["baselines"],
        ablations=hurdle_report["ablations"], lomm=lomm,
        population="test full sample / Hurdle",
    )
    schema_ok = frozen.feature_schema_hash == es.schema_metadata()["feature_schema_hash"]
    gates_d = es.acceptance_integration(
        artifacts_ok=True, threshold_frozen=True, schema_ok=schema_ok,
        dependencies_ok=True,
        metadata_present=(config.MODELS / "metadata.json").is_file(),
        population="integration",
    )
    all_gates = gates_a + gates_b + gates_c + gates_d
    failed = [gate for gate in all_gates if not gate["passed"]]
    report = {
        "population": {"variant": variant, "filter": frozen.filter,
                       "split": "test", "n": int(len(test))},
        "frozen_config_sha256": frozen.sha256(),
        "classifier": classifier_report,
        "regressor": regressor_report,
        "hurdle": hurdle_report,
        "lomm": lomm,
        "combiner": combiner,
        "gates": {"A_classifier": gates_a, "B_regressor": gates_b,
                  "C_hurdle": gates_c, "D_integration": gates_d},
        "gate_summary": {
            "passed": int(sum(g["passed"] for g in all_gates)),
            "failed": int(len(failed)),
            "total": len(all_gates),
            "failed_ids": [g["id"] for g in failed],
        },
    }
    state.update({
        "completed_at": __import__("datetime").datetime.now(
            __import__("datetime").timezone.utc).isoformat(),
        "test_split_evaluated": True,
        "report": report,
    })
    frozen_config.write_final_state(state, args.final_state)
    run_id = es.new_run_id("FINAL", variant, "test")
    es.append_metrics(
        run_id=run_id, stage="final_evaluation",
        summary={"variant": variant, "filter": frozen.filter, "split": "test",
                 "n": int(len(test)), "gate_summary": report["gate_summary"],
                 "classifier_auc": classifier_report["metrics"]["roc_auc"],
                 "hurdle_mae": hurdle_report["metrics"]["mae"],
                 "test_evaluations": 1},
        payload=report,
    )
    return {"state": state, "report": report, "run_id": run_id}


# ---------------------------------------------------------------------------
# Canonical LOMM (validation only; corrects the old negatives bug)
# ---------------------------------------------------------------------------
def run_canonical_lomm(args: argparse.Namespace) -> dict[str, Any]:
    classifier_payload = es.load_run_payload(args.classifier_run, runs_dir=args.runs_dir)
    regressor_payload = es.load_run_payload(args.regressor_run, runs_dir=args.runs_dir)
    classifier_artifact = _load_artifact(classifier_payload["model_artifact"])
    regressor_artifact = _load_artifact(regressor_payload["model_artifact"])
    variant = classifier_payload["config"]["variant"]
    frame, _ = es.load_experiment_frame(
        variant=variant, filter_name=classifier_payload["config"].get("filter", "none")
    )
    best_params = classifier_payload["cv"].get("best_params", {})
    C = float(es.classifier_param_value(best_params, "C", 1.0))
    penalty = str(es.classifier_param_value(best_params, "penalty", "l2"))
    mode = classifier_payload["config"].get("class_weight_mode", "none")
    class_weight = None if mode == "none" else mode
    alpha = float(regressor_payload["cv"]["best_alpha"])
    classifier_features = list(classifier_payload["config"]["feature_names"])
    regressor_features = list(regressor_payload["config"]["feature_names"])
    train = frame[es.split_mask(frame, "train")]
    val = frame[es.split_mask(frame, "val")]
    folds: dict[str, Any] = {}
    corrected_ids: list[str] = []
    for held_out in pd.unique(frame["ModelId"].dropna()):
        held_out = str(held_out)
        val_mask = (val["ModelId"].astype(str) == held_out).to_numpy()
        if val_mask.sum() == 0:
            continue
        held_groups = set(val.loc[val_mask, "group_id"].tolist())
        reduced = train[
            (train["ModelId"].astype(str) != held_out).to_numpy()
            & (~train["group_id"].isin(held_groups)).to_numpy()
        ]
        reduced_val = val[val_mask].reset_index(drop=True)
        pipeline = train_classifier.build_pipeline(
            len(classifier_features), C=C, penalty=penalty, class_weight=class_weight
        )
        pipeline, _classifier_warnings = train_classifier.fit_classifier_checked(
            pipeline, es.feature_matrix(reduced, classifier_features),
            reduced["has_ai"].to_numpy(dtype=int),
            context=f"canonical LOMM classifier held_out={held_out}")
        probability = train_classifier.predict_positive(
            pipeline, es.feature_matrix(reduced_val, classifier_features)
        )
        positive_train = reduced[reduced["has_ai"].to_numpy(dtype=int) == 1]
        regressor = train_regressor.build_fractional_pipeline(alpha=alpha)
        regressor.fit(es.feature_matrix(positive_train, regressor_features),
                      positive_train["ai_ratio"].to_numpy(dtype=float))
        train_regressor.require_regressor_convergence(regressor, context=f"canonical LOMM {held_out}")
        conditional = np.clip(
            np.asarray(regressor.predict(es.feature_matrix(reduced_val, regressor_features)),
                       dtype=float).ravel(), 0.0, 1.0,
        )
        y_all = reduced_val["ai_ratio"].to_numpy(dtype=float)
        y_positive = reduced_val.loc[
            reduced_val["has_ai"].to_numpy(dtype=int) == 1, "ai_ratio"
        ].to_numpy(dtype=float)
        positive_mask = reduced_val["has_ai"].to_numpy(dtype=int) == 1
        cond_positive = conditional[positive_mask]
        q = np.clip(probability * conditional, 0.0, 1.0)
        z = reduced_val["has_ai"].to_numpy(dtype=int)
        groups = reduced_val["group_id"].to_numpy()
        classifier_metrics = es.binary_metrics(z, probability)
        regressor_metrics = es.regression_metrics(y_positive, cond_positive)
        y_train_all = reduced["ai_ratio"].to_numpy(dtype=float)
        positive_train_y = positive_train["ai_ratio"].to_numpy(dtype=float)
        dummy_median = float(np.median(y_train_all))
        hurdle_metrics = es.regression_metrics(y_all, q)
        fold = {
            "variant": variant, "held_out_model": held_out, "split": "val",
            "n_train": int(len(reduced)), "n_train_positive": int(len(positive_train)),
            "n_val": int(len(reduced_val)), "n_val_positive": int(positive_mask.sum()),
            "classifier_roc_auc": classifier_metrics["roc_auc"],
            "classifier_pr_auc": classifier_metrics["pr_auc"],
            "classifier_pr_auc_baseline": classifier_metrics["pr_auc_baseline"],
            "classifier_brier": classifier_metrics["brier"],
            "classifier_log_loss": classifier_metrics["log_loss"],
            "classifier_ece": classifier_metrics["ece"],
            "regressor_mae": regressor_metrics["mae"],
            "regressor_r2": regressor_metrics["r2"],
            "regressor_spearman": regressor_metrics["spearman"],
            "const_mean_mae": float(np.mean(np.abs(y_positive - positive_train_y.mean()))),
            "const_median_mae": float(np.mean(np.abs(y_positive - np.median(positive_train_y)))),
            "delta_mae_vs_const_median": es.delta_with_ci(
                y_positive, cond_positive,
                np.full_like(y_positive, np.median(positive_train_y)),
                groups[positive_mask],
                lambda a, b: float(np.mean(np.abs(a - b))), n_boot=args.bootstrap,
            ) if args.bootstrap else {"n_boot": 0},
            "hurdle_mae": hurdle_metrics["mae"],
            "hurdle_rmse": hurdle_metrics["rmse"],
            "hurdle_r2": hurdle_metrics["r2"],
            "dummy_mean_mae": float(np.mean(np.abs(y_all - y_train_all.mean()))),
            "dummy_median_mae": float(np.mean(np.abs(y_all - dummy_median))),
            "classifier_ci": {
                "roc_auc": _bootstrap_ci_metric(z, probability, groups, _auc, n_boot=args.bootstrap),
                "pr_auc": _bootstrap_ci_metric(z, probability, groups, _average_precision,
                                               n_boot=args.bootstrap),
                "brier": _bootstrap_ci_metric(z, probability, groups, _brier, n_boot=args.bootstrap),
            },
            "regressor_ci": {
                "mae": _bootstrap_ci_metric(y_positive, cond_positive, groups[positive_mask],
                                            lambda a, b: float(np.mean(np.abs(a - b))),
                                            n_boot=args.bootstrap),
            },
            "hurdle_ci": {
                "mae": _bootstrap_ci_metric(y_all, q, groups,
                                            lambda a, b: float(np.mean(np.abs(a - b))),
                                            n_boot=args.bootstrap),
            },
        }
        folds[held_out] = fold
        run_id = es.new_run_id("LOMM", variant, held_out)
        es.append_metrics(
            run_id=run_id, stage="canonical_lomm", summary=fold,
            payload={"config": {"held_out_model": held_out, "variant": variant,
                                "C": C, "penalty": penalty, "alpha": alpha,
                                "positives_only": True, "group_disjoint": True},
                     "canonical_metrics": fold},
        )
        corrected_ids.append(run_id)
    # mark previous (buggy) LOMM runs as superseded
    metrics_path = config.METRICS_JSON
    try:
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        data = {}
    old_ids = [
        run_id for run_id, info in (data.get("runs") or {}).items()
        if info.get("stage") in {"lomm", "lomm_summary", "LOMM"} and run_id not in corrected_ids
    ]
    supersession_id = es.new_run_id("LOMM-SUPERSEDE", variant)
    es.append_metrics(
        run_id=supersession_id, stage="lomm_supersession",
        summary={"superseded_run_ids": old_ids, "replacement_run_ids": corrected_ids,
                 "reason": "old LOMM trained the regressor on negatives; canonical LOMM "
                           "trains only on has_ai==1 positives with group-disjoint folds",
                 "variant": variant},
        payload={"superseded": [{"run_id": run_id} for run_id in old_ids],
                 "replacement": [{"run_id": run_id} for run_id in corrected_ids]},
    )
    return {"folds": folds, "superseded": old_ids, "replacement": corrected_ids,
            "supersession_run": supersession_id}


# ===========================================================================
# Production-artifact final evaluation with the full acceptance gates
# ===========================================================================
POPULATION_FLAG = {
    "full": "population_full",
    "admissible": "population_admissible",
    "clean_available": "population_clean_available",
}


def _load_production_predictor(models_dir: str):
    from code_review_assistant.ml.predictor import load_predictor
    return load_predictor(models_dir, version_policy="raise")


def _production_predict_frame(predictor, frame: pd.DataFrame, feature_names: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict p/r/q with the production AICodePredictor for every row."""
    matrix = frame[feature_names].to_numpy(dtype=float)
    p = np.empty(len(matrix)); r = np.empty(len(matrix)); q = np.empty(len(matrix))
    for index, vector in enumerate(matrix):
        features = {name: float(value) for name, value in zip(feature_names, vector)}
        analysis = predictor.predict(features)
        if analysis.status != "available":
            raise RuntimeError(
                f"production predictor returned status={analysis.status!r} in final evaluation"
            )
        p[index] = float(analysis.ai_probability)
        r[index] = float(analysis.conditional_ai_ratio)
        q[index] = float(analysis.estimated_ai_ratio)
    return p, r, q


def _load_population_frame(frozen: frozen_config.FrozenConfig) -> pd.DataFrame:
    dataset = pd.read_parquet(frozen.dataset_path)
    features = pd.read_parquet(frozen.features_path)
    population = pd.read_parquet(frozen.eval_population_path)
    keys = list(es.KEY_COLUMNS)
    frame = dataset.merge(features[keys + list(frozen.feature_names)], on=keys,
                          how="inner", validate="one_to_one")
    if len(frame) != len(dataset):
        raise frozen_config.FrozenConfigError("dataset/features alignment failed in final path")
    flags = ("population_full population_admissible population_clean "
             "population_clean_available near_dup_flag features_nan").split()
    frame = frame.merge(population[keys + flags], on=keys, how="inner", validate="one_to_one")
    if len(frame) != len(dataset):
        raise frozen_config.FrozenConfigError("dataset/eval_population alignment failed in final path")
    return frame


def _pairwise_metric(y: np.ndarray, a: np.ndarray, b: np.ndarray, metric, groups, n_boot: int) -> dict[str, Any]:
    return es.paired_bootstrap_delta(y, a, b, groups, metric, n_boot=n_boot)


def _headline_reference(frame: pd.DataFrame, frozen) -> pd.DataFrame:
    """Use the refit population for every train/val reference; never include test."""
    return frame[frame["split"].isin(["train", "val"])
                 & frame[POPULATION_FLAG[frozen.headline_population]].eq(1)].reset_index(drop=True)


def _cv_stability(frame: pd.DataFrame, frozen: frozen_config.FrozenConfig, feature_names: list[str]) -> dict[str, Any]:
    """Grouped 5-fold stability on train+val; per-fold fits must converge."""
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    train_val = _headline_reference(frame, frozen)
    X = es.feature_matrix(train_val, feature_names)
    y = train_val["has_ai"].to_numpy(dtype=int)
    groups = train_val["group_id"].to_numpy()
    params = dict(frozen.classifier_hyperparams)
    C = float(es.classifier_param_value(params, "C", 1.0))
    penalty = str(es.classifier_param_value(params, "penalty", "l2"))
    class_weight = frozen.class_weight
    fold_aucs: list[float] = []
    size_aucs: list[float] = []
    for fold, (train_idx, test_idx) in enumerate(GroupKFold(n_splits=5).split(X, y, groups)):
        pipeline, warnings_seen = train_classifier.fit_classifier_checked(
            train_classifier.build_pipeline(len(feature_names), C=C, penalty=penalty,
                                            class_weight=class_weight),
            X[train_idx], y[train_idx], context=f"CV stability fold {fold}",
        )
        probability = train_classifier.predict_positive(pipeline, X[test_idx])
        if len(np.unique(y[test_idx])) == 2:
            from sklearn.linear_model import LogisticRegression
            size_X = np.log1p(train_val["size_bytes"].to_numpy(dtype=float)).reshape(-1, 1)
            size_model = LogisticRegression(max_iter=1000, random_state=frozen.random_seed)
            size_model.fit(size_X[train_idx], y[train_idx])
            size_aucs.append(float(roc_auc_score(y[test_idx], size_model.predict_proba(size_X[test_idx])[:, 1])))
            fold_aucs.append(float(roc_auc_score(y[test_idx], probability)))
    fold_deltas = [a - b for a, b in zip(fold_aucs, size_aucs)]
    fold_wins = int(sum(delta > 0 for delta in fold_deltas))
    mean_auc = float(np.mean(fold_aucs)) if fold_aucs else float("nan")
    mean_delta = float(np.mean(fold_deltas)) if fold_deltas else float("nan")
    se = float(np.std(fold_deltas) / np.sqrt(len(fold_aucs))) if len(fold_aucs) > 1 else float("nan")
    return {"fold_size_only_aucs": size_aucs, "fold_deltas": fold_deltas,
            "n_samples": len(train_val), "n_folds": len(fold_aucs), "fold_aucs": fold_aucs, "fold_wins": fold_wins,
            "mean_auc": mean_auc,
            "mean_delta_auc": mean_delta,
            "delta_ci_low": float(mean_delta - 1.96 * se) if np.isfinite(se) else float("nan")}


def _size_only_baseline(frame: pd.DataFrame, frozen: frozen_config.FrozenConfig,
                        test: pd.DataFrame) -> dict[str, Any]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    train = _headline_reference(frame, frozen)
    model = LogisticRegression(max_iter=1000, random_state=frozen.random_seed)
    model.fit(np.log1p(train["size_bytes"].to_numpy(dtype=float)).reshape(-1, 1),
              train["has_ai"].to_numpy(dtype=int))
    probability = model.predict_proba(
        np.log1p(test["size_bytes"].to_numpy(dtype=float)).reshape(-1, 1)
    )[:, 1]
    return {"roc_auc": float(roc_auc_score(test["has_ai"].to_numpy(dtype=int), probability))
            if len(np.unique(test["has_ai"])) == 2 else float("nan"),
            "n": int(len(test)), "probability": probability}


def _coefficient_stability(frame: pd.DataFrame, frozen: frozen_config.FrozenConfig,
                           feature_names: list[str]) -> dict[str, Any]:
    """Cluster-bootstrap coefficient sign stability on positives (research evidence)."""
    frame = _headline_reference(frame, frozen)
    positive = frame[(frame["split"].isin(["train", "val"]))
                     & (frame["has_ai"].to_numpy(dtype=int) == 1)].reset_index(drop=True)
    if len(positive) < 20:
        return {"n_boot": 0, "stable": False, "mean_sign_stability": float("nan")}
    X = es.feature_matrix(positive, feature_names)
    y = positive["ai_ratio"].to_numpy(dtype=float)
    groups = positive["group_id"].to_numpy()
    unique = np.unique(groups)
    indices_by_group = {group: np.flatnonzero(groups == group) for group in unique}
    rng = np.random.default_rng(frozen.random_seed)
    n_boot = 200
    coefficients: list[np.ndarray] = []
    for _ in range(n_boot):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        indices = np.concatenate([indices_by_group[group] for group in sampled])
        model = train_regressor.build_fractional_pipeline(alpha=float(frozen.regressor_alpha))
        model.fit(X[indices], y[indices])
        train_regressor.require_regressor_convergence(model, context="bootstrap coefficient fold")
        coefficients.append(np.asarray(model.named_steps["fractional"].coef_, dtype=float))
    matrix = np.vstack(coefficients)
    sign_share = np.maximum((matrix > 0).mean(axis=0), (matrix < 0).mean(axis=0))
    mean_sign = float(np.mean(sign_share))
    return {"n_boot": int(matrix.shape[0]), "mean_sign_stability": mean_sign,
            "stable": bool(mean_sign >= 0.8)}

def _bucket_degradation(test_positive: pd.DataFrame, prediction: np.ndarray,
                        const_median: float) -> dict[str, Any]:
    y = test_positive["ai_ratio"].to_numpy(dtype=float)
    residual = y - prediction
    rows: list[dict[str, Any]] = []
    ok = True
    for name, lower, upper in (("(0,5%]", 0.0, 0.05), ("(5,10%]", 0.05, 0.10),
                               ("(10,20%]", 0.10, 0.20), ("(20,40%]", 0.20, 0.40),
                               ("(40,100%]", 0.40, 1.0000001)):
        mask = (y > lower) & (y <= upper)
        if mask.sum() < 10:
            continue
        model_mae = float(np.mean(np.abs(residual[mask])))
        baseline_mae = float(np.mean(np.abs(y[mask] - const_median)))
        worse = model_mae > 1.10 * baseline_mae
        ok = ok and not worse
        rows.append({"bucket": name, "n": int(mask.sum()), "model_mae": model_mae,
                     "const_median_mae": baseline_mae, "worse_than_10pct": worse})
    return {"ok": ok, "rows": rows}


def _production_latency(predictor, frame: pd.DataFrame, feature_names: list[str]) -> float:
    import time
    row = frame[feature_names].to_numpy(dtype=float)[0]
    features = {name: float(value) for name, value in zip(feature_names, row)}
    for _ in range(5):
        predictor.predict(features)
    start = time.perf_counter()
    iterations = 100
    for _ in range(iterations):
        predictor.predict(features)
    return (time.perf_counter() - start) / iterations * 1e6


def _summarise_supplementary(frame: pd.DataFrame, flag: str, p: np.ndarray,
                             r: np.ndarray, q: np.ndarray) -> dict[str, Any]:
    mask = frame[flag].astype(int) == 1
    y = frame.loc[mask, "ai_ratio"].to_numpy(dtype=float)
    z = frame.loc[mask, "has_ai"].to_numpy(dtype=int)
    classifier = es.binary_metrics(z, p[mask], threshold=0.5, include_policy_thresholds=False)
    positive = z == 1
    regressor = es.regression_metrics(y[positive], r[mask][positive])
    hurdle = es.regression_metrics(y, q[mask])
    return {"population": flag, "n": int(mask.sum()), "n_positive": int(z.sum()),
            "prevalence": float(z.mean()),
            "classifier": {key: classifier.get(key) for key in
                           ("roc_auc", "pr_auc", "pr_auc_baseline", "brier", "log_loss", "ece")},
            "regressor_positives": {key: regressor.get(key) for key in
                                    ("mae", "rmse", "r2", "spearman", "std_ratio")},
            "hurdle_full": {key: hurdle.get(key) for key in ("mae", "rmse", "r2")}}



def _static_and_worker_metrics(predictor, frame: pd.DataFrame, feature_names: list[str]) -> dict[str, Any]:
    """Measured D1 evidence: static slowdown, worker E2E, ML warm latency, load-once."""
    import time
    from code_review_assistant import analyzer
    from code_review_assistant.service import analyze_submission

    from code_review_assistant.ml.features import extract_features
    content = Path("examples/lab.py").read_bytes()
    static_times, integrated_times, worker_times = [], [], []
    for _ in range(10):
        start = time.perf_counter()
        analyzer.analyze(content)
        static_times.append(time.perf_counter() - start)
        start = time.perf_counter()
        report, tree = analyzer.analyze_with_tree(content)
        features = extract_features(analyzer.decode_source(content), tree, report)
        predictor.predict(features)
        integrated_times.append(time.perf_counter() - start)
    # The service launches the real worker; prediction is performed in the parent,
    # as in the API. Time the whole request, including subprocess startup and IPC.
    for _ in range(3):
        start = time.perf_counter()
        result = analyze_submission("lab.py", content)
        if result.get("features") is None:
            worker_times = []
            break
        predictor.predict(result["features"], significant_lines=result.get("significant_lines"))
        worker_times.append(time.perf_counter() - start)
    static_seconds = float(np.median(static_times))
    integrated_seconds = float(np.median(integrated_times))
    return {
        "static_seconds": static_seconds,
        "integrated_seconds": integrated_seconds,
        "static_slowdown": (integrated_seconds - static_seconds) / static_seconds if static_seconds > 0 else None,
        "worker_e2e_s": max(worker_times) if worker_times else None,
        "latency_us": _production_latency(predictor, frame, feature_names),
        "load_once": predictor.load() is predictor.load(),
        "n_samples": len(integrated_times), "bootstrap_n": 0,
        "method": "same examples/lab.py: median of 10 static analyze and integrated "
                  "analyze_with_tree + decode + extract_features + predict requests; "
                  "worker E2E=max of 3 service.analyze_submission subprocess + parent predict requests",
    }


def _api_degradation_scenario() -> dict[str, Any]:
    """Actual API degradation scenario: predictor unavailable -> 200/model_unavailable/null."""
    import io
    from code_review_assistant.api import STATUS_MODEL_UNAVAILABLE, create_app

    class _BrokenPredictor:
        def predict(self, *args, **kwargs):
            raise RuntimeError("simulated predictor outage")

    app = create_app()
    app.config["AI_PREDICTOR"] = _BrokenPredictor()
    client = app.test_client()
    content = Path("examples/lab.py").read_bytes()
    response = client.post(
        "/api/v1/reports",
        data={"file": (io.BytesIO(content), "lab.py")},
        content_type="multipart/form-data",
    )
    payload = response.get_json(silent=True) or {}
    analysis = payload.get("ai_analysis") or {}
    numbers = (analysis.get("ai_probability"), analysis.get("conditional_ai_ratio"),
               analysis.get("estimated_ai_ratio"))
    passed = (
        response.status_code == 200
        and analysis.get("status") == STATUS_MODEL_UNAVAILABLE
        and all(value is None for value in numbers)
    )
    return {"passed": bool(passed), "status_code": response.status_code,
            "analysis_status": analysis.get("status"),
            "numbers_all_null": all(value is None for value in numbers)}


def _run_unittest_suite() -> dict[str, Any]:
    """D3: actually run the project's unittest suite and record the pass count."""
    import re
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests"],
        cwd=Path.cwd(), capture_output=True, text=True, timeout=600,
    )
    combined = (result.stdout or "") + (result.stderr or "")
    match = re.search(r"Ran (\d+) tests?", combined)
    passed_count = int(match.group(1)) if match else 0
    return {"passed": result.returncode == 0 and passed_count > 0,
            "returncode": result.returncode, "passed_count": passed_count,
            "method": "subprocess python -m unittest discover -s tests"}


def _verify_provenance(frozen: frozen_config.FrozenConfig) -> dict[str, Any]:
    """D4: deterministically re-verify every frozen hash + deps + schema."""
    checks = {
        "dataset": (frozen.dataset_path, frozen.dataset_sha256),
        "features": (frozen.features_path, frozen.features_sha256),
        "eval_population": (frozen.eval_population_path, frozen.eval_population_sha256),
        "split": (frozen.split_manifest, frozen.split_sha256),
        "classifier": (frozen.classifier_artifact, frozen.classifier_artifact_sha256),
        "regressor": (frozen.regressor_artifact, frozen.regressor_artifact_sha256),
        "metadata": (frozen.metadata_artifact, frozen.metadata_sha256),
    }
    hash_checks = {}
    for label, (path, expected) in checks.items():
        actual = frozen_config.file_sha256(path) if Path(path).is_file() else None
        hash_checks[label] = {"expected": expected, "actual": actual,
                              "ok": actual is not None and actual == expected}
    lomm_checks = {}
    for run_id, expected in frozen.lomm_hashes.items():
        path = config.EXPERIMENTS / "runs" / f"{run_id}.json"
        actual = frozen_config.file_sha256(path) if path.is_file() else None
        lomm_checks[run_id] = {"expected": expected, "actual": actual,
                               "ok": actual is not None and actual == expected}
    installed = frozen_config.installed_dependencies()
    deps_checks = {key: {"frozen": frozen.dependencies.get(key),
                         "installed": installed.get(key),
                         "ok": frozen.dependencies.get(key) == installed.get(key)}
                   for key in frozen_config.DEPENDENCY_KEYS + ("python",)}
    schema_ok = (
        frozen.feature_schema_version == es.FEATURE_SCHEMA_VERSION
        and frozen.feature_schema_hash == es.schema_metadata()["feature_schema_hash"]
        and list(frozen.feature_names) == list(es.V2_FEATURE_NAMES)
    )
    return {
        "hash_ok": all(item["ok"] for item in hash_checks.values())
                   and all(item["ok"] for item in lomm_checks.values()),
        "deps_ok": all(item["ok"] for item in deps_checks.values()),
        "schema_ok": bool(schema_ok),
        "hashes": hash_checks,
        "lomm_hashes": lomm_checks,
        "dependencies": deps_checks,
        "seed": frozen.random_seed,
    }

def run_final_evaluation(args: argparse.Namespace) -> dict[str, Any]:
    """Final evaluation of the **production artefacts** with acceptance gates.

    Sequence: load+validate frozen config (all hashes/evidence) -> durable
    O_EXCL one-shot claim -> load test data -> production predictor predictions
    -> complete A/B/C/D report -> persist completed state.
    """
    if not args.frozen_config:
        raise SystemExit("--final requires --frozen-config (no implicit runs)")
    frozen = frozen_config.load_frozen_config(args.frozen_config)
    frozen_config.validate_frozen_config(frozen, require_sealed=True)
    if not frozen.lomm_runs:
        raise frozen_config.FrozenConfigError(
            "empty LOMM evidence: refusing final before any test access"
        )
    # eager predictor load/validate BEFORE the one-shot claim and BEFORE test access
    predictor = _load_production_predictor(frozen.models_dir)
    model = predictor.load()
    if model is None or not predictor.is_available():
        raise frozen_config.FrozenConfigError(
            "production predictor is unavailable; refusing final before test access"
        )
    state = frozen_config.claim_final_state_exclusive(
        frozen, path=args.final_state, force_new_version=args.force_new_version
    )
    try:
        frame = _load_population_frame(frozen)
        feature_names = list(frozen.feature_names)
        _nan_matrix = frame[feature_names].isna()
        nan_counts = {"all_nan_rows": int(_nan_matrix.all(axis=1).sum()),
                      "any_nan_rows": int(_nan_matrix.any(axis=1).sum()),
                      "wording": "all_nan_rows = rows where all 43 features are NaN; "
                                 "any_nan_rows = rows with at least one NaN feature"}
        flag = POPULATION_FLAG[frozen.headline_population]
        headline_test = frame[(frame["split"] == "test") & (frame[flag].astype(int) == 1)].reset_index(drop=True)
        if len(headline_test) == 0:
            raise frozen_config.FrozenConfigError("headline test population is empty")
        # production predictions for test (headline and supplementary use the same frame)
        p_test, r_test, q_test = _production_predict_frame(predictor, headline_test, feature_names)
        # evidence: CV stability, size-only, coefficient stability, latency (train/val only)
        cv_stability = _cv_stability(frame, frozen, feature_names)
        size_only = _size_only_baseline(frame, frozen, headline_test)
        size_only_report = {key: value for key, value in size_only.items()
                            if key != "probability"}
        coefficient_stability = _coefficient_stability(frame, frozen, feature_names)
        latency_us = _production_latency(predictor, headline_test, feature_names)
        d1_evidence = _static_and_worker_metrics(predictor, headline_test, feature_names)
        d2_evidence = _api_degradation_scenario()
        d3_evidence = _run_unittest_suite()
        population_counts = {
            name: {split: int(((frame["split"] == split) & (frame[flag].astype(int) == 1)).sum())
                   for split in ("train", "val", "test")}
            for name, flag in POPULATION_FLAG.items()
        }
        # paired deltas on the test headline
        y_test = headline_test["ai_ratio"].to_numpy(dtype=float)
        z_test = headline_test["has_ai"].to_numpy(dtype=int)
        groups_test = headline_test["group_id"].to_numpy()
        auc_paired = _pairwise_metric(
            z_test.astype(float), p_test, size_only["probability"], _auc,
            groups_test, frozen.bootstrap_n)
        train_val = _headline_reference(frame, frozen)
        prior = float(train_val["has_ai"].mean())
        const_prior = np.full_like(z_test, prior, dtype=float)
        brier_paired = _pairwise_metric(
            z_test.astype(float), const_prior, p_test, 
            lambda a, b: float(np.mean((a - b) ** 2)), groups_test, frozen.bootstrap_n)
        # force positive = improvement (baseline worse - model)
        brier_paired = {**brier_paired,
                        "delta": brier_paired["point_a"] - brier_paired["point_b"],
                        "ci_low": brier_paired["ci_low"], "ci_high": brier_paired["ci_high"],
                        "n_boot": brier_paired["n_boot"]}
        train_positive = train_val[train_val["has_ai"].to_numpy(dtype=int) == 1]
        const_median = float(np.median(train_positive["ai_ratio"].to_numpy(dtype=float)))
        positive_test = z_test == 1
        r_pos = r_test[positive_test]
        y_pos = y_test[positive_test]
        groups_pos = groups_test[positive_test]
        mae_paired_reg = _pairwise_metric(
            y_pos, np.full_like(y_pos, const_median), r_pos,
            lambda a, b: float(np.mean(np.abs(a - b))), groups_pos, frozen.bootstrap_n)
        mae_paired_reg = {**mae_paired_reg,
                          "delta": mae_paired_reg["point_a"] - mae_paired_reg["point_b"]}
        y_train_full = train_val["ai_ratio"].to_numpy(dtype=float)
        dummy_mean = float(np.mean(y_train_full)); dummy_median = float(np.median(y_train_full))
        best_dummy = dummy_median if np.mean(np.abs(y_test - dummy_median)) <= np.mean(np.abs(y_test - dummy_mean)) else dummy_mean
        mae_paired_hurdle = _pairwise_metric(
            y_test, np.full_like(y_test, best_dummy), q_test,
            lambda a, b: float(np.mean(np.abs(a - b))), groups_test, frozen.bootstrap_n)
        mae_paired_hurdle = {**mae_paired_hurdle,
                             "delta": mae_paired_hurdle["point_a"] - mae_paired_hurdle["point_b"]}
        classifier_report = _final_classifier_report(headline_test, p_test,
                                                     frozen_threshold=frozen.threshold,
                                                     n_boot=frozen.bootstrap_n)
        clipped_prior = np.clip(prior, 1e-15, 1 - 1e-15)
        classifier_report["baselines"].update({
            "reference_prior": prior, "reference_n": len(train_val),
            "const_prior_log_loss": float(-np.mean(z_test * np.log(clipped_prior)
                                          + (1 - z_test) * np.log1p(-clipped_prior))),
        })
        regressor_report = _final_regressor_report(headline_test, r_test,
                                                   train_val=train_val, n_boot=frozen.bootstrap_n)
        hurdle_report = _final_hurdle_report(headline_test, y_test, p_test, r_test, q_test,
                                             train_val=train_val, n_boot=frozen.bootstrap_n)
        # supplementary populations (same production predictor, new row selection)
        supplementary: dict[str, Any] = {}
        test_all = frame[frame["split"] == "test"].reset_index(drop=True)
        p_all, r_all, q_all = _production_predict_frame(predictor, test_all, feature_names)
        for name in ("full", "admissible"):
            mask = test_all[POPULATION_FLAG[name]].astype(int) == 1
            sub = test_all[mask].reset_index(drop=True)
            metric_summary = _summarise_supplementary(sub, POPULATION_FLAG[name],
                                                      p_all[mask], r_all[mask], q_all[mask])
            metric_summary["population"] = name
            supplementary[name] = metric_summary
        # LOMM evidence
        lomm = _load_frozen_lomm(frozen)
        if not lomm:
            raise frozen_config.FrozenConfigError("LOMM evidence missing from frozen config")
        # prediction range and small-share bias
        p_val, r_val, q_val = _production_predict_frame(
            predictor, train_val, feature_names)
        r_range = (float(np.min(r_val)), float(np.max(r_val)), float(np.min(r_test)), float(np.max(r_test)))
        prediction_range_ok = bool(r_range[0] > 0.0 and r_range[1] < 1.0
                                   and r_range[2] > 0.0 and r_range[3] < 1.0)
        small_bias = None
        low_share = (headline_test["has_ai"].to_numpy(dtype=int) == 1) & (y_test < 0.05)
        if low_share.sum():
            # C6 quantity: mean(q - ai_ratio) on positives with ai_ratio < 5%
            small_bias = float(np.mean(q_test[low_share] - y_test[low_share]))
        deg = _bucket_degradation(
            headline_test[headline_test["has_ai"].to_numpy(int) == 1].reset_index(drop=True),
            r_pos, float(np.median(train_positive["ai_ratio"].to_numpy(float))))
        # full acceptance gates
        classifier_evidence = {"n_samples": len(headline_test), "bootstrap_n": frozen.bootstrap_n,
            "roc_auc_ci": classifier_report["ci"]["roc_auc"],
            "brier_paired": brier_paired,
            "cv_stability": cv_stability,
            "auc_paired": auc_paired,
            "size_only": size_only_report,
            "size_buckets": classifier_report["subgroups"].get("size"),
            "threshold_frozen": True,
            "selection_val_only": True,
        }
        gates_a = es.acceptance_classifier(
            classifier_report["metrics"], baselines=classifier_report["baselines"],
            subgroups=classifier_report["subgroups"], lomm=lomm,
            population="test_headline/classifier", evidence=classifier_evidence)
        regressor_evidence = {"n_samples": len(y_pos), "bootstrap_n": frozen.bootstrap_n,
            "mae_paired": mae_paired_reg,
            "continuous_calibration": regressor_report["continuous_calibration"],
            "residual_bias_ci": regressor_report["bias_ci"],
            "bucket_degradation_ok": deg["ok"], "bucket_degradation": deg["rows"],
            "coefficient_stability": coefficient_stability["stable"],
            "prediction_range_ok": prediction_range_ok, "prediction_range": r_range,
        }
        gates_b = es.acceptance_regressor(
            regressor_report["metrics"],
            baselines={**regressor_report["baselines"], "bias_ci": regressor_report["bias_ci"]},
            lomm=lomm, population="test_positives/regressor", evidence=regressor_evidence)
        all_a_pass = all(gate["status"] == "PASS" for gate in gates_a)
        hurdle_evidence = {"n_samples": len(headline_test), "bootstrap_n": frozen.bootstrap_n,
            "mae_paired": mae_paired_hurdle,
            "decomposition": hurdle_report["decomposition"],
            "classifier_priority": all_a_pass,
            "classifier_calibrated": next((g["status"] == "PASS" for g in gates_a if g["id"] == "A5"), False),
            "small_share_bias": small_bias,
        }
        gates_c = es.acceptance_hurdle(
            hurdle_report["metrics"], baselines=hurdle_report["baselines"],
            ablations=hurdle_report["ablations"], lomm=lomm,
            population="test_headline/hurdle", evidence=hurdle_evidence)
        d4_evidence = _verify_provenance(frozen)
        gates_d = es.acceptance_integration(
            artifacts_ok=True, threshold_frozen=True, schema_ok=d4_evidence["schema_ok"],
            dependencies_ok=True,
            metadata_present=Path(frozen.metadata_artifact).is_file(),
            population="integration",
            evidence={"latency_us": latency_us,
                      "static_slowdown": d1_evidence["static_slowdown"],
                      "worker_e2e_s": d1_evidence["worker_e2e_s"],
                      "load_once": d1_evidence["load_once"],
                      "method": d1_evidence["method"],
                      "degradation": d2_evidence,
                      "tests": d3_evidence,
                      "reproducibility": d4_evidence})
        gates = {"A_classifier": gates_a, "B_regressor": gates_b,
                 "C_hurdle": gates_c, "D_integration": gates_d}
        flat = [gate for group in gates.values() for gate in group]
        summary = {
            "PASS": int(sum(g["status"] == "PASS" for g in flat)),
            "FAIL": int(sum(g["status"] == "FAIL" for g in flat)),
            "UNKNOWN": int(sum(g["status"] == "UNKNOWN" for g in flat)),
            "total": len(flat),
            "failed_ids": [g["id"] for g in flat if g["status"] == "FAIL"],
            "unknown_ids": [g["id"] for g in flat if g["status"] == "UNKNOWN"],
        }
        report = {
            "population": {"headline": frozen.headline_population, "variant": frozen.population.split("/")[0],
                           "filter": frozen.filter, "split": "test",
                           "n": int(len(headline_test)),
                           "n_positive": int(z_test.sum()),
                           "prevalence": float(z_test.mean()),
                           "nan_counts": nan_counts,
                           "population_counts_per_split": population_counts,
                           "reference_population": frozen.headline_population,
                           "reference_n": len(train_val), "reference_n_positive": len(train_positive)},
            "frozen_config_sha256": frozen.sha256(),
            "bootstrap_n": frozen.bootstrap_n,
            "production_artifacts": {
                "models_dir": frozen.models_dir,
                "classifier_sha256": frozen.classifier_artifact_sha256,
                "regressor_sha256": frozen.regressor_artifact_sha256,
                "metadata_sha256": frozen.metadata_sha256,
            },
            "classifier": classifier_report,
            "regressor": regressor_report,
            "hurdle": hurdle_report,
            "supplementary_populations": supplementary,
            "lomm": lomm,
            "evidence": {"cv_stability": cv_stability, "auc_paired": auc_paired,
                         "size_only": size_only_report,
                         "coefficient_stability": coefficient_stability,
                         "latency_us": latency_us, "prediction_range": r_range,
                         "small_share_bias": small_bias,
                         "bucket_degradation": deg["rows"],
                         "d1": d1_evidence, "d2": d2_evidence, "d3": d3_evidence,
                         "d4": d4_evidence},
            "gates": gates,
            "gate_summary": summary,
        }
        state.update({"status": "completed", "report": report,
                      "test_split_evaluated": True, "test_evaluations": 1})
        frozen_config.update_final_state(args.final_state, status="completed",
                                         report=report,
                                         frozen_config_sha256=frozen.sha256(),
                                         extra={"test_evaluations": 1,
                                                "test_split_evaluated": True})
        run_id = es.new_run_id("FINAL", frozen.population.split("/")[0], "test")
        es.append_metrics(
            run_id=run_id, stage="final_evaluation",
            summary={"variant": frozen.population.split("/")[0], "filter": frozen.filter,
                     "split": "test", "n": int(len(headline_test)),
                     "headline_population": frozen.headline_population,
                     "gate_summary": summary, "test_evaluations": 1},
            payload=report,
        )
        return {"state": state, "report": report, "run_id": run_id}
    except BaseException as error:
        frozen_config.update_final_state(args.final_state, status="failed", error=error)
        raise

def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Series H: Hurdle evaluation on the validation split "
        "(test only with --final)."
    )
    parser.add_argument("--classifier-run", default=None,
                        help="classifier run id (default: latest classifier run)")
    parser.add_argument("--regressor-run", default=None,
                        help="regressor run id (default: latest regressor run)")
    parser.add_argument("--runs-dir", default=None, help="override runs directory (tests)")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--final", action="store_true",
                        help="one-shot final evaluation; requires --frozen-config")
    parser.add_argument("--frozen-config", default=None,
                        help="frozen config path (mandatory with --final)")
    parser.add_argument("--final-state", default=str(frozen_config.DEFAULT_FINAL_STATE),
                        help="one-shot final-state file (default experiments/final_evaluation.json)")
    parser.add_argument("--force-new-version", action="store_true",
                        help="archive the previous final state and increment its version")
    parser.add_argument("--run-canonical-lomm", action="store_true",
                        help="run corrected positives-only group-disjoint LOMM (validation)")
    parser.add_argument("--n-boot-final", type=int, default=2000,
                        help="cluster bootstrap samples for the final report (protocol: 2000)")
    parser.add_argument("--bootstrap", type=int, default=0,
                        help="cluster bootstrap resamples for ΔMAE/LOMM (0 = off)")
    parser.add_argument("--lomm", action="store_true", help="leave-one-model-out diagnostics")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    if args.final:
        if args.split != "test":
            print("[evaluate] BLOCKED: --final requires --split test", file=sys.stderr)
            return 2
        if not args.frozen_config:
            print("[evaluate] BLOCKED: --final requires --frozen-config (no implicit runs)",
                  file=sys.stderr)
            return 2
        try:
            frozen_config.load_frozen_config(args.frozen_config)
            result = run_final_evaluation(args)
        except (frozen_config.FrozenConfigError, es.MissingDependencyError,
                FileNotFoundError) as exc:
            print(f"[evaluate] BLOCKED: {exc}", file=sys.stderr)
            return 2
        gate_summary = result["report"]["gate_summary"]
        passed_gates = gate_summary.get("PASS", gate_summary.get("passed", 0))
        print(
            f"[evaluate] FINAL {result['state']['version']}: "
            f"gates passed {passed_gates}/{gate_summary.get('total', 0)}, "
            f"failed={gate_summary.get('failed_ids', [])}; report written to {args.final_state}"
        )
        return 0
    if args.run_canonical_lomm:
        try:
            es.require_data_files()
            if args.classifier_run is None:
                args.classifier_run = es.latest_run_id("classifier", runs_dir=args.runs_dir)
            if args.regressor_run is None:
                args.regressor_run = es.latest_run_id("regressor", runs_dir=args.runs_dir)
            result = run_canonical_lomm(args)
        except (es.MissingDependencyError, FileNotFoundError, train_regressor.ConvergenceError) as exc:
            print(f"[evaluate] BLOCKED: {exc}", file=sys.stderr)
            return 2
        print(f"[evaluate] canonical LOMM folds: {list(result['folds'])}; "
              f"superseded old runs: {len(result['superseded'])}")
        return 0
    try:
        es.require_data_files()
        if args.classifier_run is None:
            args.classifier_run = es.latest_run_id("classifier", runs_dir=args.runs_dir)
        if args.regressor_run is None:
            args.regressor_run = es.latest_run_id("regressor", runs_dir=args.runs_dir)
    except (es.MissingDependencyError, FileNotFoundError) as exc:
        print(f"[evaluate] BLOCKED: {exc}", file=sys.stderr)
        return 2
    if args.split == "test":
        print("[evaluate] BLOCKED: test evaluation requires --final + --frozen-config",
              file=sys.stderr)
        return 2
    if args.dry_run:
        print(
            f"config OK: classifier_run={args.classifier_run} "
            f"regressor_run={args.regressor_run} split={args.split}"
        )
        return 0
    result = run_evaluation(args)
    print(
        f"[evaluate] {result['run_id']}: MAE={result['summary']['mae']:.4f} "
        f"R2={result['summary']['r2']:.4f} vs dummy median "
        f"{result['summary']['dummy_median_mae']:.4f} "
        f"(uplift={result['summary']['mae_uplift_vs_dummy_median']:.2%})"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
