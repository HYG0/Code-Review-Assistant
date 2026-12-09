"""Series R: conditional fractional-logistic regressor on positive train rows.

Training protocol:

* target ``ai_ratio`` on **positives only** (``has_ai == 1``), fitted on
  ``split == train``; validation metrics use positives of ``split == val``;
  the test split is never touched by this script;
* baselines: constant mean/median of the positive train target and OLS+clip;
* ``Pipeline(SimpleImputer(median) -> StandardScaler -> FractionalLogisticRegressor)``
  with GridSearchCV over ``alpha`` (L2, intercept not penalised by the estimator)
  inside ``GroupKFold(5)`` by ``group_id`` on the positives-train rows;
* metrics on val positives: MAE/MSE/RMSE/R², Brier/ECE, Spearman,
  ``std(pred)/std(y)`` (collapse check), residual bias, error by target buckets;
* optional research output: cluster bootstrap CI for ΔMAE vs the best constant
  baseline and for coefficients; leave-one-model-out (LOMM) diagnostics.

If the feature matrix is missing the script exits with code 2 and writes
nothing (no fabricated metrics). The feature schema is imported from
``code_review_assistant.ml.schema`` and the estimator from
``code_review_assistant.ml.fractional_regressor`` (both owned by teammates; this
script must not duplicate them).
"""

from __future__ import annotations

import argparse
import sys
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from code_review_assistant.ml.fractional_regressor import FractionalLogisticRegressor
from training import config, experiment_settings as es

class ConvergenceError(RuntimeError):
    """Raised when the fractional-logistic optimiser did not converge."""


def require_regressor_convergence(model: Any, *, context: str) -> None:
    """Abort unless the fitted fractional estimator reports success ."""
    estimator = model.named_steps.get("fractional") if hasattr(model, "named_steps") else model
    if estimator is None:
        raise ConvergenceError(f"{context}: fractional estimator step missing")
    if not bool(getattr(estimator, "converged", False)):
        raise ConvergenceError(
            f"{context}: fractional logistic did not converge "
            f"(message={getattr(estimator, 'message_', 'n/a')!r}, "
            f"n_iter={getattr(estimator, 'n_iter_', 'n/a')})"
        )
    for attribute in ("loss_", "bce_"):
        value = getattr(estimator, attribute, None)
        if value is None or not np.isfinite(float(value)):
            raise ConvergenceError(f"{context}: non-finite {attribute} after fit")


#: Target buckets used for the error-by-target-range diagnostics.
TARGET_BUCKETS: tuple[tuple[str, float, float], ...] = (
    ("(0,5%]", 0.0, 0.05),
    ("(5,10%]", 0.05, 0.10),
    ("(10,20%]", 0.10, 0.20),
    ("(20,40%]", 0.20, 0.40),
    ("(40,100%]", 0.40, 1.0000001),
)


def build_fractional_pipeline(*, alpha: float) -> Pipeline:
    """Agreed regressor Pipeline (imputer + scaler + fractional logistic)."""
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "fractional",
                FractionalLogisticRegressor(
                    alpha=float(alpha), fit_intercept=True, max_iter=2000, tol=1e-8
                ),
            ),
        ]
    )


def positive_train_mask(frame: pd.DataFrame) -> np.ndarray:
    """Positives of the train split (target > 0, AI-variant rows)."""
    return es.split_mask(frame, "train") & (frame["has_ai"].to_numpy(dtype=int) == 1)


def positive_val_mask(frame: pd.DataFrame) -> np.ndarray:
    return es.split_mask(frame, "val") & (frame["has_ai"].to_numpy(dtype=int) == 1)


def constant_baselines(y_train_positive: np.ndarray) -> dict[str, float]:
    return {
        "const_mean": float(np.mean(y_train_positive)),
        "const_median": float(np.median(y_train_positive)),
    }


def fit_ols_baseline(
    X_train: np.ndarray, y_train: np.ndarray
) -> Pipeline:
    pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LinearRegression()),
        ]
    )
    pipeline.fit(X_train, y_train)
    return pipeline


def predict_clipped(model: Any, X: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(model.predict(X), dtype=float).ravel(), 0.0, 1.0)


def error_by_target_bucket(
    y_true: np.ndarray, y_pred: np.ndarray
) -> dict[str, dict[str, float]]:
    """MAE/bias/n per target bucket (positives only)."""
    result: dict[str, dict[str, float]] = {}
    for name, lower, upper in TARGET_BUCKETS:
        mask = (y_true > lower) & (y_true <= upper)
        if mask.sum() == 0:
            result[name] = {"n": 0.0}
            continue
        residual = y_true[mask] - y_pred[mask]
        result[name] = {
            "n": float(mask.sum()),
            "mae": float(np.mean(np.abs(residual))),
            "bias": float(np.mean(residual)),
            "rmse": float(np.sqrt(np.mean(residual ** 2))),
        }
    return result


def collapse_diagnostics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> dict[str, Any]:
    return {
        "mean_true": float(np.mean(y_true)),
        "mean_pred": float(np.mean(y_pred)),
        "std_true": float(np.std(y_true)),
        "std_pred": float(np.std(y_pred)),
        "std_ratio": float(np.std(y_pred) / np.std(y_true)) if np.std(y_true) > 0 else float("nan"),
        "n_unique_predictions": int(np.unique(y_pred).size),
        "prediction_min": float(np.min(y_pred)),
        "prediction_max": float(np.max(y_pred)),
        "is_degenerate": bool(np.unique(y_pred).size <= 1),
    }


def _mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def coefficient_bootstrap(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    *,
    alpha: float,
    n_boot: int,
    seed: int = es.BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Cluster bootstrap of the fractional-logistic coefficients (research only)."""
    if n_boot <= 0:
        return {"n_boot": 0}
    unique_groups = np.unique(groups)
    rng = np.random.default_rng(seed)
    indices_by_group = {group: np.flatnonzero(groups == group) for group in unique_groups}
    coefficients: list[np.ndarray] = []
    for _ in range(int(n_boot)):
        sampled = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        indices = np.concatenate([indices_by_group[group] for group in sampled])
        if len(np.unique(y[indices])) < 2:
            continue
        model = build_fractional_pipeline(alpha=alpha)
        try:
            model.fit(X[indices], y[indices])
        except (ValueError, RuntimeError):
            continue
        coefficients.append(np.asarray(model.named_steps["fractional"].coef_, dtype=float))
    if not coefficients:
        return {"n_boot": 0}
    matrix = np.vstack(coefficients)
    return {
        "n_boot": int(matrix.shape[0]),
        "mean": matrix.mean(axis=0).tolist(),
        "ci_low": np.percentile(matrix, 2.5, axis=0).tolist(),
        "ci_high": np.percentile(matrix, 97.5, axis=0).tolist(),
        "share_positive": (matrix > 0).mean(axis=0).tolist(),
    }


def run_lomm(
    frame: pd.DataFrame,
    feature_names: list[str],
    *,
    alpha: float,
    n_boot: int = 200,
) -> dict[str, Any]:
    """Canonical leave-one-model-out diagnostics for the CONDITIONAL regressor.

    Training-data rule: training folds are restricted to **positives** (``has_ai==1``
    and ``ai_ratio>0``) and to groups that do not appear in the held-out val
    fold; matched constant mean/median baselines are fitted on the same training
    fold and evaluated on the same held-out positive rows, with a cluster
    bootstrap CI for ΔMAE.
    """
    results: dict[str, Any] = {}
    train = frame[es.split_mask(frame, "train")
                  & (frame["has_ai"].to_numpy(dtype=int) == 1)]
    val = frame[es.split_mask(frame, "val")]
    for held_out in pd.unique(frame["ModelId"].dropna()):
        train_mask = (train["ModelId"].astype(str) != str(held_out)).to_numpy()
        val_mask = (val["ModelId"].astype(str) == str(held_out)).to_numpy() & (
            val["has_ai"].to_numpy(dtype=int) == 1
        )
        if train_mask.sum() == 0 or val_mask.sum() == 0:
            results[str(held_out)] = {"n_train": int(train_mask.sum()),
                                      "n_val": int(val_mask.sum())}
            continue
        val_groups = set(val.loc[val_mask, "group_id"].tolist())
        train_mask = train_mask & (~train["group_id"].isin(val_groups).to_numpy())
        train_fold = train.loc[train_mask]
        if len(train_fold) == 0:
            results[str(held_out)] = {"n_train": 0, "n_val": int(val_mask.sum())}
            continue
        X_train = es.feature_matrix(train_fold, feature_names)
        y_train = train_fold["ai_ratio"].to_numpy(dtype=float)
        X_val = es.feature_matrix(val.loc[val_mask], feature_names)
        y_val = val.loc[val_mask, "ai_ratio"].to_numpy(dtype=float)
        groups_val = val.loc[val_mask, "group_id"].to_numpy()
        model = build_fractional_pipeline(alpha=alpha)
        model.fit(X_train, y_train)
        require_regressor_convergence(model, context=f"LOMM regressor held_out={held_out}")
        prediction = predict_clipped(model, X_val)
        metrics = es.regression_metrics(y_val, prediction)
        metrics.update(collapse_diagnostics(y_val, prediction))
        baselines = {
            "const_mean_mae": float(np.mean(np.abs(y_val - y_train.mean()))),
            "const_median_mae": float(np.mean(np.abs(y_val - np.median(y_train)))),
        }
        delta = es.delta_with_ci(
            y_val, prediction, np.full_like(y_val, np.median(y_train)), groups_val,
            lambda y_true, pred: float(np.mean(np.abs(y_true - pred))),
            n_boot=n_boot, seed=es.BOOTSTRAP_SEED,
        )
        results[str(held_out)] = {
            "n_train": int(len(train_fold)),
            "n_val": int(val_mask.sum()),
            "n_train_positive": int(len(train_fold)),
            "baselines": baselines,
            "delta_mae_vs_const_median": delta,
            **metrics,
        }
    return results


def _save_regressor_plots(
    run_id: str, y_true: np.ndarray, y_pred: np.ndarray,
    coefficients: np.ndarray | None, feature_names: list[str],
) -> list[str]:
    import matplotlib.pyplot as plt

    plots: list[str] = []
    figure, axis = plt.subplots(figsize=(4.5, 4.5))
    axis.scatter(y_true, y_pred, s=8, alpha=0.4)
    axis.plot([0, 1], [0, 1], linestyle="--", color="grey")
    axis.set_xlabel("true ai_ratio")
    axis.set_ylabel("predicted r")
    axis.set_title("Predicted vs actual (val positives)")
    plots.append(str(es.save_figure(figure, f"{run_id}-pred-vs-actual")))
    residual = y_true - y_pred
    figure, axis = plt.subplots(figsize=(5, 3.5))
    axis.scatter(y_pred, residual, s=8, alpha=0.4)
    axis.axhline(0.0, linestyle="--", color="grey")
    axis.set_xlabel("predicted r")
    axis.set_ylabel("residual (y - r)")
    axis.set_title("Residuals (val positives)")
    plots.append(str(es.save_figure(figure, f"{run_id}-residuals")))
    figure, axis = plt.subplots(figsize=(5, 3.5))
    axis.hist(y_pred, bins=30, alpha=0.8)
    axis.set_xlabel("predicted r")
    axis.set_ylabel("count")
    axis.set_title("Predicted conditional ratio distribution")
    plots.append(str(es.save_figure(figure, f"{run_id}-prediction-hist")))
    if coefficients is not None and len(coefficients) == len(feature_names):
        order = np.argsort(np.abs(coefficients))[::-1][:20]
        figure, axis = plt.subplots(figsize=(6, 5))
        axis.barh([feature_names[i] for i in order][::-1], [coefficients[i] for i in order][::-1])
        axis.set_title("Fractional-logistic coefficients (top 20 by |coef|)")
        figure.tight_layout()
        plots.append(str(es.save_figure(figure, f"{run_id}-coefficients")))
    return plots


def run_regressor(args: argparse.Namespace) -> list[dict[str, Any]]:
    frame, available_features = es.load_experiment_frame(
        variant=args.variant, filter_name=args.filter
    )
    train_mask = positive_train_mask(frame)
    val_mask = positive_val_mask(frame)
    if train_mask.sum() == 0 or val_mask.sum() == 0:
        raise RuntimeError("no positive train/val rows; check targets and split")
    requested_sets = [name.strip() for name in args.feature_sets.split(",") if name.strip()]
    if len(requested_sets) != 1:
        raise ValueError(
            "train_regressor runs one feature set per invocation (the regressor "
            "hyper-parameters are fitted per feature set); run the script once per set"
        )
    feature_set = requested_sets[0]
    feature_names = list(es.feature_set_names(feature_set))
    missing = [name for name in feature_names if name not in available_features]
    if missing:
        raise RuntimeError(f"feature set {feature_set} missing: {missing[:5]}")
    column_indices = [available_features.index(name) for name in feature_names]
    X_train = es.feature_matrix(frame.loc[train_mask], available_features)[:, column_indices]
    y_train = frame.loc[train_mask, "ai_ratio"].to_numpy(dtype=float)
    train_groups = frame.loc[train_mask, "group_id"].to_numpy()
    X_val = es.feature_matrix(frame.loc[val_mask], available_features)[:, column_indices]
    y_val = frame.loc[val_mask, "ai_ratio"].to_numpy(dtype=float)
    groups_val = frame.loc[val_mask, "group_id"].to_numpy()
    print(
        f"[regressor] positives train={len(X_train)} ({len(np.unique(train_groups))} groups), "
        f"val={len(X_val)} ({len(np.unique(groups_val))} groups), "
        f"features={feature_set}({len(feature_names)})",
        flush=True,
    )
    baselines = constant_baselines(y_train)
    results: list[dict[str, Any]] = []
    # baseline runs
    for name, value in baselines.items():
        prediction = np.full_like(y_val, value)
        metrics = es.regression_metrics(y_val, prediction)
        run_id = es.new_run_id("R1", args.variant, f"baseline-{name}")
        summary = {
            "variant": args.variant, "filter": args.filter, "model": name,
            "split": "val_positives", "n_train": int(len(X_train)),
            "n_val": int(len(X_val)), "mae": metrics["mae"], "rmse": metrics["rmse"],
            "r2": metrics["r2"], "spearman": metrics["spearman"],
            "std_ratio": metrics["std_ratio"],
        }
        run_path = es.append_metrics(
            run_id=run_id, stage="regressor_baseline", summary=summary,
            payload={"config": {"variant": args.variant, "feature_set": feature_set},
                     "metrics_val": metrics, "baseline_value": float(value)},
        )
        results.append({"run_id": run_id, "run_path": str(run_path), **summary})
    # OLS + clip
    ols = fit_ols_baseline(X_train, y_train)
    ols_prediction = predict_clipped(ols, X_val)
    ols_metrics = es.regression_metrics(y_val, ols_prediction)
    ols_metrics.update(collapse_diagnostics(y_val, ols_prediction))
    ols_run_id = es.new_run_id("R1", args.variant, "baseline-ols-clipped")
    ols_summary = {
        "variant": args.variant, "filter": args.filter, "model": "ols_clipped",
        "split": "val_positives", "n_train": int(len(X_train)), "n_val": int(len(X_val)),
        "mae": ols_metrics["mae"], "rmse": ols_metrics["rmse"], "r2": ols_metrics["r2"],
        "spearman": ols_metrics["spearman"], "std_ratio": ols_metrics["std_ratio"],
    }
    ols_path = es.append_metrics(
        run_id=ols_run_id, stage="regressor_baseline", summary=ols_summary,
        payload={"config": {"variant": args.variant, "feature_set": feature_set},
                 "metrics_val": ols_metrics},
    )
    results.append({"run_id": ols_run_id, "run_path": str(ols_path), **ols_summary})
    # fractional logistic + GridSearchCV over alpha
    pipeline = build_fractional_pipeline(alpha=1e-3)
    search = GridSearchCV(
        estimator=pipeline,
        param_grid={"fractional__alpha": list(es.REGRESSOR_ALPHA_GRID)},
        cv=GroupKFold(n_splits=es.N_CV_FOLDS),
        scoring="neg_mean_absolute_error",
        refit=True,
        n_jobs=args.n_jobs,
        error_score="raise",
    )
    search.fit(X_train, y_train, groups=train_groups)
    best = search.best_estimator_
    best_alpha = float(search.best_params_["fractional__alpha"])
    require_regressor_convergence(best, context="regressor GridSearchCV best estimator")
    # Convergence must hold for EVERY grid candidate CV fold, not only the selected alpha.
    from sklearn.model_selection import GroupKFold as _GroupKFold
    for candidate_alpha in es.REGRESSOR_ALPHA_GRID:
        for fold_index, (fold_train, _fold_test) in enumerate(
                _GroupKFold(n_splits=es.N_CV_FOLDS).split(X_train, y_train, train_groups)):
            fold_model = build_fractional_pipeline(alpha=float(candidate_alpha))
            fold_model.fit(X_train[fold_train], y_train[fold_train])
            require_regressor_convergence(
                fold_model,
                context=f"regressor candidate alpha={candidate_alpha} CV fold {fold_index}",
            )
    fractional_best = best.named_steps["fractional"]
    prediction = predict_clipped(best, X_val)
    metrics = es.regression_metrics(y_val, prediction)
    metrics.update(collapse_diagnostics(y_val, prediction))
    metrics["error_by_target_bucket"] = error_by_target_bucket(y_val, prediction)
    baseline_prediction = np.full_like(y_val, baselines["const_median"])
    delta_mae = es.delta_with_ci(
        y_val, prediction, baseline_prediction, groups_val, _mae,
        n_boot=args.bootstrap, seed=es.BOOTSTRAP_SEED,
    ) if args.bootstrap > 0 else {"n_boot": 0}
    fractional = best.named_steps["fractional"]
    coefficients = np.asarray(fractional.coef_, dtype=float)
    coefficient_ci = coefficient_bootstrap(
        X_train, y_train, train_groups, alpha=best_alpha,
        n_boot=args.coefficient_bootstrap, seed=es.BOOTSTRAP_SEED,
    ) if args.coefficient_bootstrap > 0 else {"n_boot": 0}
    lomm = run_lomm(frame, feature_names, alpha=best_alpha) if args.lomm else {}
    run_id = es.new_run_id("R2", args.variant, feature_set, "fractional")
    model_path = es.RUNS_DIR / f"{run_id}.joblib"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    import joblib

    joblib.dump(
        {
            "model": best,
            "feature_names": feature_names,
            "alpha": best_alpha,
            "variant": args.variant,
            "filter": args.filter,
            "feature_set": feature_set,
            "schema": es.schema_metadata(),
        },
        model_path,
    )
    plots = [] if args.no_plots else _save_regressor_plots(
        run_id, y_val, prediction, coefficients, feature_names
    )
    summary = {
        "variant": args.variant, "filter": args.filter, "feature_set": feature_set,
        "n_features": len(feature_names), "model": "fractional_logistic",
        "split": "val_positives", "n_train": int(len(X_train)), "n_val": int(len(X_val)),
        "alpha": best_alpha, "mae": metrics["mae"], "rmse": metrics["rmse"],
        "r2": metrics["r2"], "brier": metrics["brier"], "ece": metrics["ece"],
        "spearman": metrics["spearman"], "std_ratio": metrics["std_ratio"],
        "residual_mean": metrics["residual_mean"],
        "const_median_mae": float(np.mean(np.abs(y_val - baselines["const_median"]))),
        "const_mean_mae": float(np.mean(np.abs(y_val - baselines["const_mean"]))),
    }
    payload = {
        "config": {
            "variant": args.variant, "filter": args.filter,
            "feature_set": feature_set, "feature_names": feature_names,
            "alphas": list(es.REGRESSOR_ALPHA_GRID),
            "random_state": es.RANDOM_STATE,
            "split_manifest": str(config.SPLIT_MANIFEST),
            "schema": es.schema_metadata(),
        },
        "cv": {
            "best_alpha": best_alpha,
            "best_cv_neg_mae": float(search.best_score_),
            "n_candidates": len(search.cv_results_["params"]),
            "cv_strategy": f"GroupKFold({es.N_CV_FOLDS}) by group_id on positives-train",
        },
        "baselines": baselines,
        "metrics_val": metrics,
        "delta_mae_vs_const_median": delta_mae,
        "coefficients": {
            "names": feature_names,
            "coef": coefficients.tolist(),
            "intercept": float(fractional.intercept_),
            "n_iter": int(fractional.n_iter_),
            "converged": bool(fractional.converged),
            "message": str(fractional.message_),
            "cluster_bootstrap": coefficient_ci,
        },
        "lomm": lomm,
        "convergence": {
            "converged": bool(fractional_best.converged),
            "message": str(fractional_best.message_),
            "n_iter": int(fractional_best.n_iter_),
            "loss": float(fractional_best.loss_),
            "bce": float(fractional_best.bce_),
        },
        "model_artifact": str(model_path),
        "plots": plots,
    }
    run_path = es.append_metrics(
        run_id=run_id, stage="regressor", summary=summary, payload=payload
    )
    results.append({"run_id": run_id, "run_path": str(run_path),
                    "model_artifact": str(model_path), **summary})
    print(
        f"[regressor/{feature_set}] val MAE={metrics['mae']:.4f} R2={metrics['r2']:.4f} "
        f"alpha={best_alpha} (const median MAE={summary['const_median_mae']:.4f}) "
        f"run={run_id}",
        flush=True,
    )
    return results


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Series R: conditional fractional-logistic regressor (validation only)."
    )
    parser.add_argument("--variant", choices=("v1", "v2_no_dup"), default="v2_no_dup")
    parser.add_argument("--filter", choices=("none", "admissible_100k", "admissible_30k"),
                        default="none")
    parser.add_argument("--feature-sets", default="v2_43")
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--bootstrap", type=int, default=0,
                        help="cluster bootstrap resamples for ΔMAE (0 = off)")
    parser.add_argument("--coefficient-bootstrap", type=int, default=0,
                        help="cluster bootstrap resamples for coefficients (0 = off)")
    parser.add_argument("--lomm", action="store_true", help="run leave-one-model-out diagnostics")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        es.require_data_files()
    except es.MissingDependencyError as exc:
        print(f"[train_regressor] BLOCKED: {exc}", file=sys.stderr)
        return 2
    if args.dry_run:
        print(
            f"config OK: variant={args.variant} features={args.feature_sets} "
            f"alphas={es.REGRESSOR_ALPHA_GRID} split_manifest={config.SPLIT_MANIFEST}"
        )
        return 0
    results = run_regressor(args)
    print(f"\n[train_regressor] completed {len(results)} runs")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
