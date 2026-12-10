"""Independent verification of FractionalLogisticRegressor against statsmodels.

Research-only cross-check .  statsmodels is NOT a project dependency and
is not imported by the production package; run this script in the isolated
statsmodels environment:

    .research/sm-venv/bin/python training/verify_fractional_vs_statsmodels.py

What is checked
---------------
1. statsmodels GLM(Binomial) really accepts a *continuous fractional* endog
   (y in (0, 1]) without warnings.
2. Our estimator's parameters and predictions agree with statsmodels' MLE
   (synthetic Beta DGP with known coefficients + real project features).
3. Model-based and HC0 sandwich standard errors agree with statsmodels
   (``cov_type="nonrobust"`` / ``"HC0"``).
4. A large ``alpha`` shrinks the slopes but leaves the intercept unregularised.
5. Fit timings are reported (medians of 3 runs).

Exit code: 0 if all checks pass, 1 if a numerical check fails, 2 if statsmodels
is missing.
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import statsmodels.api as sm
except ImportError:  # pragma: no cover - depends on the interpreter used
    print(
        "statsmodels is not installed in this interpreter. Run with:\n"
        "  .research/sm-venv/bin/python training/verify_fractional_vs_statsmodels.py"
    )
    raise SystemExit(2)

from code_review_assistant.ml.fractional_regressor import (
    FractionalLogisticRegressor,
)

REAL_FEATURES = ROOT / ".research" / "fractional_data" / "real_features.npz"

CHECKS: list[tuple[str, bool, str]] = []


def check(name: str, passed: bool, detail: str) -> None:
    CHECKS.append((name, bool(passed), detail))
    status = "PASS" if passed else "FAIL"
    print(f"[{status}] {name}: {detail}")


def median_fit_seconds(estimator, X, y, repeats: int = 3) -> tuple[float, object]:
    times = []
    fitted = None
    for _ in range(repeats):
        fitted = estimator()
        t0 = time.perf_counter()
        fitted.fit(X, y)
        times.append(time.perf_counter() - t0)
    return float(np.median(times)), fitted


def beta_fractional_data(n=8000, p=6, phi=25.0, seed=42, beta=None):
    """Continuous fractional y in (0,1), E[y|X] = sigmoid(beta0 + X beta_)."""
    rng = np.random.default_rng(seed)
    if beta is None:
        beta = np.array([-0.4, 1.3, -0.9, 0.6, 0.0, 1.0, -0.5])[: p + 1]
    X = rng.normal(size=(n, p))
    mu = expit(beta[0] + X @ beta[1:])
    a = np.clip(mu * phi, 1e-3, None)
    b = np.clip((1.0 - mu) * phi, 1e-3, None)
    y = rng.beta(a, b)
    return X, y, beta


def fit_both(X, y, label: str):
    """Fit our estimator and statsmodels GLM(Binomial); return comparison dict."""
    ours_time, ours = median_fit_seconds(
        lambda: FractionalLogisticRegressor(alpha=0.0, tol=1e-10), X, y
    )
    design = np.column_stack([np.ones(X.shape[0]), X])
    sm_times = []
    sm_result = None
    for _ in range(3):
        t0 = time.perf_counter()
        sm_result = sm.GLM(y, design, family=sm.families.Binomial()).fit(
            maxiter=200, tol=1e-10
        )
        sm_times.append(time.perf_counter() - t0)
    sm_time = float(np.median(sm_times))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sm.GLM(y, design, family=sm.families.Binomial()).fit(
            maxiter=200, tol=1e-10
        )
    sm_robust = sm.GLM(y, design, family=sm.families.Binomial()).fit(
        maxiter=200, tol=1e-10, cov_type="HC0"
    )
    ours_params = np.concatenate([[ours.intercept_], ours.coef_])
    sm_params = np.asarray(sm_result.params, dtype=float)
    ours_pred = ours.predict(X)
    sm_pred = np.asarray(sm_result.predict(design), dtype=float)
    ours_inf = ours.inference(X, y, cov_type="HC0")
    delta_params = float(np.max(np.abs(ours_params - sm_params)))
    delta_pred = float(np.max(np.abs(ours_pred - sm_pred)))
    delta_se_model = float(np.max(np.abs(ours_inf["se_model"] - np.asarray(sm_result.bse))))
    delta_se_hc0 = float(np.max(np.abs(ours_inf["se_hc0"] - np.asarray(sm_robust.bse))))
    y_non_integer = float(np.mean(y != np.round(y)))
    print(f"\n=== {label} (n={X.shape[0]}, p={X.shape[1]}) ===")
    print(f"  y: min={y.min():.6g} max={y.max():.6g} mean={y.mean():.4f} "
          f"time; non-integer share={y_non_integer:.4f}")
    print(f"  statsmodels warnings during fractional-endog fit: "
          f"{[str(w.message) for w in caught]}")
    print(f"  params: ours={np.round(ours_params, 6).tolist()}")
    print(f"          sm  ={np.round(sm_params, 6).tolist()}")
    print(f"  max|Δparams|={delta_params:.3e}  max|Δpredict|={delta_pred:.3e}")
    print(f"  max|ΔSE_model|={delta_se_model:.3e}  max|ΔSE_HC0|={delta_se_hc0:.3e}")
    print(f"  fit time median: ours={ours_time * 1000:.2f} ms, "
          f"statsmodels={sm_time * 1000:.2f} ms; ours iters={ours.n_iter_}, "
          f"converged={ours.converged}; sm converged="
          f"{bool(getattr(sm_result, 'converged', True))}")
    return {
        "delta_params": delta_params,
        "delta_pred": delta_pred,
        "delta_se_model": delta_se_model,
        "delta_se_hc0": delta_se_hc0,
        "warnings": [str(w.message) for w in caught],
        "y_non_integer": y_non_integer,
        "ours_seconds": ours_time,
        "sm_seconds": sm_time,
        "n": X.shape[0],
        "p": X.shape[1],
    }


def synthetic_check() -> dict:
    X, y, beta = beta_fractional_data(n=8000, p=6, seed=42)
    stats = fit_both(X, y, "synthetic Beta DGP (known coefficients)")
    print(f"  true beta={np.round(beta, 6).tolist()}")
    check(
        "fractional endog accepted by statsmodels",
        not stats["warnings"] and stats["y_non_integer"] > 0.99,
        f"warnings={len(stats['warnings'])}, non-integer share="
        f"{stats['y_non_integer']:.4f}",
    )
    check(
        "synthetic params agree",
        stats["delta_params"] < 1e-5,
        f"max|Δparams|={stats['delta_params']:.3e}",
    )
    check(
        "synthetic predictions agree",
        stats["delta_pred"] < 1e-6,
        f"max|Δpredict|={stats['delta_pred']:.3e}",
    )
    check(
        "synthetic model-based SE agree",
        stats["delta_se_model"] < 1e-5,
        f"max|ΔSE_model|={stats['delta_se_model']:.3e}",
    )
    check(
        "synthetic HC0 SE agree",
        stats["delta_se_hc0"] < 1e-5,
        f"max|ΔSE_HC0|={stats['delta_se_hc0']:.3e}",
    )
    return stats


def real_features_check() -> dict | None:
    if not REAL_FEATURES.exists():
        print(f"\n=== real project features ===\n  SKIP: {REAL_FEATURES} not found")
        return None
    data = np.load(REAL_FEATURES, allow_pickle=False)
    X = np.asarray(data["X"], dtype=float)
    y = np.asarray(data["y"], dtype=float)
    positive = y > 0
    X, y = X[positive], y[positive]
    finite = np.all(np.isfinite(X), axis=1)
    X, y = X[finite], y[finite]
    # median imputation + standardisation, exactly as the production Pipeline does
    medians = np.nanmedian(X, axis=0)
    nan_mask = ~np.isfinite(X)
    X = np.where(nan_mask, medians, X)
    mean = X.mean(axis=0)
    scale = X.std(axis=0)
    scale[scale == 0] = 1.0
    X = (X - mean) / scale
    stats = fit_both(X, y, "real project features (positive objects only)")
    check(
        "real params agree",
        stats["delta_params"] < 1e-4,
        f"max|Δparams|={stats['delta_params']:.3e}",
    )
    check(
        "real predictions agree",
        stats["delta_pred"] < 1e-5,
        f"max|Δpredict|={stats['delta_pred']:.3e}",
    )
    check(
        "real model-based SE agree",
        stats["delta_se_model"] < 1e-4,
        f"max|ΔSE_model|={stats['delta_se_model']:.3e}",
    )
    check(
        "real HC0 SE agree",
        stats["delta_se_hc0"] < 1e-4,
        f"max|ΔSE_HC0|={stats['delta_se_hc0']:.3e}",
    )
    return stats


def intercept_regularisation_check() -> dict:
    """Large alpha shrinks slopes, but must not shrink the intercept."""
    rng = np.random.default_rng(7)
    n = 4000
    X = rng.normal(size=(n, 3))
    y = rng.binomial(1, 0.3, size=n).astype(float)
    base = FractionalLogisticRegressor(alpha=0.0, tol=1e-10).fit(X, y)
    big = FractionalLogisticRegressor(alpha=1e3, tol=1e-10).fit(X, y)
    target_intercept = float(logit(y.mean()))
    delta_intercept = abs(big.intercept_ - base.intercept_)
    slope_ratio = float(np.linalg.norm(big.coef_) / np.linalg.norm(base.coef_))
    print("\n=== large-alpha intercept check (X independent of y) ===")
    print(f"  intercept: alpha=0 -> {base.intercept_:.8f}, "
          f"alpha=1e3 -> {big.intercept_:.8f}, logit(mean(y))={target_intercept:.8f}")
    print(f"  ||coef||: alpha=0 -> {np.linalg.norm(base.coef_):.6f}, "
          f"alpha=1e3 -> {np.linalg.norm(big.coef_):.6f} "
          f"(ratio={slope_ratio:.2e})")
    print(f"  |Δintercept|={delta_intercept:.3e}, "
          f"|big.intercept - logit(mean)|="
          f"{abs(big.intercept_ - target_intercept):.3e}")
    check(
        "large alpha leaves intercept unregularised",
        delta_intercept < 1e-2 and abs(big.intercept_ - target_intercept) < 1e-2,
        f"|Δintercept|={delta_intercept:.3e}",
    )
    check(
        "large alpha shrinks slopes",
        slope_ratio < 1e-2,
        f"||coef|| ratio={slope_ratio:.3e}",
    )
    return {
        "base_intercept": float(base.intercept_),
        "big_intercept": float(big.intercept_),
        "logit_mean": target_intercept,
        "slope_ratio": slope_ratio,
        "delta_intercept": float(delta_intercept),
    }


def main() -> int:
    print(f"project root: {ROOT}")
    print(f"python: {sys.version.split()[0]}, statsmodels: {sm.__version__}")
    synthetic_check()
    real_features_check()
    intercept_regularisation_check()
    failed = [item for item in CHECKS if not item[1]]
    print(f"\n=== summary: {len(CHECKS) - len(failed)}/{len(CHECKS)} checks passed ===")
    if failed:
        for name, _passed, detail in failed:
            print(f"  FAILED: {name} ({detail})")
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
