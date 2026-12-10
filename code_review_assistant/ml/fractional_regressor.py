"""Fractional logistic regression for the conditional (Hurdle) model component.

Production-ready sklearn-compatible estimator for *fractional* binary targets
``y in [0, 1]`` (e.g. the fraction of AI-attributed lines in a file).  The Hurdle
model component 2 trains it only on positive objects (``y > 0``) and predicts

    r(x) = E[Y | Y > 0, x] = sigmoid(x @ coef_ + intercept_) in (0, 1).

Objective (mean fractional binary cross-entropy + L2 on the slopes):

    loss = mean(logaddexp(0, z) - y * z) + alpha / 2 * ||coef||^2,
    z = X @ coef + intercept.

The intercept is NOT penalised (``alpha`` applies to the slopes only).  The loss is
computed from the logits, so it is numerically stable for extreme ``y`` (0, 1,
1e-6, 1-1e-6) and large ``|z|``.  The gradient is analytic and optimisation uses
``scipy.optimize.minimize(method="L-BFGS-B", jac=True)`` with a deterministic
zero start.

The class is sklearn-native: ``BaseEstimator`` / ``RegressorMixin``,
``get_params`` / ``set_params`` / ``clone``, ``Pipeline``, ``GridSearchCV``,
pickle/joblib.  statsmodels is *not* a runtime dependency.  The research-only
:meth:`FractionalLogisticRegressor.inference` method provides model-based and HC0
sandwich standard errors for notebooks / reports; it is not used by the service.

Design note: this estimator is the production artefact; statsmodels GLM(Binomial)
with fractional endog is used only as an independent mathematical cross-check in
``training/verify_fractional_vs_statsmodels.py``.
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.utils.validation import check_is_fitted

__all__ = ["FractionalLogisticRegressor"]

# Keeps ``predict`` strictly inside (0, 1) even when ``sigmoid`` rounds to 0/1.
_TINY = float(np.finfo(np.float64).eps)


class FractionalLogisticRegressor(RegressorMixin, BaseEstimator):
    """Fractional logistic regression (quasi-binomial MLE via L-BFGS-B).

    Parameters
    ----------
    alpha : float, default=0.0
        L2 penalty strength for the slopes (objective is a *mean* loss, so the
        penalty is ``alpha / 2 * ||coef||^2`` on the mean scale).  The intercept
        is never penalised.  In :meth:`inference` the penalised curvature enters
        the *summed* information matrix as ``n_samples * alpha`` to match this
        mean-scale objective.
    fit_intercept : bool, default=True
        Whether to estimate an intercept term.
    max_iter : int, default=1000
        Maximum number of L-BFGS-B iterations.
    tol : float, default=1e-8
        L-BFGS-B ``gtol`` tolerance.  Use ``1e-10`` for research-grade agreement
        with statsmodels.
    store_fit_data : bool, default=False
        Research convenience only.  When ``True`` the training targets are kept
        in ``_fit_y`` so that ``inference(X)`` can be called without passing
        ``y``.  The production default ``False`` keeps the fitted artefact free
        of training labels/data; calling ``inference(X)`` without ``y`` then
        raises a clear ``ValueError``.

    Attributes
    ----------
    coef_ : ndarray of shape (n_features,)
        Fitted slope coefficients.
    intercept_ : float
        Fitted intercept (``0.0`` when ``fit_intercept=False``).
    n_features_in_ : int
        Number of features seen during fit.
    n_iter_ : int
        Number of L-BFGS-B iterations performed.
    converged : bool
        ``True`` when the optimiser reported success.
    message_ : str
        Optimiser status message (diagnostics only).
    loss_ : float
        Final penalised objective value (mean BCE + L2 penalty).
    bce_ : float
        Final mean fractional binary cross-entropy (unpenalised part).
    n_samples_ : int
        Number of training samples.
    """

    def __init__(
        self,
        alpha: float = 0.0,
        fit_intercept: bool = True,
        max_iter: int = 1000,
        tol: float = 1e-8,
        store_fit_data: bool = False,
    ) -> None:
        self.alpha = alpha
        self.fit_intercept = fit_intercept
        self.max_iter = max_iter
        self.tol = tol
        self.store_fit_data = store_fit_data

    # ------------------------------------------------------------------ helpers
    def _validate_params(self) -> None:
        if not np.isfinite(self.alpha) or self.alpha < 0.0:
            raise ValueError("alpha must be a finite value >= 0")
        if not isinstance(self.fit_intercept, (bool, np.bool_)):
            raise TypeError("fit_intercept must be a boolean")
        if int(self.max_iter) <= 0:
            raise ValueError("max_iter must be a positive integer")
        if not np.isfinite(self.tol) or self.tol <= 0.0:
            raise ValueError("tol must be a finite value > 0")
        if not isinstance(self.store_fit_data, (bool, np.bool_)):
            raise TypeError("store_fit_data must be a boolean")

    def _validate_X(self, X, *, fit: bool) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be a 2-dimensional array")
        if X.shape[0] == 0:
            raise ValueError("X must contain at least one sample")
        if X.shape[1] == 0:
            raise ValueError("X must contain at least one feature")
        if not np.all(np.isfinite(X)):
            raise ValueError("X contains NaN or infinite values")
        if (
            not fit
            and hasattr(self, "n_features_in_")
            and X.shape[1] != self.n_features_in_
        ):
            raise ValueError(
                f"X has {X.shape[1]} features, but this estimator was "
                f"fitted with {self.n_features_in_} features"
            )
        return X

    @staticmethod
    def _validate_y(y) -> np.ndarray:
        y = np.asarray(y, dtype=float).ravel()
        if y.size == 0:
            raise ValueError("y must contain at least one sample")
        if not np.all(np.isfinite(y)):
            raise ValueError("y contains NaN or infinite values")
        if np.any(y < 0.0) or np.any(y > 1.0):
            raise ValueError("y must be in the [0, 1] interval")
        return y

    def _design(self, X: np.ndarray) -> np.ndarray:
        if self.fit_intercept:
            return np.column_stack([np.ones(X.shape[0]), X])
        return X

    def _loss_and_grad(
        self, beta: np.ndarray, design: np.ndarray, y: np.ndarray
    ) -> tuple[float, np.ndarray]:
        """Mean fractional BCE + L2 (slopes only) and its analytic gradient.

        Per-sample loss is ``logaddexp(0, z) - y * z`` with ``z = X @ beta``,
        computed in the logit domain so it stays stable for y in {0, 1} and
        large |z|.
        """
        n = design.shape[0]
        eta = design @ beta
        # mean(log(1 + exp(z)) - y*z) == mean(logaddexp(0, z) - y*z)
        loss = float(np.mean(np.logaddexp(0.0, eta) - y * eta))
        mu = expit(eta)
        grad = design.T @ (mu - y) / n
        if self.alpha > 0.0:
            k0 = 1 if self.fit_intercept else 0
            loss += 0.5 * self.alpha * float(beta[k0:] @ beta[k0:])
            grad[k0:] += self.alpha * beta[k0:]
        return loss, grad

    # --------------------------------------------------------------------- API
    def fit(self, X, y):
        """Fit the fractional logistic model by penalised maximum likelihood."""
        self._validate_params()
        X = self._validate_X(X, fit=True)
        y = self._validate_y(y)
        if X.shape[0] != y.shape[0]:
            raise ValueError(
                f"X and y have inconsistent numbers of samples: "
                f"{X.shape[0]} != {y.shape[0]}"
            )
        design = self._design(X)
        beta0 = np.zeros(design.shape[1], dtype=float)
        result = minimize(
            self._loss_and_grad,
            beta0,
            args=(design, y),
            jac=True,
            method="L-BFGS-B",
            options={
                "maxiter": int(self.max_iter),
                "gtol": float(self.tol),
                "ftol": 1e-15,
                "maxls": 50,
            },
        )
        beta = np.asarray(result.x, dtype=float)
        if not np.all(np.isfinite(beta)):
            raise RuntimeError("optimiser produced non-finite coefficients")
        if self.fit_intercept:
            self.intercept_ = float(beta[0])
            self.coef_ = beta[1:].copy()
        else:
            self.intercept_ = 0.0
            self.coef_ = beta.copy()
        self.n_features_in_ = X.shape[1]
        self.n_samples_ = X.shape[0]
        # Research-only convenience: production default False keeps the fitted
        # artefact free of training labels/data.  Cleared on every refit.
        self._fit_y = y.copy() if self.store_fit_data else None
        self.n_iter_ = int(getattr(result, "nit", 0))
        self.converged = bool(result.success)
        self.message_ = str(result.message)
        loss, _grad = self._loss_and_grad(beta, design, y)
        self.loss_ = float(loss)
        self.bce_ = self._mean_bce(beta, design, y)
        if not self.converged:
            warnings.warn(
                "FractionalLogisticRegressor failed to converge "
                f"after {self.n_iter_} iterations: {self.message_}",
                ConvergenceWarning,
                stacklevel=2,
            )
        return self

    def _mean_bce(self, beta: np.ndarray, design: np.ndarray, y: np.ndarray) -> float:
        eta = design @ beta
        return float(np.mean(np.logaddexp(0.0, eta) - y * eta))

    def decision_function(self, X) -> np.ndarray:
        """Linear predictor ``X @ coef_ + intercept_``."""
        check_is_fitted(self, "coef_")
        X = self._validate_X(X, fit=False)
        return X @ self.coef_ + self.intercept_

    def predict(self, X) -> np.ndarray:
        """Predicted conditional mean ``sigmoid(z)``, strictly inside (0, 1)."""
        eta = self.decision_function(X)
        return np.clip(expit(eta), _TINY, 1.0 - _TINY)

    def predict_proba(self, X) -> np.ndarray:
        """Convenience two-column ``[1 - p, p]`` matrix (alias, not required)."""
        p = self.predict(X)
        return np.column_stack([1.0 - p, p])

    # ------------------------------------------------------- research inference
    def inference(self, X, y=None, cov_type: str = "HC0") -> dict:
        """Research-only standard errors (model-based and HC0 sandwich).

        Not used by the production service (it is deliberately kept outside the
        service code path; statsmodels is not required here either).

        Covariance convention: the fitted objective is a *mean* BCE plus
        ``alpha / 2 * ||coef||^2``.  Its Hessian scaled to a sum over samples is
        ``X' W X + n_samples * alpha * diag(0, 1, ..., 1)``; that matrix is used
        as the information matrix ``I``, with ``cov_model = I^-1`` and
        ``cov_hc0 = I^-1 [X' diag((y - mu)^2) X] I^-1``.  For ``alpha == 0`` the
        scale is irrelevant and the result equals the unpenalised Fisher
        information used by statsmodels.

        When ``y``
        is omitted, the training targets stored at ``fit`` time are used (only
        when the estimator was fitted with ``store_fit_data=True``), which
        supports the concise research form ``est.inference(X, cov_type="HC0")``;
        pass ``y`` explicitly to compute standard errors for other rows.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Feature matrix (same feature order as during fit).
        y : array-like of shape (n_samples,), optional
            Fractional targets in [0, 1].  Required unless the estimator was
            fitted with ``store_fit_data=True`` and ``X`` has the training shape.
        cov_type : {"HC0", "model", "both"}, default="HC0"
            Which standard errors to return under the ``bse`` key; both sets are
            always computed and reported.

        Returns
        -------
        dict
            ``params`` (intercept first), ``se_model``, ``se_hc0``, ``bse``
            (selected by ``cov_type``), ``cov_model``, ``cov_hc0``,
            ``z``/``pvalues``/``conf_int`` for the selected covariance.
        """
        check_is_fitted(self, "coef_")
        if cov_type not in ("HC0", "model", "both"):
            raise ValueError("cov_type must be one of {'HC0', 'model', 'both'}")
        X = self._validate_X(X, fit=False)
        if y is None:
            y = getattr(self, "_fit_y", None) if self.store_fit_data else None
            if y is None:
                if self.store_fit_data:
                    raise ValueError(
                        "y is required when X has a different number of rows "
                        "than the training data"
                    )
                raise ValueError(
                    "y is required for inference(): pass the fractional targets "
                    "explicitly or fit with store_fit_data=True (research "
                    "convenience; production default stores no training data)"
                )
            if y.shape[0] != X.shape[0]:
                raise ValueError(
                    "y is required when X has a different number of rows than "
                    "the training data"
                )
        y = self._validate_y(y)
        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y have inconsistent numbers of samples")
        design = self._design(X)
        params = (
            np.concatenate([[self.intercept_], self.coef_])
            if self.fit_intercept
            else self.coef_.copy()
        )
        eta = design @ params
        mu = expit(eta)
        info = design.T @ (design * (mu * (1.0 - mu))[:, None])
        k0 = 1 if self.fit_intercept else 0
        if self.alpha > 0.0:
            # fit() minimises a *mean* loss; the summed information matrix of
            # that objective carries n_samples * alpha on the penalised slopes.
            penalty = np.zeros(design.shape[1])
            penalty[k0:] = self.alpha * design.shape[0]
            info = info + np.diag(penalty)
        info_inv = np.linalg.pinv(info)
        meat = design.T @ (design * ((y - mu) ** 2)[:, None])
        cov_model = info_inv
        cov_hc0 = info_inv @ meat @ info_inv
        se_model = np.sqrt(np.clip(np.diag(cov_model), 0.0, None))
        se_hc0 = np.sqrt(np.clip(np.diag(cov_hc0), 0.0, None))
        cov = cov_hc0 if cov_type in ("HC0", "both") else cov_model
        se = se_hc0 if cov_type in ("HC0", "both") else se_model
        z = np.divide(params, se, out=np.full_like(params, np.nan), where=se > 0)
        pvalues = 2.0 * norm.sf(np.abs(z))
        return {
            "params": params.copy(),
            "se_model": se_model,
            "se_hc0": se_hc0,
            "bse": se.copy(),
            "cov_model": cov_model,
            "cov_hc0": cov_hc0,
            "cov": cov.copy(),
            "z": z,
            "pvalues": pvalues,
            "conf_int": np.column_stack([params - 1.96 * se, params + 1.96 * se]),
            "cov_type": "HC0" if cov_type in ("HC0", "both") else "model",
        }
