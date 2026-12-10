"""Tests for the production fractional logistic regressor ."""

from __future__ import annotations

import io
import pickle
import unittest
import warnings

import joblib
import numpy as np
from scipy.special import expit, logit
from sklearn.base import clone, is_regressor
from sklearn.exceptions import ConvergenceWarning, NotFittedError
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils import get_tags

from code_review_assistant.ml.fractional_regressor import FractionalLogisticRegressor

try:  # statsmodels is a research-only cross-check, absent from the project venv
    import statsmodels.api as sm

    HAS_STATSMODELS = True
except ImportError:  # pragma: no cover - exercised in the project .venv
    sm = None
    HAS_STATSMODELS = False


def beta_fractional_data(n=4000, p=5, phi=25.0, seed=42, beta=None):
    """Continuous fractional y in (0, 1) with E[y | X] = sigmoid(beta0 + X beta_)."""
    rng = np.random.default_rng(seed)
    if beta is None:
        beta = np.array([-0.3, 1.1, -0.8, 0.6, 0.4, -0.5][: p + 1])
    X = rng.normal(size=(n, p))
    mu = expit(beta[0] + X @ beta[1:])
    a = np.clip(mu * phi, 1e-3, None)
    b = np.clip((1.0 - mu) * phi, 1e-3, None)
    y = rng.beta(a, b)
    return X, y, beta


class GradientTests(unittest.TestCase):
    def test_analytic_gradient_matches_finite_differences(self):
        rng = np.random.default_rng(0)
        n, p = 300, 4
        X = rng.normal(size=(n, p))
        y = rng.random(n)
        for alpha in (0.0, 1e-3, 0.5):
            est = FractionalLogisticRegressor(alpha=alpha)
            design = np.column_stack([np.ones(n), X])
            theta = rng.normal(size=p + 1)
            loss, grad = est._loss_and_grad(theta, design, y)
            self.assertTrue(np.isfinite(loss))
            eps = 1e-6
            numeric = np.empty_like(theta)
            for j in range(theta.size):
                step = np.zeros_like(theta)
                step[j] = eps
                plus, _ = est._loss_and_grad(theta + step, design, y)
                minus, _ = est._loss_and_grad(theta - step, design, y)
                numeric[j] = (plus - minus) / (2.0 * eps)
            np.testing.assert_allclose(grad, numeric, rtol=1e-5, atol=1e-7)

    def test_intercept_is_not_penalised_in_gradient(self):
        rng = np.random.default_rng(1)
        n, p = 200, 3
        X = rng.normal(size=(n, p))
        y = rng.random(n)
        est = FractionalLogisticRegressor(alpha=7.0)
        design = np.column_stack([np.ones(n), X])
        theta = rng.normal(size=p + 1)
        _loss, grad = est._loss_and_grad(theta, design, y)
        mu = expit(design @ theta)
        expected_intercept_grad = float(np.mean(mu - y))
        self.assertAlmostEqual(
            float(grad[0]), expected_intercept_grad, places=12
        )
        # Slopes do carry the L2 term: gradient -= analytic BCE grad only.
        bce_grad = design.T @ (mu - y) / n
        np.testing.assert_allclose(grad[1:], bce_grad[1:] + 7.0 * theta[1:])


class FitTests(unittest.TestCase):
    def test_recovers_known_coefficients(self):
        X, y, beta = beta_fractional_data(n=6000, p=5, seed=3)
        est = FractionalLogisticRegressor(alpha=0.0, tol=1e-10).fit(X, y)
        self.assertTrue(est.converged)
        self.assertGreater(est.n_iter_, 0)
        params = np.concatenate([[est.intercept_], est.coef_])
        self.assertLess(float(np.max(np.abs(params - beta))), 0.08)
        self.assertLess(float(np.sqrt(np.mean((params - beta) ** 2))), 0.03)
        pred = est.predict(X)
        self.assertGreater(float(np.corrcoef(pred, y)[0, 1]), 0.9)

    def test_extreme_targets_are_finite_and_bounded(self):
        rng = np.random.default_rng(2)
        n = 400
        X = rng.normal(size=(n, 3))
        labels = rng.binomial(1, 0.4, size=n).astype(float)
        y = labels.copy()
        y[:10] = 0.0
        y[10:20] = 1.0
        y[20:30] = 1e-6
        y[30:40] = 1.0 - 1e-6
        est = FractionalLogisticRegressor(alpha=1e-4, tol=1e-8).fit(X, y)
        self.assertTrue(np.isfinite(est.loss_))
        self.assertTrue(np.all(np.isfinite(est.coef_)))
        self.assertTrue(np.isfinite(est.intercept_))
        pred = est.predict(X)
        self.assertTrue(np.all(pred > 0.0))
        self.assertTrue(np.all(pred < 1.0))

    def test_predictions_strictly_bounded_for_huge_linear_predictor(self):
        X = np.array([[1e6, -1e6], [-1e6, 1e6], [1e6, 1e6]])
        y = np.array([1.0, 0.0, 1.0])
        est = FractionalLogisticRegressor(alpha=1e-3).fit(X, y)
        pred = est.predict(X)
        self.assertTrue(np.all(pred > 0.0))
        self.assertTrue(np.all(pred < 1.0))
        self.assertTrue(np.all(np.isfinite(pred)))
        self.assertTrue(np.all(np.isfinite(est.decision_function(X))))

    def test_large_alpha_does_not_shrink_intercept(self):
        rng = np.random.default_rng(4)
        n = 3000
        X = rng.normal(size=(n, 3))
        y = rng.binomial(1, 0.3, size=n).astype(float)
        base = FractionalLogisticRegressor(alpha=0.0, tol=1e-10).fit(X, y)
        big = FractionalLogisticRegressor(alpha=1e3, tol=1e-10).fit(X, y)
        self.assertLess(abs(big.intercept_ - base.intercept_), 1e-2)
        self.assertLess(
            abs(big.intercept_ - float(logit(y.mean()))), 1e-2
        )
        self.assertLess(float(np.linalg.norm(big.coef_)), 1e-2)

    def test_fit_without_intercept(self):
        X, y, _beta = beta_fractional_data(n=1000, p=3, seed=5)
        est = FractionalLogisticRegressor(
            alpha=0.0, fit_intercept=False, tol=1e-10
        ).fit(X, y)
        self.assertEqual(est.intercept_, 0.0)
        self.assertEqual(est.coef_.shape, (3,))
        self.assertEqual(est.predict(X).shape, (1000,))

    def test_deterministic_repeated_fits(self):
        X, y, _beta = beta_fractional_data(n=800, p=4, seed=6)
        first = FractionalLogisticRegressor(alpha=1e-3).fit(X, y)
        second = FractionalLogisticRegressor(alpha=1e-3).fit(X, y)
        np.testing.assert_array_equal(first.coef_, second.coef_)
        self.assertEqual(first.intercept_, second.intercept_)
        self.assertEqual(first.n_iter_, second.n_iter_)

    def test_convergence_warning_when_max_iter_too_small(self):
        X, y, _beta = beta_fractional_data(n=1000, p=4, seed=7)
        with self.assertWarns(ConvergenceWarning):
            est = FractionalLogisticRegressor(max_iter=1).fit(X, y)
        self.assertFalse(est.converged)
        self.assertTrue(est.message_)

    def test_diagnostics_attributes(self):
        X, y, _beta = beta_fractional_data(n=500, p=3, seed=8)
        est = FractionalLogisticRegressor(alpha=1e-3, tol=1e-10).fit(X, y)
        for attribute in ("coef_", "intercept_", "n_iter_", "converged",
                          "message_", "loss_", "bce_", "n_features_in_",
                          "n_samples_"):
            self.assertTrue(hasattr(est, attribute), attribute)
        self.assertEqual(est.n_features_in_, 3)
        self.assertEqual(est.n_samples_, 500)
        self.assertTrue(np.isfinite(est.loss_))
        # penalty is non-negative: penalised loss >= unpenalised BCE
        self.assertGreaterEqual(est.loss_ + 1e-12, est.bce_)


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.est = FractionalLogisticRegressor()
        self.X = np.array([[0.0, 1.0], [1.0, 0.0], [0.5, 0.5]])
        self.y = np.array([0.1, 0.9, 0.4])

    def test_invalid_X(self):
        with self.assertRaises(ValueError):
            self.est.fit(np.array([0.1, 0.2, 0.3]), self.y)
        bad = self.X.copy()
        bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            self.est.fit(bad, self.y)
        with self.assertRaises(ValueError):
            self.est.fit(np.empty((0, 2)), np.array([]))
        with self.assertRaises(ValueError):
            self.est.fit(np.empty((3, 0)), self.y)

    def test_invalid_y(self):
        for bad_y in (
            np.array([0.1, 1.2, 0.4]),
            np.array([-0.1, 0.5, 0.4]),
            np.array([0.1, np.nan, 0.4]),
        ):
            with self.assertRaises(ValueError):
                self.est.fit(self.X, bad_y)

    def test_length_mismatch(self):
        with self.assertRaises(ValueError):
            self.est.fit(self.X, np.array([0.1, 0.2]))
        self.est.fit(self.X, self.y)
        with self.assertRaises(ValueError):
            self.est.inference(self.X, np.array([0.1, 0.2]))

    def test_invalid_params(self):
        with self.assertRaises(ValueError):
            FractionalLogisticRegressor(alpha=-1.0).fit(self.X, self.y)
        with self.assertRaises(ValueError):
            FractionalLogisticRegressor(max_iter=0).fit(self.X, self.y)
        with self.assertRaises(ValueError):
            FractionalLogisticRegressor(tol=0.0).fit(self.X, self.y)
        with self.assertRaises((ValueError, TypeError)):
            FractionalLogisticRegressor(fit_intercept="yes").fit(self.X, self.y)
        with self.assertRaises((ValueError, TypeError)):
            FractionalLogisticRegressor(store_fit_data="yes").fit(self.X, self.y)

    def test_predict_before_fit(self):
        with self.assertRaises(NotFittedError):
            self.est.predict(self.X)

    def test_predict_feature_mismatch(self):
        self.est.fit(self.X, self.y)
        with self.assertRaises(ValueError):
            self.est.predict(np.zeros((2, 3)))

    def test_invalid_cov_type(self):
        self.est.fit(self.X, self.y)
        with self.assertRaises(ValueError):
            self.est.inference(self.X, self.y, cov_type="cluster")


class SklearnIntegrationTests(unittest.TestCase):
    def test_sklearn_recognizes_estimator_as_regressor(self):
        # sklearn >= 1.6 exposes tags through get_tags(); the old
        # _estimator_type / _get_tags() API is gone in scikit-learn 1.9.1.
        est = FractionalLogisticRegressor()
        self.assertTrue(is_regressor(est))
        self.assertEqual(get_tags(est).estimator_type, "regressor")
        pipe = Pipeline([("clf", est)])
        self.assertTrue(is_regressor(pipe))
        self.assertEqual(get_tags(pipe).estimator_type, "regressor")

    def test_regressor_scoring_path_works(self):
        X, y, _beta = beta_fractional_data(n=400, p=3, seed=18)
        est = FractionalLogisticRegressor(alpha=1e-3).fit(X, y)
        # RegressorMixin.score -> R^2; must be a finite number for finite data
        score = est.score(X, y)
        self.assertTrue(np.isfinite(score))

    def test_gridsearchcv_uses_regression_scoring(self):
        X, y, _beta = beta_fractional_data(n=300, p=3, seed=21)
        search = GridSearchCV(
            FractionalLogisticRegressor(max_iter=200),
            {"alpha": [0.0, 1e-3]},
            cv=3,
        )
        search.fit(X, y)
        # default scoring for a regressor is R^2, not accuracy
        self.assertTrue(np.isfinite(float(search.best_score_)))
        self.assertIn("alpha", search.best_params_)

    def test_clone_and_params(self):
        est = FractionalLogisticRegressor(alpha=0.25, tol=1e-6, max_iter=50)
        params = est.get_params()
        self.assertEqual(params["alpha"], 0.25)
        self.assertEqual(params["tol"], 1e-6)
        self.assertEqual(params["max_iter"], 50)
        cloned = clone(est)
        self.assertEqual(cloned.get_params(), params)
        cloned.set_params(alpha=0.5)
        self.assertEqual(cloned.alpha, 0.5)
        self.assertEqual(est.alpha, 0.25)

    def test_pipeline_and_gridsearch_with_groups(self):
        X, y, _beta = beta_fractional_data(n=900, p=4, seed=9)
        groups = np.repeat(np.arange(60), 15)
        pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("regressor", FractionalLogisticRegressor(max_iter=200)),
            ]
        )
        grid = {"regressor__alpha": [0.0, 1e-3, 1e-2]}
        search = GridSearchCV(
            pipe,
            grid,
            cv=GroupKFold(n_splits=3),
            scoring="neg_mean_absolute_error",
            n_jobs=1,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            search.fit(X, y, groups=groups)
        self.assertIn(search.best_params_["regressor__alpha"], grid["regressor__alpha"])
        pred = search.best_estimator_.predict(X)
        self.assertEqual(pred.shape, (900,))
        self.assertTrue(np.all(pred > 0.0) and np.all(pred < 1.0))
        self.assertGreater(search.best_score_, -1.0)

    def test_pickle_and_joblib_round_trip(self):
        X, y, _beta = beta_fractional_data(n=300, p=3, seed=10)
        est = FractionalLogisticRegressor(alpha=1e-3).fit(X, y)
        expected = est.predict(X)
        loaded = pickle.loads(pickle.dumps(est))
        np.testing.assert_allclose(loaded.predict(X), expected, rtol=0, atol=0)
        buffer = io.BytesIO()
        joblib.dump(est, buffer)
        buffer.seek(0)
        loaded_joblib = joblib.load(buffer)
        np.testing.assert_allclose(loaded_joblib.predict(X), expected, rtol=0, atol=0)

    def test_predict_proba_alias(self):
        X, y, _beta = beta_fractional_data(n=200, p=3, seed=11)
        est = FractionalLogisticRegressor().fit(X, y)
        proba = est.predict_proba(X)
        self.assertEqual(proba.shape, (200, 2))
        np.testing.assert_allclose(proba.sum(axis=1), 1.0)
        np.testing.assert_allclose(proba[:, 1], est.predict(X))
        self.assertGreaterEqual(est.score(X, y), -1.0)


class InferenceTests(unittest.TestCase):
    def test_penalised_curvature_uses_mean_objective_scale(self):
        X, y, _beta = beta_fractional_data(n=500, p=3, seed=19)
        alpha = 1e-2
        est = FractionalLogisticRegressor(alpha=alpha, tol=1e-10).fit(X, y)
        result = est.inference(X, y)
        n = X.shape[0]
        design = np.column_stack([np.ones(n), X])
        mu = expit(design @ result["params"])
        weights = mu * (1.0 - mu)
        info = design.T @ (design * weights[:, None])
        info[1:, 1:] += n * alpha * np.eye(X.shape[1])
        cov_model = np.linalg.inv(info)
        meat = design.T @ (design * ((y - mu) ** 2)[:, None])
        cov_hc0 = cov_model @ meat @ cov_model
        np.testing.assert_allclose(
            result["se_model"], np.sqrt(np.diag(cov_model)), rtol=1e-10, atol=0
        )
        np.testing.assert_allclose(
            result["se_hc0"], np.sqrt(np.diag(cov_hc0)), rtol=1e-10, atol=0
        )
        # the pre-fix scale (alpha instead of n_samples * alpha) must differ
        wrong_info = info.copy()
        wrong_info[1:, 1:] -= (n - 1.0) * alpha * np.eye(X.shape[1])
        wrong_inv = np.linalg.inv(wrong_info)
        wrong_hc0 = np.sqrt(np.diag(wrong_inv @ meat @ wrong_inv))
        self.assertFalse(np.allclose(result["se_hc0"], wrong_hc0, rtol=1e-3))

    def test_unpenalised_hc0_unchanged_by_penalty_scale_fix(self):
        X, y, _beta = beta_fractional_data(n=400, p=3, seed=20)
        est = FractionalLogisticRegressor(alpha=0.0, tol=1e-10).fit(X, y)
        result = est.inference(X, y)
        n = X.shape[0]
        design = np.column_stack([np.ones(n), X])
        mu = expit(design @ result["params"])
        info = design.T @ (design * (mu * (1.0 - mu))[:, None])
        cov_model = np.linalg.inv(info)
        meat = design.T @ (design * ((y - mu) ** 2)[:, None])
        cov_hc0 = cov_model @ meat @ cov_model
        np.testing.assert_allclose(
            result["se_hc0"], np.sqrt(np.diag(cov_hc0)), rtol=1e-10, atol=0
        )
        self.assertGreater(float(np.min(result["se_model"])), 0.0)

    def test_inference_returns_model_and_sandwich_se(self):
        X, y, _beta = beta_fractional_data(n=800, p=4, seed=12)
        est = FractionalLogisticRegressor(alpha=0.0, tol=1e-10).fit(X, y)
        result = est.inference(X, y)
        self.assertEqual(result["params"].shape, (5,))
        self.assertEqual(result["params"][0], est.intercept_)
        np.testing.assert_allclose(result["params"][1:], est.coef_)
        for key in ("se_model", "se_hc0", "bse", "cov_model", "cov_hc0",
                    "pvalues", "conf_int"):
            self.assertIn(key, result)
            self.assertTrue(np.all(np.isfinite(np.asarray(result[key]))))
        self.assertGreater(float(np.min(result["se_hc0"])), 0.0)
        np.testing.assert_allclose(result["bse"], result["se_hc0"])
        model = est.inference(X, y, cov_type="model")
        np.testing.assert_allclose(model["bse"], result["se_model"])
        both = est.inference(X, y, cov_type="both")
        np.testing.assert_allclose(both["bse"], result["se_hc0"])

    def test_inference_without_explicit_y_uses_training_targets(self):
        X, y, _beta = beta_fractional_data(n=400, p=3, seed=14)
        est = FractionalLogisticRegressor(
            alpha=0.0, tol=1e-10, store_fit_data=True
        ).fit(X, y)
        implicit = est.inference(X)
        explicit = est.inference(X, y)
        np.testing.assert_array_equal(implicit["bse"], explicit["bse"])
        np.testing.assert_array_equal(implicit["params"], explicit["params"])
        with self.assertRaises(ValueError):
            est.inference(X[:10])  # different row count: y must be passed

    def test_production_default_does_not_store_training_data(self):
        X, y, _beta = beta_fractional_data(n=300, p=3, seed=16)
        est = FractionalLogisticRegressor(alpha=0.0).fit(X, y)
        self.assertIsNone(est._fit_y)
        with self.assertRaises(ValueError) as context:
            est.inference(X)
        self.assertIn("store_fit_data", str(context.exception))
        # explicit targets still work for a production-fitted artefact
        result = est.inference(X, y)
        self.assertTrue(np.all(np.isfinite(result["bse"])))

    def test_refit_clears_stored_training_data(self):
        X, y, _beta = beta_fractional_data(n=200, p=2, seed=17)
        est = FractionalLogisticRegressor(store_fit_data=True).fit(X, y)
        self.assertIsNotNone(est._fit_y)
        est.set_params(store_fit_data=False).fit(X, y)
        self.assertIsNone(est._fit_y)

    def test_inference_without_intercept(self):
        X, y, _beta = beta_fractional_data(n=300, p=3, seed=15)
        est = FractionalLogisticRegressor(
            alpha=0.0, fit_intercept=False, tol=1e-10
        ).fit(X, y)
        result = est.inference(X, y)
        self.assertEqual(result["params"].shape, (3,))
        np.testing.assert_allclose(result["params"], est.coef_)
        self.assertTrue(np.all(np.isfinite(result["se_hc0"])))


@unittest.skipUnless(HAS_STATSMODELS, "statsmodels is not installed (research-only)")
class StatsmodelsEquivalenceTests(unittest.TestCase):
    def test_params_predictions_and_hc0_agree_with_statsmodels(self):
        X, y, _beta = beta_fractional_data(n=3000, p=4, seed=13)
        ours = FractionalLogisticRegressor(alpha=0.0, tol=1e-10).fit(X, y)
        design = np.column_stack([np.ones(X.shape[0]), X])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            results = sm.GLM(y, design, family=sm.families.Binomial()).fit(
                maxiter=200, tol=1e-10
            )
        self.assertEqual([str(w.message) for w in caught], [])
        ours_params = np.concatenate([[ours.intercept_], ours.coef_])
        np.testing.assert_allclose(ours_params, np.asarray(results.params), atol=1e-5)
        np.testing.assert_allclose(
            ours.predict(X), np.asarray(results.predict(design)), atol=1e-6
        )
        robust_sm = sm.GLM(y, design, family=sm.families.Binomial()).fit(
            maxiter=200, tol=1e-10, cov_type="HC0"
        )
        robust_ours = ours.inference(X, y, cov_type="HC0")
        np.testing.assert_allclose(
            robust_ours["se_hc0"], np.asarray(robust_sm.bse), atol=1e-5
        )
        np.testing.assert_allclose(
            robust_ours["se_model"],
            np.asarray(results.bse),
            atol=1e-5,
        )


if __name__ == "__main__":
    unittest.main()
