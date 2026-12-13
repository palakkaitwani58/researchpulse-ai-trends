"""§6 model configuration. Fits use synthetic data only."""
import warnings

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from .. import config as C
from .. import models


def _xy(seed=0, n=540, p=15):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    y = (X @ rng.normal(size=p) + rng.normal(size=n) > 0.8).astype(int)
    return X, y


def test_lr_is_l2_with_strength_equivalent_to_C_1():
    """Protocol: L2, C = 1.0, lbfgs, max_iter 2000. In scikit-learn 1.10 `C` is deprecated;
    `alpha = 1/C` is documented as giving the same results and L2 is l1_ratio = 0."""
    est = models.build_estimator(models.Method("LR", "classifier", "T"))[-1]
    p = est.get_params()
    assert p["alpha"] == 1.0 and p["l1_ratio"] == 0.0 and p["solver"] == "lbfgs"
    assert p["max_iter"] == 2000
    X, y = _xy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        old = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000).fit(X, y)
    new = LogisticRegression(**C.LR_PARAMS).fit(X, y)
    assert np.array_equal(old.coef_, new.coef_) and np.array_equal(old.intercept_, new.intercept_)
    np.testing.assert_array_equal(old.predict_proba(X), new.predict_proba(X))


def test_lr_objective_is_l2_penalised_logloss():
    """Fitted coefficients satisfy the stationarity condition of
    sum(logloss) + 0.5 * ||w||^2 (C = 1, intercept unpenalised)."""
    X, y = _xy(1)
    m = LogisticRegression(**{**C.LR_PARAMS}, tol=1e-10).fit(X, y)
    pr = m.predict_proba(X)[:, 1]
    grad_w = X.T @ (pr - y) + m.coef_[0]
    grad_b = np.sum(pr - y)
    assert np.abs(grad_w).max() < 1e-5 and abs(grad_b) < 1e-5


def test_other_hyperparameters_unchanged():
    rf = models.build_estimator(models.Method("RF", "classifier", "T"))[-1].get_params()
    assert (rf["n_estimators"], rf["min_samples_leaf"], rf["max_features"], rf["n_jobs"]) == (300, 5, 0.5, 1)
    hgb = models.build_estimator(models.Method("HGB", "classifier", "T"))[-1].get_params()
    assert (hgb["max_depth"], hgb["learning_rate"], hgb["max_iter"], hgb["min_samples_leaf"],
            hgb["l2_regularization"], hgb["early_stopping"]) == (3, 0.05, 200, 20, 1.0, False)
    ridge = models.build_estimator(models.Method("Ridge", "regressor", "T"))[-1].get_params()
    np.testing.assert_allclose(ridge["alphas"], np.logspace(-2, 3, 20))
