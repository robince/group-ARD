"""Regression tests for defects found in the 0.1.0 review.

Each test is tagged with its finding ID from IMPLEMENTATION_PLAN.md
(R = REVIEW.md, C = CODEX_REVIEW.md). Tests for defects that are not fixed yet are
marked ``xfail(strict=True)``; the fixing change removes the marker.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from sklearn.base import is_regressor

from groupard import GroupARDRegression

xfail_unfixed = pytest.mark.xfail(strict=True, reason="defect not fixed yet")


def _data(n_samples=100, n_features=6, seed=0, noise=0.3):
    rng = np.random.RandomState(seed)
    X = rng.randn(n_samples, n_features)
    coef = np.zeros(n_features)
    coef[:3] = [1.5, -2.0, 0.5]
    y = X @ coef + noise * rng.randn(n_samples) + 3.0
    return X, y


@xfail_unfixed
@pytest.mark.parametrize("max_iter", [2, 3])
def test_pruning_on_final_iteration_does_not_crash(max_iter):
    # R2/C2: sigma_ was assembled from the pre-pruning covariance.
    rng = np.random.RandomState(0)
    X = rng.randn(30, 15)
    y = X[:, :3] @ rng.randn(3) + rng.randn(30)
    GroupARDRegression(prior="ARD", max_iter=max_iter).fit(X, y)


@xfail_unfixed
@pytest.mark.parametrize("max_iter", [1, 2])
def test_posterior_matches_reported_hyperparameters(max_iter):
    # R2/C2: coef_ and sigma_ must be the posterior under the returned alpha_, lambda_.
    X, y = _data()
    est = GroupARDRegression(prior="Ridge", max_iter=max_iter).fit(X, y)
    Xc = X - X.mean(axis=0)
    yc = y - y.mean()
    sigma = np.linalg.inv(est.alpha_ * Xc.T @ Xc + np.diag(est.lambda_))
    coef = est.alpha_ * sigma @ Xc.T @ yc
    assert_allclose(est.sigma_, sigma, rtol=1e-8, atol=1e-12)
    assert_allclose(est.coef_, coef, rtol=1e-8, atol=1e-12)


@xfail_unfixed
def test_sample_weight_two_equals_duplicated_rows():
    # R3/C4: sample weights are frequency weights.
    X, y = _data(seed=1)
    groups = [0, 0, 1, 1, 2, 2]
    dup = GroupARDRegression(groups=groups, tol=1e-10, max_iter=1000)
    dup.fit(np.vstack([X, X]), np.r_[y, y])
    wtd = GroupARDRegression(groups=groups, tol=1e-10, max_iter=1000)
    wtd.fit(X, y, sample_weight=np.full(len(y), 2.0))
    assert_allclose(wtd.alpha_, dup.alpha_, rtol=1e-6)
    assert_allclose(wtd.coef_, dup.coef_, rtol=1e-6, atol=1e-9)


@xfail_unfixed
def test_zero_weight_rows_have_no_effect():
    # C4: rows with zero weight must not change the fit.
    X, y = _data(n_samples=20, seed=2)
    rng = np.random.RandomState(3)
    X_extra = np.vstack([X, rng.randn(200, X.shape[1])])
    y_extra = np.r_[y, rng.randn(200)]
    sw = np.r_[np.ones(20), np.zeros(200)]
    ref = GroupARDRegression(prior="ARD", tol=1e-10, max_iter=1000).fit(X, y)
    est = GroupARDRegression(prior="ARD", tol=1e-10, max_iter=1000)
    est.fit(X_extra, y_extra, sample_weight=sw)
    assert_allclose(est.alpha_, ref.alpha_, rtol=1e-6)
    assert_allclose(est.coef_, ref.coef_, rtol=1e-6, atol=1e-9)


@xfail_unfixed
def test_constant_target():
    # R4/C5: 1 / var(y) was infinite for constant y.
    X, _ = _data()
    est = GroupARDRegression(prior="ARD").fit(X, np.full(X.shape[0], 4.0))
    assert_allclose(est.coef_, 0.0, atol=1e-8)
    assert_allclose(est.predict(X), 4.0)


@xfail_unfixed
def test_string_group_labels():
    # R5: labels were cast to int.
    X, y = _data()
    est = GroupARDRegression(groups=list("aabbcc")).fit(X, y)
    assert_allclose(est.groups_, [0, 0, 1, 1, 2, 2])


@xfail_unfixed
def test_fractional_group_labels_are_not_merged():
    # R5/C: 0.5 was truncated to 0 and merged with group 0.
    X, y = _data()
    est = GroupARDRegression(groups=[0, 0.5, 1, 1, 2, 2]).fit(X, y)
    assert len(np.unique(est.groups_)) == 4


@xfail_unfixed
def test_is_a_regressor_with_score():
    # R7/C6: LinearModel does not provide RegressorMixin.
    X, y = _data()
    est = GroupARDRegression(prior="ARD")
    assert is_regressor(est)
    assert est.fit(X, y).score(X, y) > 0.9


@xfail_unfixed
def test_sets_n_features_in():
    # R7/C6
    X, y = _data()
    assert GroupARDRegression(prior="ARD").fit(X, y).n_features_in_ == X.shape[1]


@xfail_unfixed
def test_badly_scaled_feature_does_not_remove_others():
    # C7: pinvh's relative eigenvalue cutoff discarded well-scaled predictive
    # features when one column was on a much smaller scale. With flat hyperpriors
    # the fit should be equivariant to rescaling a column.
    rng = np.random.RandomState(5)
    X = rng.randn(100, 3)
    y = X @ np.array([1.0, -1.0, 0.5]) + 0.1 * rng.randn(100)
    scales = np.array([1e-8, 1.0, 1.0])
    kw = dict(prior="ARD", lambda_1=0.0, lambda_2=0.0, tol=1e-12, max_iter=500)
    ref = GroupARDRegression(**kw).fit(X, y)
    est = GroupARDRegression(**kw).fit(X * scales, y)
    assert_allclose(est.coef_ * scales, ref.coef_, rtol=1e-6)
