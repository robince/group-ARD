"""Agreement with scikit-learn's BayesianRidge and ARDRegression.

prior='Ridge' is the same model and algorithm as BayesianRidge, and prior='ARD'
(or one group per feature) is the same as ARDRegression, so they should agree to
round-off, including when stopped early.
"""

import numpy as np
import pytest
import sklearn
from numpy.testing import assert_allclose
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ARDRegression, BayesianRidge

from groupard import GroupARDRegression

SKLEARN_VERSION = tuple(int(part) for part in sklearn.__version__.split(".")[:2])



def ridge_covariance(X, alpha, lam):
    """(alpha X'X + lam I)^{-1} from a full SVD of X, accurate for n < p."""
    _, sv, Vt = np.linalg.svd(X, full_matrices=True)
    eig = np.zeros(X.shape[1])
    eig[: sv.size] = sv**2
    return (Vt.T / (alpha * eig + lam)) @ Vt


pytestmark = pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")


def _problem(n_samples, n_features, seed=0, noise=0.3):
    rng = np.random.RandomState(seed)
    X = rng.randn(n_samples, n_features) + 2.0
    coef = np.zeros(n_features)
    coef[:3] = [1.5, -2.0, 0.5]
    y = X @ coef + noise * rng.randn(n_samples) + 3.0
    return X, y


@pytest.mark.parametrize("max_iter", [1, 5, 300])
@pytest.mark.parametrize("fit_intercept", [True, False])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("shape", [(100, 8), (30, 60)])
def test_ridge_prior_matches_bayesian_ridge(max_iter, fit_intercept, weighted, shape):
    if weighted and SKLEARN_VERSION < (1, 7):
        pytest.skip("BayesianRidge counted rows, not total weight, before 1.7")
    X, y = _problem(*shape)
    sw = np.random.RandomState(1).uniform(0.5, 3.0, shape[0]) if weighted else None
    kw = dict(max_iter=max_iter, compute_score=True, fit_intercept=fit_intercept)
    ref = BayesianRidge(**kw).fit(X, y, sample_weight=sw)
    est = GroupARDRegression(prior="Ridge", **kw).fit(X, y, sample_weight=sw)
    assert est.n_iter_ == ref.n_iter_
    assert_allclose(est.coef_, ref.coef_, rtol=1e-8, atol=1e-11)
    assert_allclose(est.intercept_, ref.intercept_, rtol=1e-8, atol=1e-10)
    assert_allclose(est.alpha_, ref.alpha_, rtol=1e-8)
    assert_allclose(est.lambda_, ref.lambda_, rtol=1e-8)
    ref_sigma = ref.sigma_
    if SKLEARN_VERSION < (1, 7) and shape[0] < shape[1]:
        # BayesianRidge's sigma_ was wrong for n < p before 1.7; use the posterior
        # covariance under its fitted hyperparameters instead.
        assert sw is None
        ref_sigma = ridge_covariance(X - ref.X_offset_, ref.alpha_, ref.lambda_)
    assert_allclose(est.sigma_, ref_sigma, rtol=1e-8, atol=1e-13)
    # BayesianRidge's final score pairs the previous coef_ with the new residual.
    assert_allclose(est.scores_[:-1], ref.scores_[:-1], rtol=1e-8)
    X_test = X[:5] + 1.0
    mean, std = est.predict(X_test, return_std=True)
    ref_mean, ref_std = ref.predict(X_test, return_std=True)
    assert_allclose(mean, ref_mean, rtol=1e-8)
    # Before 1.9, BayesianRidge did not centre X for return_std; compare with
    # the centred formula on its fitted posterior, and directly from 1.9 on.
    Xc = X_test - ref.X_offset_
    expected = np.sqrt(1 / ref.alpha_ + np.einsum("ij,jk,ik->i", Xc, ref_sigma, Xc))
    assert_allclose(std, expected, rtol=1e-8)
    if SKLEARN_VERSION >= (1, 9):
        assert_allclose(std, ref_std, rtol=1e-8)


@pytest.mark.parametrize("max_iter", [1, 5, 300])
@pytest.mark.parametrize("fit_intercept", [True, False])
@pytest.mark.parametrize("shape", [(100, 8), (30, 60)])
def test_ard_prior_matches_ard_regression(max_iter, fit_intercept, shape):
    X, y = _problem(*shape, seed=2)
    kw = dict(max_iter=max_iter, fit_intercept=fit_intercept)
    ref = ARDRegression(**kw).fit(X, y)
    est = GroupARDRegression(prior="ARD", **kw).fit(X, y)
    # For n < p, ARDRegression's Woodbury update is less accurate: on the
    # 30 x 60 uncentred case, its coef_ is 6e-6 from the exact (40-digit)
    # posterior mean at its own hyperparameters, ours 2e-14. That fit nearly
    # interpolates (alpha_ ~ 1e3), so the residual, and hence alpha_, amplify
    # the difference further. Hence the looser rtol for n < p.
    rtol = 1e-8 if shape[0] > shape[1] else 1e-4
    assert est.n_iter_ == ref.n_iter_
    assert_allclose(est.active_mask_, ref.lambda_ < ref.threshold_lambda)
    assert_allclose(est.coef_, ref.coef_, rtol=rtol, atol=1e-9)
    assert_allclose(est.intercept_, ref.intercept_, rtol=rtol, atol=1e-9)
    assert_allclose(est.alpha_, ref.alpha_, rtol=rtol)
    assert_allclose(est.lambda_, ref.lambda_, rtol=rtol)
    scale = np.abs(ref.sigma_).max()
    assert_allclose(est.sigma_, ref.sigma_, rtol=rtol, atol=rtol * 1e-2 * scale)
    if not fit_intercept:
        # ARDRegression does not centre X for return_std (BayesianRidge does,
        # and so do we), so the two agree only without an intercept.
        _, std = est.predict(X[:5], return_std=True)
        _, ref_std = ref.predict(X[:5], return_std=True)
        assert_allclose(std, ref_std, rtol=rtol)


def test_one_group_per_feature_is_ard():
    X, y = _problem(60, 10, seed=3)
    ard = GroupARDRegression(prior="ARD").fit(X, y)
    grp = GroupARDRegression(groups=np.arange(10) * 7).fit(X, y)
    assert_allclose(grp.coef_, ard.coef_)
    assert_allclose(grp.alpha_, ard.alpha_)


def test_single_group_without_pruning_is_ridge():
    X, y = _problem(60, 10, seed=4)
    ridge = GroupARDRegression(prior="Ridge").fit(X, y)
    grp = GroupARDRegression(groups=np.zeros(10)).fit(X, y)
    assert grp.active_mask_.all()
    assert_allclose(grp.coef_, ridge.coef_)
    assert_allclose(grp.alpha_, ridge.alpha_)
    assert_allclose(grp.sigma_, ridge.sigma_)


def test_parity_runs_hit_the_iteration_limit():
    # Guard against the early-stopping cases above silently converging.
    X, y = _problem(100, 8)
    with pytest.warns(ConvergenceWarning):
        GroupARDRegression(prior="Ridge", max_iter=1).fit(X, y)


def _log_objective(X, y, lam, alpha, active, hyper=(1e-6,) * 4):
    """Log evidence plus log hyperprior of the ARD model, computed directly."""
    alpha_1, alpha_2, lambda_1, lambda_2 = hyper
    n = len(y)
    Xa, d = X[:, active], lam[active]
    C = np.eye(n) / alpha + (Xa / d) @ Xa.T
    evidence = -0.5 * (n * np.log(2 * np.pi) + np.linalg.slogdet(C)[1]
                       + y @ np.linalg.solve(C, y))
    prior = np.sum(lambda_1 * np.log(d) - lambda_2 * d) + alpha_1 * np.log(alpha) - alpha_2 * alpha
    return evidence + prior


def test_ard_scores_follow_the_evidence_formula():
    # ARDRegression scores after updating the hyperparameters but before
    # recomputing the posterior, so scores_ cannot be compared with it; check
    # the first and final entries against a direct evidence computation instead.
    X, y = _problem(60, 12, seed=5)
    X, y = X - X.mean(axis=0), y - y.mean()
    est = GroupARDRegression(prior="ARD", compute_score=True, fit_intercept=False).fit(X, y)
    assert 0 < est.active_mask_.sum() < X.shape[1]  # pruning happened
    lam0 = np.ones(X.shape[1])
    alpha0 = 1.0 / (np.var(y) + np.finfo(np.float64).eps)
    assert_allclose(est.scores_[0], _log_objective(X, y, lam0, alpha0, lam0 > 0), rtol=1e-10)
    assert_allclose(
        est.scores_[-1], _log_objective(X, y, est.lambda_, est.alpha_, est.active_mask_),
        rtol=1e-10,
    )
