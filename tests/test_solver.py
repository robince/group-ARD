"""Tests for the NumPy/SciPy solver in groupard._solver."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from groupard import IterationState, fit_group_ard


def _centred_problem(n_samples, n_features, n_informative=3, seed=0, noise=0.5):
    rng = np.random.RandomState(seed)
    X = rng.randn(n_samples, n_features)
    y = X[:, :n_informative] @ rng.randn(n_informative) + noise * rng.randn(n_samples)
    return X - X.mean(axis=0), y - y.mean()


def _groups(n_features, size):
    return np.arange(n_features) // size


def _log_objective(X, y, groups, group_lambda, alpha, hyper):
    """Log evidence plus log hyperprior, computed directly in observation space."""
    alpha_1, alpha_2, lambda_1, lambda_2 = hyper
    n = X.shape[0]
    d = group_lambda[groups]
    C = np.eye(n) / alpha + (X / d) @ X.T
    _, logdet = np.linalg.slogdet(C)
    evidence = -0.5 * (n * np.log(2 * np.pi) + logdet + y @ np.linalg.solve(C, y))
    present = np.unique(groups)
    prior = np.sum(lambda_1 * np.log(group_lambda[present]) - lambda_2 * group_lambda[present])
    prior += alpha_1 * np.log(alpha) - alpha_2 * alpha
    return evidence + prior


@pytest.mark.parametrize("solver", ["primal", "dual"])
@pytest.mark.parametrize("shape", [(60, 12), (15, 40)])
@pytest.mark.parametrize("max_iter", [1, 2, 5])
def test_outputs_are_the_posterior_under_returned_hyperparameters(solver, shape, max_iter):
    X, y = _centred_problem(*shape)
    groups = _groups(shape[1], 3)
    res = fit_group_ard(X, y, groups, max_iter=max_iter, solver=solver)
    act = res.active
    Xa = X[:, act]
    precision = res.alpha * Xa.T @ Xa + np.diag(res.group_lambda[groups[act]])
    sigma = np.linalg.inv(precision)
    assert_allclose(res.sigma, sigma, rtol=1e-7, atol=1e-12)
    assert_allclose(res.coef[act], res.alpha * sigma @ Xa.T @ y, rtol=1e-7, atol=1e-10)
    assert np.all(res.coef[~act] == 0.0)


@pytest.mark.parametrize("shape", [(80, 30), (30, 80)])
@pytest.mark.parametrize("design", ["independent", "duplicated", "correlated"])
def test_primal_and_dual_agree(shape, design):
    n, p = shape
    rng = np.random.RandomState(1)
    X = rng.randn(n, p)
    if design == "duplicated":
        X[:, 1] = X[:, 0]
    elif design == "correlated":
        X[:, 1:4] = X[:, [0]] + 1e-3 * rng.randn(n, 3)
    y = X[:, :5] @ rng.randn(5) + rng.randn(n)
    X, y = X - X.mean(axis=0), y - y.mean()
    groups = _groups(p, 5)
    kw = dict(max_iter=10, tol=0.0, compute_score=True)
    a = fit_group_ard(X, y, groups, solver="primal", **kw)
    b = fit_group_ard(X, y, groups, solver="dual", **kw)
    assert_allclose(a.coef, b.coef, rtol=1e-6, atol=1e-8)
    assert_allclose(a.group_lambda, b.group_lambda, rtol=1e-6)
    assert_allclose(a.alpha, b.alpha, rtol=1e-8)
    assert_allclose(a.sigma, b.sigma, rtol=1e-6, atol=1e-10)
    assert_allclose(a.scores, b.scores, rtol=1e-8)


def test_auto_solver_matches_primal():
    X, y = _centred_problem(30, 80, seed=2)
    groups = _groups(80, 4)
    a = fit_group_ard(X, y, groups, solver="auto", max_iter=20, tol=0.0)
    b = fit_group_ard(X, y, groups, solver="primal", max_iter=20, tol=0.0)
    assert_allclose(a.coef, b.coef, rtol=1e-6, atol=1e-8)


def test_score_equals_direct_objective():
    X, y = _centred_problem(40, 9, seed=3)
    groups = _groups(9, 3)
    hyper = (1e-6, 1e-6, 1e-6, 1e-6)
    res = fit_group_ard(X, y, groups, prune=False, max_iter=4, compute_score=True)
    assert res.scores.shape == (res.n_iter + 1,)
    expected = _log_objective(X, y, groups, res.group_lambda, res.alpha, hyper)
    assert_allclose(res.scores[-1], expected, rtol=1e-10)


def test_converged_solution_is_stationary():
    # MacKay's updates are fixed points of the log objective in log-precision
    # coordinates, so its gradient there should vanish at convergence.
    rng = np.random.RandomState(4)
    X = rng.randn(80, 9)
    y = X @ rng.randn(9) + 0.5 * rng.randn(80)
    X, y = X - X.mean(axis=0), y - y.mean()
    groups = _groups(9, 3)
    hyper = (1e-3, 1e-3, 1e-3, 1e-3)
    res = fit_group_ard(
        X, y, groups, prune=False, max_iter=5000, tol=1e-12,
        alpha_1=hyper[0], alpha_2=hyper[1], lambda_1=hyper[2], lambda_2=hyper[3],
    )
    assert res.converged
    h = 1e-5
    for g in range(3):
        up, down = res.group_lambda.copy(), res.group_lambda.copy()
        up[g] *= np.exp(h)
        down[g] *= np.exp(-h)
        grad = (
            _log_objective(X, y, groups, up, res.alpha, hyper)
            - _log_objective(X, y, groups, down, res.alpha, hyper)
        ) / (2 * h)
        assert abs(grad) < 1e-4
    a = res.alpha
    grad = (
        _log_objective(X, y, groups, res.group_lambda, a * np.exp(h), hyper)
        - _log_objective(X, y, groups, res.group_lambda, a * np.exp(-h), hyper)
    ) / (2 * h)
    assert abs(grad) < 1e-4


def test_badly_scaled_columns_are_scale_equivariant():
    # A rank-truncating pseudo-inverse dropped the small-scale column (C7).
    rng = np.random.RandomState(5)
    X = rng.randn(100, 3)
    y = X @ np.array([1.0, -1.0, 0.5]) + 0.1 * rng.randn(100)
    X, y = X - X.mean(axis=0), y - y.mean()
    scales = np.array([1e-6, 1.0, 1e6])
    kw = dict(threshold_lambda=np.inf, lambda_1=0.0, lambda_2=0.0, tol=1e-12, max_iter=500)
    ref = fit_group_ard(X, y, np.arange(3), **kw)
    res = fit_group_ard(X * scales, y, np.arange(3), **kw)
    assert res.active.all()
    assert_allclose(res.coef * scales, ref.coef, rtol=1e-6)


def test_everything_pruned():
    X, _ = _centred_problem(30, 6)
    res = fit_group_ard(X, np.zeros(30), _groups(6, 2))
    assert not res.active.any()
    assert np.all(res.coef == 0.0)
    assert res.sigma.shape == (0, 0)


def test_no_pruning_keeps_all_features():
    X, _ = _centred_problem(30, 6)
    y = np.random.RandomState(6).randn(30)
    res = fit_group_ard(X, y - y.mean(), np.zeros(6, dtype=int), prune=False)
    assert res.active.all()
    assert res.sigma.shape == (6, 6)


def test_callback_receives_each_iteration():
    X, y = _centred_problem(50, 6)
    states = []
    res = fit_group_ard(X, y, _groups(6, 2), callback=states.append)
    assert [s.iteration for s in states] == list(range(1, res.n_iter + 1))
    assert all(isinstance(s, IterationState) for s in states)
    assert_allclose(states[-1].group_lambda, res.group_lambda)


def test_reports_non_convergence():
    X, y = _centred_problem(50, 6)
    res = fit_group_ard(X, y, _groups(6, 2), max_iter=2, tol=0.0)
    assert res.n_iter == 2
    assert not res.converged


def test_n_eff_scales_noise_precision_update():
    # Duplicating every row is the same as doubling n_eff with sqrt(2)-scaled rows.
    X, y = _centred_problem(40, 6)
    groups = _groups(6, 2)
    dup = fit_group_ard(np.vstack([X, X]), np.r_[y, y], groups, tol=1e-10, max_iter=500)
    s = np.sqrt(2.0)
    wtd = fit_group_ard(s * X, s * y, groups, n_eff=80, tol=1e-10, max_iter=500)
    assert_allclose(wtd.coef, dup.coef, rtol=1e-8, atol=1e-12)
    assert_allclose(wtd.alpha, dup.alpha, rtol=1e-8)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(groups=np.zeros(5, dtype=int)), "groups"),
        (dict(groups=np.zeros(6)), "groups"),
        (dict(groups=-np.ones(6, dtype=int)), "non-negative"),
        (dict(solver="qr"), "solver"),
        (dict(max_iter=0), "max_iter"),
    ],
)
def test_invalid_arguments(kwargs, match):
    X, y = _centred_problem(20, 6)
    args = dict(groups=_groups(6, 2))
    args.update(kwargs)
    with pytest.raises(ValueError, match=match):
        fit_group_ard(X, y, **args)
