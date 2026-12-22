"""Tests for the NumPy/SciPy solver in groupard._solver."""

import warnings

import numpy as np
import pytest
import sklearn
from numpy.testing import assert_allclose
from sklearn.linear_model import ARDRegression, BayesianRidge

import groupard._solver as solver_module
from groupard import IterationState, fit_group_ard

EPS = np.finfo(np.float64).eps
SKLEARN_VERSION = tuple(int(part) for part in sklearn.__version__.split(".")[:2])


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
@pytest.mark.parametrize("max_iter", [1, 2, 3, 4, 5])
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
    # Each iteration is accurate to about eps * cond; the fixed-point iteration
    # can amplify that, more so for nearly collinear columns.
    rtol = 1e-10 if design == "independent" and n > p else 1e-6
    assert_allclose(a.coef, b.coef, rtol=rtol, atol=rtol * 1e-2)
    assert_allclose(a.group_lambda, b.group_lambda, rtol=rtol)
    assert_allclose(a.alpha, b.alpha, rtol=rtol)
    assert_allclose(a.sigma, b.sigma, rtol=rtol, atol=rtol * 1e-4)
    assert_allclose(a.scores, b.scores, rtol=rtol)


@pytest.mark.parametrize("shape", [(80, 30), (30, 80)])
@pytest.mark.parametrize("design", ["independent", "duplicated", "correlated"])
def test_primal_and_dual_agree_at_fixed_hyperparameters(shape, design):
    # One iteration, so differences reflect factorisation accuracy rather than
    # amplification by the fixed-point iteration.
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
    kw = dict(max_iter=1, compute_score=True, prune=False)
    a = fit_group_ard(X, y, groups, solver="primal", **kw)
    b = fit_group_ard(X, y, groups, solver="dual", **kw)
    assert_allclose(a.coef, b.coef, rtol=1e-9, atol=1e-12)
    assert_allclose(a.group_lambda, b.group_lambda, rtol=1e-9)
    assert_allclose(a.sigma, b.sigma, rtol=1e-9, atol=1e-13)
    assert_allclose(a.scores, b.scores, rtol=1e-10)


@pytest.mark.parametrize("shape", [(80, 30), (30, 80)])
def test_svd_path_matches_cholesky_path(shape, monkeypatch):
    X, y = _centred_problem(*shape, seed=7)
    groups = _groups(shape[1], 3)
    kw = dict(max_iter=8, tol=0.0, compute_score=True)
    ref = fit_group_ard(X, y, groups, **kw)
    monkeypatch.setattr(solver_module, "_SVD_THRESHOLD_ITER", 0.0)
    monkeypatch.setattr(solver_module, "_SVD_THRESHOLD_FINAL", 0.0)
    res = fit_group_ard(X, y, groups, **kw)
    assert_allclose(res.coef, ref.coef, rtol=1e-9, atol=1e-12)
    assert_allclose(res.sigma, ref.sigma, rtol=1e-9, atol=1e-14)
    assert_allclose(res.alpha, ref.alpha, rtol=1e-9)
    assert_allclose(res.scores, ref.scores, rtol=1e-9)


def test_auto_switches_from_dual_to_primal_and_caches_gram(monkeypatch):
    # One group per feature on a sparse problem prunes from 60 features to
    # fewer than 30, so "auto" must move from the dual to the primal form.
    X, y = _centred_problem(30, 60, seed=2)
    calls = []
    for name in ("_posterior_primal", "_posterior_dual", "_posterior_svd"):
        original = getattr(solver_module, name)

        def wrapper(*args, _name=name, _original=original, **kwargs):
            calls.append(_name)
            return _original(*args, **kwargs)

        monkeypatch.setattr(solver_module, name, wrapper)
    gram_builds = []
    original_get = solver_module._ActiveCache.get

    def counting_get(self, X_, idx):
        if self.idx is None:
            gram_builds.append(idx.size)
        return original_get(self, X_, idx)

    monkeypatch.setattr(solver_module._ActiveCache, "get", counting_get)
    res = fit_group_ard(X, y, np.arange(60), max_iter=50)
    assert calls[0] == "_posterior_dual"
    assert "_posterior_primal" in calls
    first_primal = calls.index("_posterior_primal")
    assert set(calls[first_primal:]) == {"_posterior_primal"}
    assert len(gram_builds) == 1 and gram_builds[0] <= X.shape[0]
    assert res.active.sum() <= X.shape[0]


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
        (dict(n_eff=0.0), "n_eff"),
        (dict(lambda_init=0.0), "lambda_init"),
        (dict(alpha_init=-1.0), "alpha_init"),
        (dict(lambda_1=-1.0), "lambda_1"),
        (dict(tol=-1.0), "tol"),
    ],
)
def test_invalid_arguments(kwargs, match):
    X, y = _centred_problem(20, 6)
    args = dict(groups=_groups(6, 2))
    args.update(kwargs)
    with pytest.raises(ValueError, match=match):
        fit_group_ard(X, y, **args)


def test_pruning_on_the_final_iteration_gives_consistent_outputs():
    rng = np.random.RandomState(0)
    X = rng.randn(30, 15)
    y = X[:, :3] @ rng.randn(3) + rng.randn(30)
    X, y = X - X.mean(axis=0), y - y.mean()
    states = []
    res = fit_group_ard(X, y, np.arange(15), max_iter=2, callback=states.append)
    assert states[-1].active.sum() < states[-2].active.sum()  # pruned at the end
    act = res.active
    sigma = np.linalg.inv(res.alpha * X[:, act].T @ X[:, act] + np.diag(res.group_lambda[act]))
    assert_allclose(res.sigma, sigma, rtol=1e-8)
    assert_allclose(res.coef[act], res.alpha * sigma @ X[:, act].T @ y, rtol=1e-8)


def test_residual_is_accurate_when_nearly_zero():
    rng = np.random.RandomState(8)
    X = rng.randn(200, 5)
    y = X @ rng.randn(5) + 1e-7 * rng.randn(200)
    X, y = X - X.mean(axis=0), y - y.mean()
    states = []
    # A large alpha_init makes the first posterior nearly the least-squares fit,
    # while keeping alpha * trace(Z'Z) below the SVD threshold.
    fit_group_ard(
        X, y, np.arange(5), max_iter=1, threshold_lambda=np.inf, alpha_init=1e4,
        solver="primal", callback=states.append,
    )
    resid = y - X @ states[0].coef
    assert states[0].rss < 1e-6 * (y @ y)  # the cancellation-prone regime
    assert_allclose(states[0].rss, resid @ resid, rtol=1e-6)


@pytest.mark.parametrize("solver", ["primal", "dual"])
def test_constant_target_with_duplicated_columns(solver):
    # The rescaled matrix is ~2**56 * ones, which swamps the identity term.
    X = np.tile([[1.0, 1.0], [-1.0, -1.0]], (2, 1))
    res = fit_group_ard(X, np.zeros(4), np.arange(2), solver=solver)
    assert np.all(res.coef == 0.0)
    assert np.isfinite(res.alpha) and res.alpha > 0


def test_extreme_scale_posterior_variances_are_accurate():
    A = 2.0**30
    X = np.array([[A, 0.0, 0.0], [0.0, A, 0.0]])
    res = fit_group_ard(
        X, np.array([A, A]), np.arange(3), alpha_init=1.0, alpha_1=1.0, alpha_2=1.0,
        prune=False, max_iter=1,
    )
    lam = res.group_lambda
    exact = np.array([1 / (lam[0] + res.alpha * A**2), 1 / (lam[1] + res.alpha * A**2), 1 / lam[2]])
    assert_allclose(np.diag(res.sigma), exact, rtol=1e-10, atol=0.0)
    x = np.array([A, 0.0, 0.0])
    assert_allclose(x @ res.sigma @ x, A**2 * exact[0], rtol=1e-10, atol=0.0)


@pytest.mark.parametrize("n_eff", [0.1, 1.0])
def test_fractional_frequency_weights_keep_alpha_positive(n_eff):
    rng = np.random.RandomState(9)
    X = rng.randn(10, 4)
    y = X @ rng.randn(4) + 0.1 * rng.randn(10)
    X, y = X - X.mean(axis=0), y - y.mean()
    w = np.sqrt(n_eff / 10)  # equal weights summing to n_eff
    states = []
    res = fit_group_ard(w * X, w * y, np.arange(4), n_eff=n_eff, callback=states.append)
    assert all(s.alpha > 0 for s in states)
    assert np.isfinite(res.alpha) and res.alpha > 0
    assert np.all(np.isfinite(res.sigma))


def test_default_alpha_init_is_inverse_variance():
    X, y = _centred_problem(40, 6, seed=10)
    y = 1e-9 * y  # small enough that misplacing eps would change the start
    groups = _groups(6, 2)
    default = fit_group_ard(X, y, groups, max_iter=3, compute_score=True)
    explicit = fit_group_ard(
        X, y, groups, max_iter=3, compute_score=True, alpha_init=1.0 / (y @ y / 40 + EPS)
    )
    assert_allclose(default.scores, explicit.scores, rtol=1e-12)
    assert_allclose(default.coef, explicit.coef, rtol=1e-12)


def _zero_column_problem():
    rng = np.random.RandomState(11)
    X = np.c_[rng.randn(20, 2), np.zeros(20)]
    y = X[:, 0] + 0.1 * rng.randn(20)
    return X - X.mean(axis=0), y - y.mean()


@pytest.mark.parametrize("lambda_2", [0.0, 1e-6, 1.0])
def test_zero_column_with_flat_shape_prior_has_boundary_optimum(lambda_2):
    # With lambda_1 = 0 an all-zero column gives a group objective that is flat
    # (lambda_2 = 0) or increasing as its precision goes to 0, so there is no
    # finite optimum: it is reported at the boundary (0) and removed.
    X, y = _zero_column_problem()
    groups = np.arange(3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = fit_group_ard(X, y, groups, lambda_1=0.0, lambda_2=lambda_2, prune=False)
    assert res.group_lambda[2] == 0.0
    assert not res.active[2] and res.active[0]
    assert not np.any(np.isnan(res.group_lambda))
    hyper = (1e-6, 1e-6, 0.0, lambda_2)
    lam = res.group_lambda.copy()
    lam[2] = 1.0
    at_one = _log_objective(X, y, groups, lam, res.alpha, hyper)
    lam[2] = 0.5
    at_half = _log_objective(X, y, groups, lam, res.alpha, hyper)
    if lambda_2 > 0:
        assert at_half > at_one
    else:
        assert_allclose(at_half, at_one, rtol=1e-12)


@pytest.mark.parametrize("svd", [False, True])
def test_zero_column_with_default_hyperprior_stays_at_prior_mode(svd, monkeypatch):
    # With lambda_1 > 0 the zero column's precision settles at the hyperprior
    # mode lambda_1 / lambda_2, it stays active, and its coefficient is exactly 0,
    # in the SVD form as well.
    if svd:
        monkeypatch.setattr(solver_module, "_SVD_THRESHOLD_ITER", 0.0)
        monkeypatch.setattr(solver_module, "_SVD_THRESHOLD_FINAL", 0.0)
    X, y = _zero_column_problem()
    res = fit_group_ard(X, y, np.arange(3), prune=False)
    assert res.active[2]
    assert res.coef[2] == 0.0
    assert_allclose(res.group_lambda[2], 1.0)
    assert_allclose(res.sigma[2, 2], 1.0, rtol=1e-12)


def test_overflowing_input_raises_clear_error():
    X = np.array([[-1e155], [1e155]])
    with pytest.raises(ValueError, match="Rescale"):
        fit_group_ard(X, np.array([-1.0, 1.0]), np.array([0]))


def test_non_finite_input_raises():
    X = np.array([[np.nan], [1.0]])
    with pytest.raises(ValueError, match="finite"):
        fit_group_ard(X, np.array([-1.0, 1.0]), np.array([0]))


def test_empty_model_noise_precision_is_its_optimum():
    X = np.array([[-1.0], [1.0]])
    y = np.array([-1.0, 1.0])
    res = fit_group_ard(X, y, np.array([0]), threshold_lambda=0.1)
    assert not res.active.any() and res.converged
    assert_allclose(res.alpha, (2 + 2e-6) / (2 + 2e-6))


def test_callback_state_is_read_only():
    X, y = _centred_problem(50, 6)
    states = []
    fit_group_ard(X, y, _groups(6, 2), max_iter=2, callback=states.append)
    for name in ("coef", "group_lambda", "active"):
        with pytest.raises(ValueError):
            getattr(states[0], name)[0] = 0


@pytest.mark.parametrize("shape", [(100, 8), (30, 60)])
@pytest.mark.parametrize("max_iter", [1, 3, 300])
def test_single_group_without_pruning_matches_bayesian_ridge(shape, max_iter):
    X, y = _centred_problem(*shape, seed=12)
    br = BayesianRidge(max_iter=max_iter, compute_score=True, fit_intercept=False).fit(X, y)
    res = fit_group_ard(
        X, y, np.zeros(shape[1], dtype=int), prune=False, max_iter=max_iter,
        alpha_init=1.0 / (np.var(y) + EPS), compute_score=True,
    )
    assert res.n_iter == br.n_iter_
    assert_allclose(res.coef, br.coef_, rtol=1e-9, atol=1e-12)
    assert_allclose(res.alpha, br.alpha_, rtol=1e-9)
    assert_allclose(res.group_lambda[0], br.lambda_, rtol=1e-9)
    br_sigma = br.sigma_
    if SKLEARN_VERSION < (1, 7) and shape[0] < shape[1]:
        # BayesianRidge's sigma_ was wrong for n < p before 1.7; use the posterior
        # covariance from a full SVD of X under its fitted hyperparameters.
        _, sv, Vt = np.linalg.svd(X, full_matrices=True)
        eig = np.zeros(shape[1])
        eig[: sv.size] = sv**2
        br_sigma = (Vt.T / (br.alpha_ * eig + br.lambda_)) @ Vt
    assert_allclose(res.sigma, br_sigma, rtol=1e-9, atol=1e-14)
    # BayesianRidge's last score pairs the previous iteration's coef_ with the
    # final residual, so only the per-iteration scores are compared.
    assert_allclose(res.scores[:-1], br.scores_[:-1], rtol=1e-9)


@pytest.mark.parametrize("shape", [(100, 8), (30, 60)])
@pytest.mark.parametrize("max_iter", [1, 3, 300])
def test_one_group_per_feature_matches_ard_regression(shape, max_iter):
    X, y = _centred_problem(*shape, seed=13)
    ard = ARDRegression(max_iter=max_iter, fit_intercept=False).fit(X, y)
    res = fit_group_ard(
        X, y, np.arange(shape[1]), max_iter=max_iter, alpha_init=1.0 / (np.var(y) + EPS)
    )
    assert res.n_iter == ard.n_iter_
    keep = ard.lambda_ < ard.threshold_lambda
    assert_allclose(res.active, keep)
    # sklearn's Woodbury path (n < p) is less accurate than ours, hence rtol.
    assert_allclose(res.coef, ard.coef_, rtol=1e-6, atol=1e-9)
    assert_allclose(res.alpha, ard.alpha_, rtol=1e-6)
    assert_allclose(res.group_lambda, ard.lambda_, rtol=1e-6)
    assert_allclose(res.sigma, ard.sigma_, rtol=1e-6, atol=1e-12)


def test_wide_svd_covariance_is_accurate_off_axis():
    # The null-space part of the covariance must not be lost to cancellation,
    # or x' sigma x can even become negative.
    A = 2.0**30
    X = np.array([[A, 0.0, 2.0], [0.0, A, 0.0]])
    res = fit_group_ard(
        X, np.array([A, A]), np.arange(3), alpha_init=1.0, alpha_1=1.0, alpha_2=1.0,
        prune=False, max_iter=1,
    )
    c = A**2 / res.group_lambda[0] + 4 / res.group_lambda[2]
    x = X[0]
    assert_allclose(x @ res.sigma @ x, 1 / (res.alpha + 1 / c), rtol=1e-8, atol=0.0)
    assert np.linalg.eigvalsh(res.sigma).min() >= -1e-12 * np.abs(res.sigma).max()


@pytest.mark.parametrize("solver", ["primal", "dual"])
def test_tiny_scale_column_keeps_its_evidence(solver):
    # alpha ||z||^2 ~ 2**-59 is below eps; gamma must not round to zero.
    a = 2.0**-30
    res = fit_group_ard(
        np.array([[-a], [a]]), np.array([-1.0, 1.0]), np.array([0]), alpha_init=1.0,
        lambda_1=0.0, lambda_2=0.0, prune=False, max_iter=1, solver=solver,
    )
    assert res.active[0]
    assert_allclose(res.group_lambda[0], 0.5, rtol=1e-6)


def test_svd_residual_has_no_round_off_floor():
    A = 2.0**30
    X = A * np.array([[1.0, 1.0], [1.0, -1.0]])
    y = A * np.array([1.0, 2.0])
    post = solver_module._posterior_svd(X, y, np.ones(2), 1.0, False)
    assert_allclose(post.rss, y @ y / (1 + 2 * A**2) ** 2, rtol=1e-10, atol=0.0)


def test_callback_rss_matches_pruned_coefficients():
    X = np.array([[-1.0], [1.0]])
    y = np.array([-1.0, 1.0])
    states = []
    fit_group_ard(X, y, np.array([0]), threshold_lambda=0.1, callback=states.append)
    assert not states[0].active.any()
    resid = y - X @ states[0].coef
    assert_allclose(states[0].rss, resid @ resid)


def test_unsigned_group_codes():
    X, y = _centred_problem(20, 4)
    ref = fit_group_ard(X, y, np.array([0, 0, 1, 1]))
    res = fit_group_ard(X, y, np.array([0, 0, 1, 1], dtype=np.uint64))
    assert_allclose(res.coef, ref.coef)


@pytest.mark.parametrize("shape", [(80, 30), (30, 80)])
def test_sigma_factor_reproduces_sigma(shape):
    X, y = _centred_problem(*shape, seed=14)
    res = fit_group_ard(X, y, _groups(shape[1], 3))
    F = res.sigma_factor
    assert F.shape[1] == res.active.sum()
    assert_allclose(F.T @ F, res.sigma, rtol=1e-12, atol=1e-15)


def test_sigma_factor_resolves_variances_a_dense_matrix_cannot():
    # Sigma = 0.5 [[1 + f, f - 1], [f - 1, 1 + f]] with f ~ 2**-61: the dense
    # entries lose f, but the quadratic form along [1, 1] depends only on f.
    A = 2.0**30
    X = np.array([[A, A]])
    res = fit_group_ard(
        X, np.array([A]), np.zeros(2, dtype=int), alpha_init=1.0, lambda_init=1.0,
        alpha_1=1.0, alpha_2=1.0, prune=False, max_iter=1,
    )
    lam, alpha = res.group_lambda[0], res.alpha
    x = X[0]
    expected = 2 * A**2 / (lam + 2 * alpha * A**2)
    assert_allclose(np.sum((res.sigma_factor @ x) ** 2), expected, rtol=1e-8, atol=0.0)


@pytest.mark.parametrize("shape", [(40, 12), (12, 40)])
@pytest.mark.parametrize("design", ["independent", "duplicated", "correlated"])
def test_posterior_forms_agree_for_identical_hyperparameters(shape, design):
    n, p = shape
    rng = np.random.RandomState(15)
    X = rng.randn(n, p)
    if design == "duplicated":
        X[:, 1] = X[:, 0]
    elif design == "correlated":
        X[:, 1:4] = X[:, [0]] + 1e-3 * rng.randn(n, 3)
    y = X[:, :3] @ rng.randn(3) + rng.randn(n)
    X, y = X - X.mean(axis=0), y - y.mean()
    idx = np.arange(p)
    d = np.exp(rng.randn(p))
    alpha = 2.0
    gram = X.T @ X
    primal = solver_module._posterior_primal(X, y, idx, d, alpha, X.T @ y, y @ y, gram, True)
    dual = solver_module._posterior_dual(X, y, d, alpha)
    svd = solver_module._posterior_svd(X, y, d, alpha, True)
    sigma = np.linalg.inv(alpha * gram + np.diag(d))
    for post in (primal, dual, svd):
        assert_allclose(post.mu, alpha * sigma @ X.T @ y, rtol=1e-9, atol=1e-12)
        assert_allclose(post.gamma, 1 - d * np.diag(sigma), rtol=1e-9, atol=1e-12)
        resid = y - X @ post.mu
        assert_allclose(post.rss, resid @ resid, rtol=1e-9)
        assert_allclose(post.logdet_sigma, np.linalg.slogdet(sigma)[1], rtol=1e-10)
    for post in (primal, svd):
        F = post.sigma_factor
        assert_allclose(F.T @ F, sigma, rtol=1e-9, atol=1e-13)


def _near_interpolating(shape=(40, 120), alpha=1e10, seed=16, weights=None):
    """Centred data, prior precisions and a noise precision that make t ~ 1e13."""
    rng = np.random.RandomState(seed)
    n, p = shape
    w = np.ones(n) if weights is None else weights
    X = rng.randn(n, p) * 10.0 ** rng.uniform(-1, 1, p)
    y = X[:, :5] @ rng.randn(5) + rng.randn(n)
    X = (X - np.average(X, axis=0, weights=w)) * np.sqrt(w)[:, None]
    y = (y - np.average(y, weights=w)) * np.sqrt(w)
    return X, y, 10.0 ** rng.uniform(-2, 2, p), alpha


@pytest.mark.parametrize("weighted", [False, True])
def test_row_reduction_removes_the_direction_lost_to_centring(weighted):
    n = 40
    weights = np.random.RandomState(17).uniform(0.5, 3.0, n) if weighted else None
    X, y, d, alpha = _near_interpolating(weights=weights)
    idx = np.arange(X.shape[1])
    col_sq = np.sum(X**2, axis=0)
    cache = solver_module._ActiveCache()
    limit = solver_module._SVD_THRESHOLD_ITER
    with pytest.raises(solver_module._IllConditioned):
        solver_module._posterior_dual(X, y, d, alpha, limit)
    trace = alpha * np.sum(col_sq / d)
    dual = solver_module._posterior_dual_reduced(
        X, y, idx, d, alpha, col_sq, cache, limit, trace
    )
    assert cache.rows.X.shape == (n - 1, X.shape[1])
    svd = solver_module._posterior_svd(X, y, d, alpha, False)
    assert_allclose(dual.mu, svd.mu, rtol=1e-8, atol=1e-10)
    assert_allclose(dual.gamma, svd.gamma, rtol=1e-8)
    assert_allclose(dual.logdet_sigma, svd.logdet_sigma, rtol=1e-10)
    # Both residuals are ~1e-13 of ||y||, so allow for round-off in y itself.
    assert_allclose(dual.rss, svd.rss, rtol=1e-6, atol=1e-28 * n * (y @ y))


def test_row_reduction_is_not_used_when_dropped_directions_could_matter():
    # At t ~ 1e30 a component at round-off level can exceed the identity term.
    X, y, d, alpha = _near_interpolating(alpha=1e27)
    col_sq = np.sum(X**2, axis=0)
    with pytest.raises(solver_module._IllConditioned):
        solver_module._posterior_dual_reduced(
            X, y, np.arange(X.shape[1]), d, alpha, col_sq, solver_module._ActiveCache(),
            solver_module._SVD_THRESHOLD_ITER, alpha * np.sum(col_sq / d),
        )


def test_row_reduction_ignores_column_scale():
    # Column 0 is the only one with a component along the last direction. It must
    # be kept although the column is tiny: its prior precision may be tiny too.
    X = np.random.RandomState(18).randn(6, 12)
    X[-1] = 0.0
    X[-1, 0] = 1.0
    X[:, 0] *= 1e-15
    y = np.ones(6)
    rows = solver_module._RowReduction(X, y, np.sum(X**2, axis=0))
    assert rows.X.shape == (6, 12)
    assert_allclose(rows.X.T @ rows.X, X.T @ X, rtol=1e-10, atol=1e-28)


def test_wide_fits_that_interpolate_do_not_need_an_svd_per_iteration(monkeypatch):
    # With p > n and a weak hyperprior the noise precision grows until the fit
    # interpolates. This used to run an SVD at almost every iteration.
    rng = np.random.RandomState(0)
    X = rng.randn(50, 250)
    y = 50 * X[:, :10] @ rng.randn(10) + 20 * rng.randn(50)
    X, y = X - X.mean(axis=0), y - y.mean()
    calls = []
    original = solver_module._posterior_svd

    def counting_svd(*args):
        calls.append(args[-1])
        return original(*args)

    monkeypatch.setattr(solver_module, "_posterior_svd", counting_svd)
    res = fit_group_ard(X, y, _groups(250, 5), max_iter=100)
    assert np.sum((y - X @ res.coef) ** 2) < 1e-6 * (y @ y)  # it does interpolate
    assert calls == [True]  # only for the final covariance


@pytest.mark.parametrize("solver", ["auto", "primal", "dual"])
def test_row_reduction_keeps_a_direction_that_carries_the_response(solver):
    # The second row is at round-off level relative to the columns but holds all
    # of y, and alpha is large enough for it to determine w_1 - w_2. By hand, in
    # the rotated basis: E[w] = [1, -1, 0] and gamma = [0.5, 0.5, 0].
    X = np.array([[1.0, 1.0, 0.0], [1e-16, -1e-16, 0.0]])
    res = fit_group_ard(
        X, np.array([0.0, 1.0]), np.arange(3), alpha_init=1e16, max_iter=1, solver=solver
    )
    assert res.active.all()
    assert_allclose(res.group_lambda[:2], (0.5 + 2e-6) / (1.0 + 2e-6), rtol=1e-8)


@pytest.mark.parametrize("groups", [[0, 0, 2], [1, 1, 2], [0, 1, 10**5]])
def test_group_codes_with_gaps_raise(groups):
    X, y = _centred_problem(20, 3)
    with pytest.raises(ValueError, match="without gaps"):
        fit_group_ard(X, y, np.array(groups))


def test_row_reduction_is_checked_correctly_for_small_noise_precision():
    # As above, but at alpha = 1e-20. By hand, with u, v = (w_1 +- w_2) / sqrt(2):
    # t_u = 2e16 and t_v = 2e-16, so gamma = [0.5, 0.5, 0], E[u] = 1 / sqrt(2) and
    # E[v] = sqrt(2), giving E[w] = [1.5, -0.5, 0].
    X = np.array([[1e18, 1e18, 0.0], [100.0, -100.0, 0.0]])
    y = np.array([1e18, 1e18])
    for solver in ("auto", "primal", "dual"):
        res = fit_group_ard(X, y, np.arange(3), alpha_init=1e-20, max_iter=1, solver=solver)
        expected = (0.5 + 2e-6) / (np.array([1.5, -0.5]) ** 2 + 2e-6)
        assert_allclose(res.group_lambda[:2], expected, rtol=1e-6)


@pytest.mark.parametrize("which", ["X", "y"])
def test_complex_input_raises(which):
    X, y = _centred_problem(20, 3)
    data = {"X": X, "y": y}
    data[which] = data[which] * 1j
    with pytest.raises(ValueError, match="[Cc]omplex"):
        fit_group_ard(data["X"], data["y"], np.arange(3))


@pytest.mark.parametrize("solver", ["auto", "primal", "dual"])
def test_residual_survives_extreme_noise_precision(solver):
    # The residual 1 / (1 + 1e20) is far below the round-off of y - X @ mu.
    res = fit_group_ard(
        np.array([[1.0]]), np.array([1.0]), np.array([0]), alpha_init=1e20, alpha_1=1e-6,
        alpha_2=0.0, max_iter=1, prune=False, solver=solver,
    )
    # gamma is 1 to round-off, so alpha = (1 - gamma + 2e-6) / rss = 2e-6 * 1e40.
    assert_allclose(res.alpha, 2e34, rtol=1e-6)


def test_svd_keeps_exact_small_directions():
    # sv_2 / sv_1 is 1e-16, but the second row holds it without any round-off.
    X = np.array([[1.0, 1.0], [1e-16, -1e-16]])
    post = solver_module._posterior_svd(X, np.array([0.0, 1.0]), np.ones(2), 1e40, False)
    assert_allclose(post.mu, [5e15, -5e15], rtol=1e-6)


def test_near_collinear_columns_keep_their_contrast():
    # The columns differ by 1e-13, far more than round-off, and y is their contrast:
    # with u, v = (w_1 +- w_2) / sqrt(2), E[v] = 1e6 * sqrt(2) up to 1 part in 1e7.
    y = np.tile([-1.0, 1.0], 500)
    X = np.column_stack([1 + 1e-13 * y, 1 - 1e-13 * y])
    res = fit_group_ard(X, y, np.arange(2), alpha_init=1e16, max_iter=1)
    assert_allclose(res.group_lambda, (0.5 + 2e-6) / 1e12, rtol=0.05)


@pytest.mark.parametrize("solver", ["auto", "primal", "dual"])
def test_noise_update_without_cancellation_when_interpolating(solver):
    # t = 25e20, so 1 - gamma = 1 / (1 + t) = 4e-22 and rss = 1 / (1 + t)^2: the
    # MacKay update is alpha = (1 / (1 + t)) / rss = 1 + t.
    res = fit_group_ard(
        np.array([[5.0, 0.0]]), np.array([1.0]), np.array([0, 1]), alpha_init=1e20,
        alpha_1=0.0, alpha_2=0.0, prune=False, max_iter=1, solver=solver,
    )
    assert_allclose(res.alpha, 2.5e21, rtol=1e-6)


@pytest.mark.parametrize("shape", [(40, 12), (12, 40)])
@pytest.mark.parametrize("alpha", [1.0, 1e6])
def test_resid_dof_is_rows_minus_sum_of_gamma(shape, alpha):
    X, y = _centred_problem(*shape, seed=19)
    idx, d = np.arange(shape[1]), np.exp(np.random.RandomState(20).randn(shape[1]))
    col_sq = np.sum(X**2, axis=0)
    cache = solver_module._ActiveCache()
    posts = [
        solver_module._posterior_primal(X, y, idx, d, alpha, X.T @ y, y @ y, X.T @ X, False),
        solver_module._posterior_dual_reduced(X, y, idx, d, alpha, col_sq, cache, None, 0.0),
        solver_module._posterior_svd(X, y, d, alpha, False),
    ]
    B = np.eye(shape[0]) + alpha * (X / d) @ X.T
    for post in posts:
        assert_allclose(post.resid_dof, np.trace(np.linalg.inv(B)), rtol=1e-7)
        assert_allclose(post.resid_dof, shape[0] - post.gamma.sum(), rtol=1e-7)


def test_zero_column_has_exactly_zero_coefficient_in_the_final_posterior():
    X, y = _centred_problem(12, 20, seed=21)
    X[:, 1] = 0.0
    res = fit_group_ard(X, y, np.zeros(20, dtype=int), prune=False)
    assert res.coef[1] == 0
    assert np.all(np.delete(res.coef, 1) != 0)


def test_zero_residual_with_flat_noise_prior_raises_the_documented_error():
    with pytest.raises(FloatingPointError, match="alpha_2 > 0"):
        fit_group_ard(np.ones((2, 1)), np.zeros(2), np.array([0]), alpha_2=0.0)


def test_row_reduction_adds_no_residual_for_a_response_in_the_row_space():
    # X has rank 1 and y is proportional to its columns, so rss = 5 / (1 + t)^2 with
    # t = 5e18, and with one lost degree of freedom n - gamma = 1 + 1 / (1 + t).
    X = np.array([[2.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    res = fit_group_ard(
        X, np.array([2.0, 1.0]), np.arange(3), alpha_init=1e18, alpha_1=0.0, alpha_2=0.0,
        max_iter=1,
    )
    assert_allclose(res.alpha, 5e36, rtol=1e-6)


def test_tiny_total_weight_is_not_lost_in_the_noise_update():
    # gamma = 5e-19 and n_eff = 2e-18, so the update is 1.5e-18 / 2e-18.
    res = fit_group_ard(
        np.array([[5e-10], [-5e-10]]), np.array([1e-9, -1e-9]), np.array([0]), n_eff=2e-18,
        alpha_init=1.0, alpha_1=0.0, alpha_2=0.0, max_iter=1,
    )
    assert_allclose(res.alpha, 0.75, rtol=1e-9)
