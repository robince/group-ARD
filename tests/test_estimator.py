"""Behaviour of the GroupARDRegression estimator."""

import warnings

import numpy as np
import pytest
import sklearn
from numpy.testing import assert_allclose
from sklearn.exceptions import ConvergenceWarning, NotFittedError
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from groupard import GroupARDRegression


def _data(n_samples=80, n_features=6, seed=0, noise=0.3):
    rng = np.random.RandomState(seed)
    X = rng.randn(n_samples, n_features) + 1.0
    coef = np.zeros(n_features)
    coef[:3] = [1.5, -2.0, 0.5]
    y = X @ coef + noise * rng.randn(n_samples) + 3.0
    return X, y


def _assert_same_fit(a, b, rtol=1e-8):
    assert a.n_iter_ == b.n_iter_
    assert_allclose(a.coef_, b.coef_, rtol=rtol, atol=1e-12)
    assert_allclose(a.intercept_, b.intercept_, rtol=rtol)
    assert_allclose(a.alpha_, b.alpha_, rtol=rtol)
    assert_allclose(a.lambda_, b.lambda_, rtol=rtol)
    assert_allclose(a.sigma_, b.sigma_, rtol=rtol, atol=1e-14)


# Sample weights ------------------------------------------------------------


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
@pytest.mark.parametrize("max_iter", [2, 300])
@pytest.mark.parametrize("fit_intercept", [True, False])
def test_integer_weights_equal_repeated_rows(max_iter, fit_intercept):
    # Non-uniform weights exercise the weighted means and variance used to
    # initialise alpha; max_iter=2 stops before convergence could hide errors.
    X, y = _data(seed=1)
    sw = np.random.RandomState(2).randint(1, 4, size=len(y))
    kw = dict(groups=[0, 0, 1, 1, 2, 2], max_iter=max_iter, fit_intercept=fit_intercept)
    wtd = GroupARDRegression(**kw).fit(X, y, sample_weight=sw)
    rep = GroupARDRegression(**kw).fit(np.repeat(X, sw, axis=0), np.repeat(y, sw))
    _assert_same_fit(wtd, rep)


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_integer_weights_equal_repeated_rows_across_solver_forms():
    # 8 weighted rows < 12 features < 20 repeated rows: the weighted fit uses the
    # dual form and the repeated fit the primal form.
    rng = np.random.RandomState(7)
    X = rng.randn(8, 12)
    y = X[:, :3] @ np.array([1.0, -1.0, 0.5]) + 0.1 * rng.randn(8)
    sw = np.array([3, 1, 2, 3, 2, 3, 3, 3])
    kw = dict(groups=np.arange(12) // 3, threshold_lambda=np.inf, max_iter=3,
              compute_score=True)
    wtd = GroupARDRegression(**kw).fit(X, y, sample_weight=sw)
    rep = GroupARDRegression(**kw).fit(np.repeat(X, sw, axis=0), np.repeat(y, sw))
    _assert_same_fit(wtd, rep, rtol=1e-7)
    assert_allclose(wtd.scores_, rep.scores_, rtol=1e-9)
    X_test = rng.randn(4, 12)
    assert_allclose(wtd.predict(X_test, return_std=True)[1],
                    rep.predict(X_test, return_std=True)[1], rtol=1e-7)


def test_scalar_weight_is_broadcast():
    X, y = _data()
    a = GroupARDRegression(prior="ARD").fit(X, y, sample_weight=3.0)
    b = GroupARDRegression(prior="ARD").fit(X, y, sample_weight=np.full(len(y), 3.0))
    _assert_same_fit(a, b)


@pytest.mark.parametrize(
    "sample_weight, match",
    [
        (np.ones(5), "shape"),
        (-np.ones(80), "non-negative"),
        (np.r_[np.nan, np.ones(79)], "finite"),
        (np.zeros(80), "non-zero"),
        (np.ones(80, dtype=complex) + 1j, "Complex"),
    ],
)
def test_invalid_sample_weight(sample_weight, match):
    X, y = _data()
    with pytest.raises(ValueError, match=match):
        GroupARDRegression().fit(X, y, sample_weight=sample_weight)


def test_sample_weight_routing():
    X, y = _data(n_samples=60)
    sw = np.random.RandomState(3).uniform(0.5, 2.0, len(y))
    cv = KFold(3)
    with sklearn.config_context(enable_metadata_routing=True):
        est = (
            GroupARDRegression(prior="ARD")
            .set_fit_request(sample_weight=True)
            .set_score_request(sample_weight=False)
        )
        result = cross_validate(
            est, X, y, cv=cv, params={"sample_weight": sw}, return_estimator=True
        )
    # Each fold's model must equal a manual fit with that fold's weights.
    for fitted, (train, _) in zip(result["estimator"], cv.split(X)):
        manual = GroupARDRegression(prior="ARD").fit(X[train], y[train], sample_weight=sw[train])
        _assert_same_fit(fitted, manual)


# Inputs and preprocessing ---------------------------------------------------


@pytest.mark.parametrize("sample_weight", [None, "weights"])
def test_copy_x_true_leaves_input_unchanged(sample_weight):
    X, y = _data()
    sw = np.random.RandomState(4).uniform(0.5, 2.0, len(y)) if sample_weight else None
    X_before, y_before = X.copy(), y.copy()
    GroupARDRegression(copy_X=True).fit(X, y, sample_weight=sw)
    assert_allclose(X, X_before)
    assert_allclose(y, y_before)


def test_copy_x_false_gives_the_same_fit():
    X, y = _data()
    a = GroupARDRegression(copy_X=True).fit(X, y)
    b = GroupARDRegression(copy_X=False).fit(X.copy(), y)
    _assert_same_fit(a, b)


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
@pytest.mark.parametrize("max_iter", [2, 300])
def test_y_sharing_memory_with_x(max_iter):
    # With copy_X=False, X is centred in place; a y that is a view of X must not
    # be changed by that.
    X, y = _data()
    X[:, -1] = y
    ref = GroupARDRegression(max_iter=max_iter).fit(X.copy(), y.copy())
    X_shared = X.copy()
    est = GroupARDRegression(max_iter=max_iter, copy_X=False).fit(X_shared, X_shared[:, -1])
    _assert_same_fit(est, ref)


def test_float32_target_is_used_in_float64():
    X, y = _data()
    y32 = (1e20 * y).astype(np.float32)
    a = GroupARDRegression(prior="ARD").fit(X, y32)
    b = GroupARDRegression(prior="ARD").fit(X, y32.astype(np.float64))
    _assert_same_fit(a, b)


def test_intercept_is_weighted_mean_residual():
    X, y = _data()
    sw = np.random.RandomState(5).uniform(0.5, 2.0, len(y))
    est = GroupARDRegression().fit(X, y, sample_weight=sw)
    assert_allclose(est.X_offset_, np.average(X, axis=0, weights=sw))
    expected = np.average(y, weights=sw) - est.X_offset_ @ est.coef_
    assert_allclose(est.intercept_, expected)


def test_no_intercept():
    X, y = _data()
    est = GroupARDRegression(fit_intercept=False).fit(X, y)
    assert est.intercept_ == 0.0
    assert np.all(est.X_offset_ == 0.0)
    assert_allclose(est.predict(X), X @ est.coef_)


# Groups --------------------------------------------------------------------


def test_group_attributes():
    X, y = _data()
    est = GroupARDRegression(groups=["b", "b", "a", "a", "c", "c"]).fit(X, y)
    assert_allclose(est.groups_, [1, 1, 0, 0, 2, 2])
    assert est.group_lambda_.shape == (3,)
    assert_allclose(est.lambda_, est.group_lambda_[est.groups_])


def test_labels_that_print_alike_stay_distinct():
    X, y = _data()
    est = GroupARDRegression(groups=[1, 1, "1", "1", 2.5, 2.5]).fit(X, y)
    assert len(np.unique(est.groups_)) == 3
    assert est.groups_[0] != est.groups_[2]


def test_unorderable_labels_use_first_appearance():
    X, y = _data()
    est = GroupARDRegression(groups=[2j, 2j, 1j, 1j, 3j, 3j]).fit(X, y)
    assert_allclose(est.groups_, [0, 0, 1, 1, 2, 2])


@pytest.mark.parametrize(
    "groups",
    [
        "aabbcc",
        [[0, 0, 1, 1, 2, 2]],
        [[0], [0], [1], [1], [2], [2]],
        np.array([[0, 0, 1, 1, 2, 2]]),
        "object array of lists",
        0,
    ],
)
def test_malformed_groups_raise(groups):
    if isinstance(groups, str) and groups == "object array of lists":
        groups = np.empty(6, dtype=object)
        for i, label in enumerate([0, 0, 1, 1, 2, 2]):
            groups[i] = [label]
    X, y = _data()
    with pytest.raises(ValueError, match="groups must be"):
        GroupARDRegression(groups=groups).fit(X, y)


def test_pandas_group_containers():
    pd = pytest.importorskip("pandas")
    X, y = _data()
    with pytest.raises(ValueError, match="1-D"):
        GroupARDRegression(groups=pd.DataFrame([[0, 0, 1, 1, 2, 2]])).fit(X, y)
    series = GroupARDRegression(groups=pd.Series(list("aabbcc"))).fit(X, y)
    assert_allclose(series.groups_, [0, 0, 1, 1, 2, 2])
    # Tuples are valid hashable labels in an explicitly 1-D container.
    index = pd.Index([("a", 1), ("a", 1), ("b", 2), ("b", 2), ("c", 3), ("c", 3)],
                     tupleize_cols=False)
    tupled = GroupARDRegression(groups=index).fit(X, y)
    assert_allclose(tupled.groups_, [0, 0, 1, 1, 2, 2])


@pytest.mark.parametrize("prior", ["ARD", "Ridge"])
def test_groups_conflict_with_prior(prior):
    X, y = _data()
    with pytest.raises(ValueError, match="groups must be None"):
        GroupARDRegression(prior=prior, groups=np.zeros(6)).fit(X, y)


# Parameters ----------------------------------------------------------------


@pytest.mark.parametrize(
    "params, name",
    [
        ({"prior": "Lasso"}, "prior"),
        ({"max_iter": 1.5}, "max_iter"),
        ({"max_iter": True}, "max_iter"),
        ({"lambda_init": 0.0}, "lambda_init"),
        ({"threshold_lambda": 0.0}, "threshold_lambda"),
        ({"alpha_2": -1e-6}, "alpha_2"),
        ({"fit_intercept": "yes"}, "fit_intercept"),
    ],
)
def test_invalid_parameters(params, name):
    X, y = _data()
    with pytest.raises(ValueError, match=f"'{name}' parameter"):
        GroupARDRegression(**params).fit(X, y)


def test_predict_after_failed_first_fit_is_not_fitted():
    est = GroupARDRegression(groups=[0])  # one label for two features
    with pytest.raises(ValueError):
        est.fit([[0.0, 0.0], [1.0, 1.0]], [0.0, 1.0])
    with pytest.raises(NotFittedError):
        est.predict([[0.0, 0.0]])


def test_constant_feature_group_removed_with_warning_when_lambda_1_is_zero():
    X, y = _data()
    X[:, 5] = 2.0  # constant: zero after centring
    with pytest.warns(UserWarning, match="no information"):
        est = GroupARDRegression(lambda_1=0.0).fit(X, y)
    assert not est.active_mask_[5]
    assert est.group_lambda_[5] == 0.0
    # With the default hyperprior the feature stays, at the prior mode.
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        default = GroupARDRegression().fit(X, y)
    assert default.coef_[5] == 0.0


def test_overflowing_input_raises_clear_error():
    with pytest.raises(ValueError, match="Rescale"):
        GroupARDRegression(prior="Ridge", fit_intercept=False).fit(
            np.array([[-1e155], [1e155]]), np.array([-1.0, 1.0])
        )


@pytest.mark.parametrize("name", ["alpha_init", "alpha_threshold"])
def test_old_parameter_names_are_rejected(name):
    # D3: renamed outright, so old calls fail loudly; in particular alpha_init
    # must never silently mean the noise precision.
    with pytest.raises(TypeError):
        GroupARDRegression(**{name: 1.0})


# Fitted model --------------------------------------------------------------


def test_return_std_matches_posterior_formula():
    X, y = _data(n_features=10)
    est = GroupARDRegression(prior="ARD").fit(X, y)
    assert 0 < est.active_mask_.sum() < X.shape[1]
    X_test = np.random.RandomState(6).randn(7, 10) * 3 + 1
    mean, std = est.predict(X_test, return_std=True)
    Xc = (X_test - est.X_offset_)[:, est.active_mask_]
    expected = np.sqrt(1 / est.alpha_ + np.einsum("ij,jk,ik->i", Xc, est.sigma_, Xc))
    assert np.all(np.isfinite(std))
    assert_allclose(std, expected, rtol=1e-10)
    assert_allclose(mean, est.predict(X_test))


def test_return_std_is_accurate_at_extreme_scale():
    # Posterior variances spanning ~1e19 in a direction that mixes features: a
    # dense quadratic form with sigma_ loses the small one (giving ~1.000e-3
    # here instead of ~1.155e-3); the covariance factor keeps it.
    A = 2.0**30
    X = np.array([[A, A], [-A, -A], [A, A]])
    y = np.array([1.0, -1.0, 1.0])
    est = GroupARDRegression(prior="Ridge", fit_intercept=False).fit(X, y)
    lam, alpha = est.lambda_[0], est.alpha_
    # X'X = 3 A^2 [[1, 1], [1, 1]], so along x = [A, A]: x' sigma x = 2 A^2 / (lam + 6 alpha A^2).
    expected = np.sqrt(1 / alpha + 2 * A**2 / (lam + 6 * alpha * A**2))
    assert_allclose(est.predict(X[:1], return_std=True)[1], expected, rtol=1e-8)


def test_return_std_when_everything_is_pruned():
    X, _ = _data()
    est = GroupARDRegression(prior="ARD").fit(X, np.full(len(X), 2.0))
    assert not est.active_mask_.any()
    mean, std = est.predict(X[:3], return_std=True)
    assert_allclose(mean, 2.0)
    assert_allclose(std, 1 / np.sqrt(est.alpha_))


def test_scores():
    X, y = _data()
    est = GroupARDRegression(compute_score=True).fit(X, y)
    assert est.scores_.shape == (est.n_iter_ + 1,)
    assert np.all(np.isfinite(est.scores_))
    assert GroupARDRegression().fit(X, y).scores_.shape == (0,)


def test_verbose_reports_convergence(capsys):
    X, y = _data()
    GroupARDRegression(verbose=True).fit(X, y)
    assert "Converged after" in capsys.readouterr().out


def test_no_warning_when_converged():
    X, y = _data()
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        GroupARDRegression().fit(X, y)


# Integration with scikit-learn tools ---------------------------------------


def test_pipeline_grid_search_and_default_scoring():
    X, y = _data(n_samples=90)
    pipe = make_pipeline(StandardScaler(), GroupARDRegression(groups=[0, 0, 1, 1, 2, 2]))
    assert np.all(cross_val_score(pipe, X, y, cv=3) > 0.8)
    search = GridSearchCV(pipe, {"groupardregression__threshold_lambda": [1e2, 1e4]}, cv=3)
    search.fit(X, y)
    assert search.best_score_ > 0.8


def test_dataframe_feature_names():
    pd = pytest.importorskip("pandas")
    X, y = _data()
    df = pd.DataFrame(X, columns=list("abcdef"))
    est = GroupARDRegression().fit(df, y)
    assert list(est.feature_names_in_) == list("abcdef")
    ref = GroupARDRegression().fit(X, y)
    assert_allclose(est.predict(df), ref.predict(X))


@pytest.mark.parametrize("weighted", [False, True])
def test_constant_column_is_exactly_uninformative(weighted):
    # The mean of a constant column can differ from the constant by round-off
    # (here 0.1), which must not be mistaken for signal.
    rng = np.random.RandomState(0)
    X = np.column_stack([np.full(30, 0.1), rng.randn(30)])
    y = X[:, 1] + 0.1 * rng.randn(30)
    sw = rng.uniform(0.5, 2.0, 30) if weighted else None
    with pytest.warns(UserWarning, match="only constant columns"):
        est = GroupARDRegression(lambda_1=0.0).fit(X, y, sample_weight=sw)
    assert est.group_lambda_[0] == 0
    assert est.coef_[0] == 0
    np.testing.assert_array_equal(est.active_mask_, [False, True])


def test_failed_refit_does_not_leave_a_mixed_state():
    pd = pytest.importorskip("pandas")
    rng = np.random.RandomState(0)
    X, y = rng.randn(20, 2), rng.randn(20)
    est = GroupARDRegression().fit(pd.DataFrame(X, columns=["a", "b"]), y)
    renamed = pd.DataFrame(X, columns=["c", "d"])
    with pytest.raises(ValueError):
        est.fit(renamed, y, sample_weight=-np.ones(20))
    with pytest.raises(NotFittedError):
        est.predict(renamed)


@pytest.mark.parametrize("weighted", [False, True])
def test_large_constant_column_adds_no_predictive_variance(weighted):
    # The rounded mean of this column differs from its value by about 128.
    X = np.full((10, 1), 1e18 + 128)
    y = np.arange(10.0)
    sw = np.linspace(0.3, 1.7, 10) if weighted else None
    est = GroupARDRegression().fit(X, y, sample_weight=sw)
    assert est.X_offset_[0] == X[0, 0]
    _, std = est.predict(X, return_std=True)
    assert_allclose(std, 1 / np.sqrt(est.alpha_), rtol=1e-12)


@pytest.mark.parametrize("weighted", [False, True])
def test_large_constant_target_is_centred_exactly(weighted):
    y = np.full(10, 1e18 + 128)
    sw = np.linspace(0.3, 1.7, 10) if weighted else None
    X = np.arange(10.0)[:, None]
    est = GroupARDRegression().fit(X, y, sample_weight=sw)
    ref = GroupARDRegression().fit(X, np.zeros(10), sample_weight=sw)
    assert est.intercept_ == y[0]
    assert est.coef_[0] == 0
    assert_allclose(est.alpha_, ref.alpha_)


@pytest.mark.parametrize("prior", ["ARD", "Ridge"])
@pytest.mark.parametrize("jitter", [0.0, 1e-9])
def test_constant_target_without_intercept_starts_from_its_mean_square(prior, jitter):
    # Starting from var(y) = 0 would amplify round-off in the null direction of the
    # duplicated columns, so that their coefficients differ.
    y = np.ones(10) + jitter * np.random.RandomState(0).randn(10)
    x = np.arange(1.0, 11.0)
    sparse = np.zeros(10)
    sparse[3] = 1.0
    for X in (np.column_stack([x, x]), np.column_stack([x, x, sparse])):
        est = GroupARDRegression(prior=prior, fit_intercept=False).fit(X, y)
        assert est.coef_[0] != 0
        assert_allclose(est.coef_[0], est.coef_[1], rtol=1e-8)


def test_constant_target_with_flat_noise_prior_raises_the_documented_error():
    with pytest.raises(FloatingPointError, match="alpha_2 > 0"):
        GroupARDRegression(alpha_2=0).fit([[1], [2]], [1, 1])
