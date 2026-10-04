"""Symmetries the Group ARD model should respect."""

import numpy as np
from numpy.testing import assert_allclose
from scipy.stats import ortho_group

from groupard import GroupARDRegression

GROUPS = np.array([0, 0, 0, 1, 1, 2, 2, 2, 3])


def _data(seed=0):
    rng = np.random.RandomState(seed)
    X = rng.randn(120, GROUPS.size)
    coef = np.r_[1.0, -0.5, 0.8, 0.0, 0.0, 0.6, 0.3, -0.4, 0.0]
    y = X @ coef + 0.3 * rng.randn(120) + 1.0
    return X, y


def test_permuting_features_permutes_coefficients():
    X, y = _data()
    perm = np.random.RandomState(1).permutation(GROUPS.size)
    ref = GroupARDRegression(groups=GROUPS).fit(X, y)
    est = GroupARDRegression(groups=GROUPS[perm]).fit(X[:, perm], y)
    assert_allclose(est.coef_, ref.coef_[perm], rtol=1e-10, atol=1e-13)
    assert_allclose(est.intercept_, ref.intercept_, rtol=1e-10)
    assert_allclose(est.alpha_, ref.alpha_, rtol=1e-10)
    # Map est's active features (in permuted order) to positions in ref.sigma_.
    pos = np.searchsorted(np.flatnonzero(ref.active_mask_), perm[est.active_mask_])
    assert_allclose(est.sigma_, ref.sigma_[np.ix_(pos, pos)], rtol=1e-10, atol=1e-15)


def test_relabelling_groups_changes_nothing():
    X, y = _data()
    ref = GroupARDRegression(groups=GROUPS).fit(X, y)
    names = np.array(["delta", "beta", "alpha", "gamma"])[GROUPS]
    est = GroupARDRegression(groups=names).fit(X, y)
    assert_allclose(est.coef_, ref.coef_, rtol=1e-12, atol=1e-14)
    assert_allclose(est.lambda_, ref.lambda_, rtol=1e-12)


def test_rotation_within_a_group():
    # The prior is isotropic within a group, so rotating a group's columns by an
    # orthogonal Q rotates its coefficients by Q' and changes nothing else.
    X, y = _data(seed=2)
    members = np.flatnonzero(GROUPS == 0)
    Q = ortho_group.rvs(members.size, random_state=3)
    X_rot = X.copy()
    X_rot[:, members] = X[:, members] @ Q
    kw = dict(groups=GROUPS, tol=1e-12, max_iter=2000)
    ref = GroupARDRegression(**kw).fit(X, y)
    est = GroupARDRegression(**kw).fit(X_rot, y)
    assert_allclose(est.coef_[members], Q.T @ ref.coef_[members], rtol=1e-8, atol=1e-11)
    others = np.flatnonzero(GROUPS != 0)
    assert_allclose(est.coef_[others], ref.coef_[others], rtol=1e-8, atol=1e-11)
    assert_allclose(est.group_lambda_, ref.group_lambda_, rtol=1e-8)
    assert_allclose(est.alpha_, ref.alpha_, rtol=1e-8)
    assert_allclose(est.predict(X_rot), ref.predict(X), rtol=1e-10)


def test_scaling_y():
    # With flat hyperpriors, no pruning and lambda_init scaled to match, the
    # whole iteration is equivariant: coef scales by c, precisions by 1 / c**2.
    # This is also why the default absolute threshold_lambda depends on units.
    X, y = _data(seed=4)
    c = 1e-3
    kw = dict(groups=GROUPS, threshold_lambda=np.inf, alpha_1=0.0, alpha_2=0.0,
              lambda_1=0.0, lambda_2=0.0, max_iter=20, tol=0.0)
    ref = GroupARDRegression(**kw).fit(X, y)
    est = GroupARDRegression(lambda_init=1.0 / c**2, **kw).fit(X, c * y)
    assert_allclose(est.coef_, c * ref.coef_, rtol=1e-8, atol=1e-14)
    assert_allclose(est.intercept_, c * ref.intercept_, rtol=1e-8)
    assert_allclose(est.group_lambda_, ref.group_lambda_ / c**2, rtol=1e-8)
    assert_allclose(est.alpha_, ref.alpha_ / c**2, rtol=1e-8)
