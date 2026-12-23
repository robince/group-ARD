"""Group ARD solver using only NumPy and SciPy.

The model is ``y ~ N(X w, 1/alpha)`` with ``w_j ~ N(0, 1/lambda_{g(j)})``, where
``g(j)`` is the group of feature ``j``. Gamma hyperpriors on ``alpha`` and on each
``lambda_g`` are placed on the log-precision scale, following Tipping (2001,
Appendix A) and scikit-learn's ``BayesianRidge`` and ``ARDRegression``. The
hyperparameters are estimated by MacKay's fixed-point updates of the evidence.

``fit_group_ard`` expects data that are already centred and weighted; the
``GroupARDRegression`` estimator does that preprocessing.

Numerical approach
------------------
With ``D = diag(lambda_{g(j)})`` over the active features and ``Z = X D^{-1/2}``,
the posterior covariance is ``D^{-1/2} (I + alpha Z'Z)^{-1} D^{-1/2}``. The
matrix ``I + alpha Z'Z`` (primal form, size ``k``) or ``I + alpha Z Z'`` (dual
form, size ``n``) has every eigenvalue at least 1, so its Cholesky factor is
accurate while its condition number is moderate. The condition number is at most
``1 + t``, where ``t``, the largest eigenvalue of ``alpha Z'Z``, is bounded by its
trace. When that bound is large, the primal form is used only if a tighter bound
on ``t`` is moderate, and the dual form only if the condition number is.

With more features than samples the noise precision often becomes very large, and
so does ``t``. Centring leaves one direction of the sample space (the constant
vector) in which ``Z`` is zero, so the dual matrix has an eigenvalue of exactly 1
and looks badly conditioned, although neither ``y`` nor ``Z`` has a component in
that direction. Such directions are rotated out of the problem when this happens
(see :class:`_RowReduction`).

If the matrix is still badly conditioned, the posterior is computed from a
singular value decomposition of ``Z`` instead, which keeps the identity exact.
The final posterior, which gives the returned covariance, uses a stricter test,
on ``t`` itself, than the iterations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np
from scipy.linalg import LinAlgError, cho_solve, cholesky, solve_triangular, svd
from scipy.linalg.lapack import dtrtri

__all__ = ["GroupARDResult", "IterationState", "fit_group_ard"]

_EPS = np.finfo(np.float64).eps

# Below this fraction of y'y, the residual sum of squares computed from the Gram
# matrix loses too much precision to cancellation; it is then computed directly.
_RSS_CANCELLATION_RATIO = 1e-6

# In the primal form gamma_j = 1 - [M^{-1}]_jj loses relative accuracy when
# gamma_j is tiny; columns with alpha ||z_j||^2 below this use the
# cancellation-free form gamma_j = [M^{-1} (M - I)]_jj instead.
_GAMMA_CANCELLATION = 1e-4

# In the dual form n - sum(gamma) loses accuracy below this fraction of n; it is
# then computed as the trace of B^{-1}, which needs an extra triangular inverse.
_DOF_CANCELLATION = 1e-4

# Limits above which the SVD-based computation replaces Cholesky. During
# iterations the updates need only gamma, the mean and the residual, and relative
# errors up to ~1e-6 are accepted. In the primal form the residual y - X mu can
# cancel down to about 1 / t of y, with t the largest eigenvalue of alpha Z'Z, so
# the limit applies to t. The dual form computes the residual without
# cancellation, so there the limit applies to the condition number. For the
# returned covariance the limit applies to t: the relative error of the smallest
# posterior variances is about eps * t, and at least half the significant digits
# must be kept.
_SVD_THRESHOLD_ITER = 1e-6 / _EPS
_SVD_THRESHOLD_FINAL = 1.0 / np.sqrt(_EPS)

# Largest relative error that a row reduction may introduce, both in the posterior
# precision (the dropped part of alpha Z'Z against the identity) and in the mean.
_MAX_DROPPED = 1e-8


@dataclass(frozen=True)
class GroupARDResult:
    """Output of :func:`fit_group_ard`.

    Attributes
    ----------
    coef : ndarray of shape (n_features,)
        Posterior mean of the weights. Pruned features are exactly zero.
    group_lambda : ndarray of shape (n_groups,)
        Estimated weight precision of each group. Pruned groups keep the value
        that caused them to be pruned, which may be ``inf``. A group whose
        columns are all zero has no finite estimate when ``lambda_1 = 0``; it is
        reported as 0 (unbounded prior variance) and removed.
    alpha : float
        Estimated noise precision.
    active : ndarray of shape (n_features,), dtype=bool
        Features that were not pruned.
    sigma : ndarray of shape (n_active, n_active)
        Posterior covariance of the active weights.
    sigma_factor : ndarray of shape (m, n_active)
        A factor with ``sigma = sigma_factor.T @ sigma_factor``. Use it for
        quadratic forms ``x' sigma x = ||sigma_factor @ x||^2``: a dense
        ``sigma`` cannot hold variances spanning more than about 1e16 in
        directions that mix features, but the factor can.
    n_iter : int
        Number of iterations run.
    converged : bool
        Whether the convergence criterion was met, or every group was pruned,
        before ``max_iter``.
    scores : ndarray of shape (n_iter + 1,) or None
        If ``compute_score=True``: the log evidence plus log hyperprior at the
        start of each iteration (before that iteration's updates), followed by
        its value for the final posterior.
    """

    coef: np.ndarray
    group_lambda: np.ndarray
    alpha: float
    active: np.ndarray
    sigma: np.ndarray
    sigma_factor: np.ndarray
    n_iter: int
    converged: bool
    scores: np.ndarray | None


@dataclass(frozen=True)
class IterationState:
    """Read-only snapshot passed to the ``callback`` of :func:`fit_group_ard`.

    ``coef`` is the posterior mean computed in this iteration, with newly pruned
    features set to zero, and ``rss`` is its weighted residual sum of squares.
    ``group_lambda``, ``alpha`` and ``active`` are the values after this
    iteration's updates. The arrays are copies and are not writeable.
    """

    iteration: int
    coef: np.ndarray
    group_lambda: np.ndarray
    alpha: float
    active: np.ndarray
    rss: float


class _IllConditioned(LinAlgError):
    """The Cholesky route would be too inaccurate; use the SVD instead."""


def _check_bound(A, bound):
    """Raise _IllConditioned if A's largest eigenvalue may exceed ``bound``.

    The largest absolute row sum (Gershgorin) bounds the largest eigenvalue of a
    symmetric matrix and costs O(m^2), against O(m^3) for the factorisation.
    """
    if bound is not None and np.abs(A).sum(axis=1).max() > bound:
        raise _IllConditioned


def _check_condition(M, L_inv, max_cond):
    """Raise _IllConditioned if M may have a condition number above ``max_cond``.

    ``L_inv`` is the inverse of M's Cholesky factor. The bound uses ||M||_2 <=
    ||M||_1 and ||M^{-1}||_2 = ||L^{-1}||_2^2 <= ||L^{-1}||_1 ||L^{-1}||_inf.
    LAPACK's estimator (dpocon) is avoided: it crashed on Linux with SciPy 1.9.0.
    """
    abs_inv = np.abs(L_inv)
    inv_norm = abs_inv.sum(axis=0).max() * abs_inv.sum(axis=1).max()
    if not np.abs(M).sum(axis=0).max() * inv_norm <= max_cond:
        raise _IllConditioned


@dataclass
class _Posterior:
    mu: np.ndarray  # posterior mean of the active weights
    gamma: np.ndarray  # 1 - d_j * Sigma_jj, the effective degrees of freedom
    logdet_sigma: float
    rss: float
    # Number of rows minus sum(gamma), computed without cancellation: it is much
    # smaller than either when the fit nearly interpolates.
    resid_dof: float
    sigma_factor: np.ndarray | None = None  # F with Sigma = F'F


class _ActiveCache:
    """Quantities reused between iterations: active columns, Gram matrix, row reduction."""

    def __init__(self) -> None:
        self.idx: np.ndarray | None = None
        self.gram: np.ndarray | None = None
        self.rows: _RowReduction | None = None
        self.source: np.ndarray | None = None
        self.columns_idx: np.ndarray | None = None
        self.columns: np.ndarray | None = None

    def get_columns(self, X: np.ndarray, idx: np.ndarray) -> np.ndarray:
        if idx.size == X.shape[1]:
            return X
        if self.source is not X or not np.array_equal(self.columns_idx, idx):
            self.columns = X[:, idx]
            self.columns_idx = idx
            self.source = X
        return self.columns

    def get(self, X: np.ndarray, idx: np.ndarray) -> np.ndarray:
        if self.idx is None:
            Xa = X[:, idx]
            self.gram = Xa.T @ Xa
        elif self.idx.shape != idx.shape or np.any(self.idx != idx):
            # The active set only shrinks, so idx is a subset of the cached set.
            pos = np.searchsorted(self.idx, idx)
            self.gram = self.gram[np.ix_(pos, pos)]
        self.idx = idx
        return self.gram


class _RowReduction:
    """Rotation of the rows of X and y that drops directions in which X is zero.

    With ``Q`` an orthonormal basis of the remaining directions, the posterior
    given ``Q'X`` and ``Q'y`` is the same, except that the part of ``y`` outside
    the span of ``Q`` must be added to the residual sum of squares. A direction
    ``u`` is dropped only if ``|u'x_j|`` is at round-off level relative to
    ``||x_j||`` for every column, so the choice does not depend on column scales.
    """

    def __init__(self, X: np.ndarray, y: np.ndarray, col_sq: np.ndarray) -> None:
        norms = np.sqrt(np.where(col_sq > 0, col_sq, 1.0))
        U, sv, _ = _svd(X / norms, full_matrices=False)
        cutoff = max(X.shape) * _EPS * sv[0]
        Q = U[:, sv > cutoff]
        # The dropped part of alpha Z'Z has a trace of at most ``dropped`` times
        # that of alpha Z'Z itself.
        self.dropped = (X.shape[0] - Q.shape[1]) * cutoff**2
        self.X = Q.T @ X
        self.y = Q.T @ y
        outside = y - Q @ self.y
        self.rss = float(outside @ outside)
        if self.rss <= (max(X.shape) * _EPS) ** 2 * (y @ y):
            self.rss = 0.0  # y lies in the span of Q, up to round-off


def _posterior_primal(X, y, idx, d, alpha, Xty, yty, gram, need_sigma, bound=None):
    """Posterior from a Cholesky factor of the k x k matrix I + alpha Z'Z."""
    k = idx.size
    s = 1.0 / np.sqrt(d)
    A = alpha * (s[:, None] * gram * s[None, :])
    _check_bound(A, bound)
    M = A.copy()
    M[np.diag_indices(k)] += 1.0
    L = cholesky(M, lower=True, check_finite=False)
    # M's eigenvalues are at least 1, so L has no zero pivot and dtrtri cannot fail.
    L_inv = dtrtri(L, lower=1)[0]
    xty = Xty[idx]
    mu = alpha * s * cho_solve((L, True), s * xty, check_finite=False)
    # gamma_j = 1 - d_j Sigma_jj = 1 - [M^{-1}]_jj = [M^{-1} A]_jj. The first form
    # is cheap; the second avoids cancellation for columns carrying little signal.
    diag_inv = np.einsum("ij,ij->j", L_inv, L_inv)
    gamma = 1.0 - diag_inv
    resid_dof = X.shape[0] - k + diag_inv.sum()
    weak = np.flatnonzero(np.diag(A) < _GAMMA_CANCELLATION)
    if weak.size:
        gamma[weak] = np.einsum("ij,ij->j", L_inv[:, weak], L_inv @ A[:, weak])
    logdet = -np.sum(np.log(d)) - 2.0 * np.sum(np.log(np.diag(L)))
    rss = yty - 2.0 * mu @ xty + mu @ gram @ mu
    if rss <= _RSS_CANCELLATION_RATIO * yty:
        resid = y - X[:, idx] @ mu
        rss = resid @ resid
    factor = L_inv * s[None, :] if need_sigma else None  # Sigma = F'F
    return _Posterior(mu, gamma, float(logdet), float(rss), float(resid_dof), factor)


def _posterior_dual(Xa, y, d, alpha, max_cond=None):
    """Posterior from a Cholesky factor of the n x n matrix I + alpha Z Z'.

    Used during iterations only; the final posterior of a wide design, which
    needs the covariance, comes from :func:`_posterior_svd`.
    """
    n = Xa.shape[0]
    s = 1.0 / np.sqrt(d)
    Z = Xa * s
    B = alpha * (Z @ Z.T)
    B[np.diag_indices(n)] += 1.0
    R = cholesky(B, lower=True, check_finite=False)
    R_inv = None
    if max_cond is not None:
        R_inv = dtrtri(R, lower=1)[0]
        _check_condition(B, R_inv, max_cond)
    W = solve_triangular(R, Z, lower=True, check_finite=False)
    resid = cho_solve((R, True), y, check_finite=False)  # B^{-1} y = y - X mu
    mu = alpha * s * (Z.T @ resid)
    # By Woodbury, 1 - d_j Sigma_jj = alpha ||R^{-1} z_j||^2, with no cancellation.
    gamma = alpha * np.einsum("ij,ij->j", W, W)
    resid_dof = n - gamma.sum()
    if resid_dof < _DOF_CANCELLATION * n:
        if R_inv is None:
            R_inv = dtrtri(R, lower=1)[0]
        resid_dof = np.sum(R_inv**2)  # the trace of B^{-1}
    logdet = -np.sum(np.log(d)) - 2.0 * np.sum(np.log(np.diag(R)))
    return _Posterior(mu, gamma, float(logdet), float(resid @ resid), float(resid_dof))


def _posterior_svd(Xa, y, d, alpha, need_sigma):
    """Posterior from the SVD Z = U S V'.

    Used for badly conditioned problems, and for the covariance of wide designs.
    """
    n, k = Xa.shape
    s = 1.0 / np.sqrt(d)
    Z = Xa * s
    # The covariance of a wide design also needs a basis of the null space of Z.
    wide = need_sigma and k > n
    U, sv, Vt_full = _svd(Z, full_matrices=wide)
    Vt = Vt_full[: sv.size]
    t = alpha * sv**2
    f = 1.0 / (1.0 + t)  # eigenvalues of M^{-1} on the row space of Z
    Uty = U.T @ y
    mu = alpha * s * (Vt.T @ (sv * f * Uty))
    gamma = (t * f) @ Vt**2
    resid_dof = n - sv.size + f.sum()
    logdet = -np.sum(np.log(d)) - np.sum(np.log1p(t))
    # y - X mu = (I - U U') y + U diag(f) U'y; the first term vanishes when U
    # spans the sample space, and is then omitted to avoid round-off.
    resid = U @ (f * Uty)
    if U.shape[1] < n:
        resid += y - U @ Uty
    factor = None
    if need_sigma:
        # M^{-1} = V_full diag(f, 1, ..., 1) V_full': a sum of positive terms, so
        # the null-space part is accurate and Sigma is PSD.
        f_full = np.concatenate([f, np.ones(k - sv.size)])
        factor = (np.sqrt(f_full)[:, None] * Vt_full) * s[None, :]  # Sigma = F'F
    return _Posterior(
        mu, gamma, float(logdet), float(resid @ resid), float(resid_dof), factor
    )


def _svd(Z, full_matrices):
    try:
        return svd(Z, full_matrices=full_matrices, check_finite=False)
    except LinAlgError:
        return svd(
            Z, full_matrices=full_matrices, check_finite=False, lapack_driver="gesvd"
        )


def _posterior(X, y, idx, d, alpha, Xty, yty, col_sq, cache, solver, need_sigma=False):
    """Posterior of the active weights, choosing the most suitable factorisation."""
    use_primal = solver == "primal" or (solver == "auto" and idx.size <= X.shape[0])
    threshold = _SVD_THRESHOLD_FINAL if need_sigma else _SVD_THRESHOLD_ITER
    # The trace bounds the largest eigenvalue of alpha Z'Z and is cheap; only if
    # it is too large are the costlier, tighter tests needed.
    trace_bound = alpha * np.sum(col_sq[idx] / d)
    limit = None if trace_bound <= threshold else threshold
    try:
        if use_primal:
            gram = cache.get(X, idx)
            return _posterior_primal(X, y, idx, d, alpha, Xty, yty, gram, need_sigma, limit)
        if not need_sigma:
            return _posterior_dual_reduced(
                X, y, idx, d, alpha, col_sq, cache, limit, trace_bound
            )
    except LinAlgError:
        pass
    return _posterior_svd(cache.get_columns(X, idx), y, d, alpha, need_sigma)


def _posterior_dual_reduced(X, y, idx, d, alpha, col_sq, cache, limit, trace_bound):
    """Dual form, dropping empty row directions once they spoil the conditioning."""
    if cache.rows is None:
        try:
            return _posterior_dual(cache.get_columns(X, idx), y, d, alpha, limit)
        except LinAlgError:
            cache.rows = _RowReduction(X, y, col_sq)
    rows = cache.rows
    if rows.dropped * trace_bound > _MAX_DROPPED:
        raise _IllConditioned
    post = _posterior_dual(cache.get_columns(rows.X, idx), rows.y, d, alpha, limit)
    # The dropped directions u add at most alpha ||Z'u|| |u'y| to the posterior mean
    # of D^{1/2} w, and alpha ||Z'u||^2 <= rows.dropped * trace_bound.
    dropped_mean = np.sqrt(rows.dropped * trace_bound) * np.sqrt(alpha * rows.rss)
    if not dropped_mean <= _MAX_DROPPED * np.sqrt(np.sum(d * post.mu**2)):
        raise _IllConditioned
    post.rss += rows.rss
    post.resid_dof += X.shape[0] - rows.X.shape[0]
    return post


def _log_evidence(post, d, group_lambda_active, alpha, n_eff, hyper):
    """Log evidence plus log hyperprior, in BayesianRidge's convention."""
    alpha_1, alpha_2, lambda_1, lambda_2 = hyper
    score = np.sum(lambda_1 * np.log(group_lambda_active) - lambda_2 * group_lambda_active)
    score += alpha_1 * np.log(alpha) - alpha_2 * alpha
    score += 0.5 * (
        np.sum(np.log(d))
        + n_eff * np.log(alpha)
        - alpha * post.rss
        - np.sum(d * post.mu**2)
        + post.logdet_sigma
        - n_eff * np.log(2.0 * np.pi)
    )
    return float(score)


def _divide(numer, denom):
    """Division of non-negative floats that returns inf for a zero denominator."""
    return numer / denom if denom > 0 else np.inf


def _readonly_copy(a):
    a = np.array(a, copy=True)
    a.flags.writeable = False
    return a


def _check_positive(name, value):
    if not (np.isfinite(value) and value > 0):
        raise ValueError(f"{name} must be a positive finite number; got {value!r}.")


def fit_group_ard(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    *,
    n_eff: float | None = None,
    prune: bool = True,
    max_iter: int = 300,
    tol: float = 1e-3,
    threshold_lambda: float = 1e4,
    lambda_init: float = 1.0,
    alpha_init: float | None = None,
    alpha_1: float = 1e-6,
    alpha_2: float = 1e-6,
    lambda_1: float = 1e-6,
    lambda_2: float = 1e-6,
    compute_score: bool = False,
    solver: Literal["auto", "primal", "dual"] = "auto",
    callback: Callable[[IterationState], None] | None = None,
) -> GroupARDResult:
    """Fit Group ARD regression to centred (and weighted) data.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
        Finite design matrix, already centred if an intercept is wanted, and with
        rows multiplied by the square root of any sample weights.
    y : ndarray of shape (n_samples,)
        Finite targets, transformed in the same way as ``X``.
    groups : ndarray of shape (n_features,)
        Integer group codes ``0 .. n_groups - 1``.
    n_eff : float, default=None
        Effective number of observations. Defaults to ``n_samples``, which is
        right only for unweighted data: with frequency weights, pass the sum of
        the weights, or the noise precision will be wrong.
    prune : bool, default=True
        Whether to drop groups whose precision reaches ``threshold_lambda``.
        Groups whose precision becomes infinite (no evidence for any signal) are
        always dropped.
    max_iter : int, default=300
        Maximum number of iterations.
    tol : float, default=1e-3
        Stop when the L1 norm of the change in ``coef`` between iterations falls
        below ``tol`` (scikit-learn's criterion).
    threshold_lambda : float, default=1e4
        Precision above which a group is pruned.
    lambda_init : float, default=1.0
        Initial weight precision for every group.
    alpha_init : float, default=None
        Initial noise precision. Defaults to ``1 / (y'y / n_eff + eps)``, which
        is ``1 / (var(y) + eps)`` for centred data.
    alpha_1, alpha_2, lambda_1, lambda_2 : float, default=1e-6
        Shape and rate of the Gamma hyperpriors on the noise and weight precisions.
    compute_score : bool, default=False
        Whether to record the log evidence plus log hyperprior.
    solver : {"auto", "primal", "dual"}, default="auto"
        ``"primal"`` factors a matrix the size of the active feature set;
        ``"dual"`` factors one the size of the sample set. ``"auto"`` picks the
        smaller one at every iteration. Badly conditioned problems use an SVD in
        either case.
    callback : callable, default=None
        Called after each iteration with an :class:`IterationState`.

    Returns
    -------
    GroupARDResult

    Notes
    -----
    The noise precision uses MacKay's update ``(n_eff - sum(gamma) + 2 alpha_1) /
    (rss + 2 alpha_2)``. Its numerator can be non-positive when ``n_eff`` is
    smaller than the number of well-determined parameters (for example, weights
    that sum to one); the EM update ``(n_eff + 2 alpha_1) / (rss + sum(gamma) /
    alpha + 2 alpha_2)``, which is always positive, is then used for that step.

    Groups are removed when their precision is infinite (the data put their
    coefficients at zero) or, with ``prune=True``, reaches ``threshold_lambda``.
    A group whose columns are all zero carries no information; with
    ``lambda_1 > 0`` its precision settles at the hyperprior's mode
    ``lambda_1 / lambda_2`` and it stays active, but with ``lambda_1 = 0`` the
    objective has no finite optimum, so it is reported with precision 0 and
    removed whatever ``prune`` is.
    """
    if np.iscomplexobj(X) or np.iscomplexobj(y):
        raise ValueError("Complex data not supported: X and y must be real.")
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    groups = np.asarray(groups)
    if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.shape[0]:
        raise ValueError("X must be 2-D and y 1-D with the same number of rows.")
    n_samples, n_features = X.shape
    if groups.shape != (n_features,) or not np.issubdtype(groups.dtype, np.integer):
        raise ValueError("groups must be an integer array of shape (n_features,).")
    if n_features and (groups.min() < 0 or groups.max() > np.iinfo(np.intp).max):
        raise ValueError("groups must be non-negative integer codes.")
    groups = groups.astype(np.intp)
    if max_iter < 1:
        raise ValueError(f"max_iter must be at least 1; got {max_iter!r}.")
    if not tol >= 0:
        raise ValueError(f"tol must be non-negative; got {tol!r}.")
    if not threshold_lambda > 0:
        raise ValueError(f"threshold_lambda must be positive; got {threshold_lambda!r}.")
    if solver not in ("auto", "primal", "dual"):
        raise ValueError(f"solver must be 'auto', 'primal' or 'dual'; got {solver!r}.")
    n_eff = float(n_samples if n_eff is None else n_eff)
    _check_positive("n_eff", n_eff)
    _check_positive("lambda_init", lambda_init)
    for name, value in [("alpha_1", alpha_1), ("alpha_2", alpha_2),
                        ("lambda_1", lambda_1), ("lambda_2", lambda_2)]:
        if not (np.isfinite(value) and value >= 0):
            raise ValueError(f"{name} must be non-negative and finite; got {value!r}.")

    n_groups = np.unique(groups).size
    if n_features and groups.max() != n_groups - 1:
        raise ValueError("groups must be integer codes 0 .. n_groups - 1 without gaps.")
    hyper = (alpha_1, alpha_2, lambda_1, lambda_2)

    if not (np.all(np.isfinite(X)) and np.all(np.isfinite(y))):
        raise ValueError("X and y must be finite.")
    with np.errstate(over="ignore", invalid="ignore"):
        Xty = X.T @ y
        yty = float(y @ y)
        col_sq = np.einsum("ij,ij->j", X, X)
    if not (np.isfinite(yty) and np.all(np.isfinite(col_sq)) and np.all(np.isfinite(Xty))):
        raise ValueError(
            "X or y is too large in magnitude: squared values overflow float64. "
            "Rescale the data, for example by standardising X."
        )
    # Identically zero columns (after any centring and weighting) carry no
    # information; their gamma and posterior mean are exactly zero.
    no_info = col_sq == 0
    alpha = float(1.0 / (yty / n_eff + _EPS) if alpha_init is None else alpha_init)
    _check_positive("alpha_init", alpha)
    group_lambda = np.full(n_groups, float(lambda_init))
    active = np.ones(n_features, dtype=bool)
    coef = np.zeros(n_features)
    coef_old = None
    scores = [] if compute_score else None
    cache = _ActiveCache()
    converged = False

    def score_of(post, idx, d):
        present = np.unique(groups[idx])
        return _log_evidence(post, d, group_lambda[present], alpha, n_eff, hyper)

    n_iter = 0
    for n_iter in range(1, max_iter + 1):
        idx = np.flatnonzero(active)
        d = group_lambda[groups[idx]]
        post = _posterior(X, y, idx, d, alpha, Xty, yty, col_sq, cache, solver)
        post.mu[no_info[idx]] = 0.0  # remove round-off from the SVD form
        coef = np.zeros(n_features)
        coef[idx] = post.mu
        if scores is not None:
            scores.append(score_of(post, idx, d))

        # gamma lies in [0, 1]; clip round-off below zero.
        gamma = np.maximum(post.gamma, 0.0)
        gamma[no_info[idx]] = 0.0
        g_idx = groups[idx]
        present = np.bincount(g_idx, minlength=n_groups) > 0
        numer = np.bincount(g_idx, weights=gamma, minlength=n_groups) + 2.0 * lambda_1
        denom = np.bincount(g_idx, weights=post.mu**2, minlength=n_groups) + 2.0 * lambda_2
        # numer == 0 happens only with lambda_1 == 0 for a group whose columns
        # are all zero. The objective is then flat (lambda_2 == 0) or increases
        # as lambda_g -> 0, so there is no finite optimum: report the boundary,
        # lambda_g = 0 (unbounded prior variance), and remove the group; its
        # coefficients are zero. If instead numer > 0 but denom == 0 (the data put
        # the coefficients at exactly zero under a flat rate prior), lambda_g = inf.
        new_lambda = np.zeros(n_groups)
        informative = numer > 0
        new_lambda[informative & (denom == 0)] = np.inf
        ratio = informative & (denom > 0)
        new_lambda[ratio] = numer[ratio] / denom[ratio]
        group_lambda[present] = new_lambda[present]

        # n_eff - sum(gamma), without cancellation when the fit nearly interpolates.
        if gamma.sum() < 0.5 * n_samples:
            alpha_numer = n_eff - gamma.sum() + 2.0 * alpha_1
        else:
            alpha_numer = (n_eff - n_samples) + post.resid_dof + 2.0 * alpha_1
        if alpha_numer > 0:
            alpha_new = _divide(alpha_numer, post.rss + 2.0 * alpha_2)
        else:
            alpha_new = _divide(
                n_eff + 2.0 * alpha_1, post.rss + gamma.sum() / alpha + 2.0 * alpha_2
            )
        if not (np.isfinite(alpha_new) and alpha_new > 0):
            raise FloatingPointError(
                "The noise precision diverged (the data are fitted exactly); "
                "use alpha_2 > 0."
            )
        alpha = float(alpha_new)

        keep = np.isfinite(group_lambda) & (group_lambda > 0)
        if prune:
            keep &= group_lambda < threshold_lambda
        active &= keep[groups]
        coef[~active] = 0.0

        if callback is not None:
            rss = post.rss
            if active.sum() < idx.size:
                resid = y - X[:, active] @ coef[active]  # after pruning
                rss = float(resid @ resid)
            callback(
                IterationState(
                    iteration=n_iter,
                    coef=_readonly_copy(coef),
                    group_lambda=_readonly_copy(group_lambda),
                    alpha=alpha,
                    active=_readonly_copy(active),
                    rss=rss,
                )
            )

        if coef_old is not None and np.sum(np.abs(coef_old - coef)) < tol:
            converged = True
            break
        coef_old = coef
        if not active.any():
            converged = True
            break

    # Recompute the posterior under the final hyperparameters and active set, so
    # that coef, sigma, alpha and group_lambda are mutually consistent.
    idx = np.flatnonzero(active)
    coef = np.zeros(n_features)
    if idx.size:
        d = group_lambda[groups[idx]]
        post = _posterior(
            X, y, idx, d, alpha, Xty, yty, col_sq, cache, solver, need_sigma=True
        )
        post.mu[no_info[idx]] = 0.0  # remove round-off from the SVD form
        coef[idx] = post.mu
        sigma_factor = post.sigma_factor
        sigma = sigma_factor.T @ sigma_factor
    else:
        # With no features left, the noise precision has a closed-form optimum.
        alpha = _divide(n_eff + 2.0 * alpha_1, yty + 2.0 * alpha_2)
        if not (np.isfinite(alpha) and alpha > 0):
            raise FloatingPointError(
                "The noise precision diverged (y is identically zero); use alpha_2 > 0."
            )
        d = np.zeros(0)
        post = _Posterior(np.zeros(0), np.zeros(0), 0.0, yty, float(n_samples), None)
        sigma = np.zeros((0, 0))
        sigma_factor = np.zeros((0, 0))
    if scores is not None:
        scores.append(score_of(post, idx, d))

    return GroupARDResult(
        coef=coef,
        group_lambda=group_lambda,
        alpha=float(alpha),
        active=active,
        sigma=sigma,
        sigma_factor=sigma_factor,
        n_iter=n_iter,
        converged=converged,
        scores=None if scores is None else np.asarray(scores),
    )
