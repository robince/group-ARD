"""Group ARD solver using only NumPy and SciPy.

The model is ``y ~ N(X w, 1/alpha)`` with ``w_j ~ N(0, 1/lambda_{g(j)})``, where
``g(j)`` is the group of feature ``j``. Gamma hyperpriors on ``alpha`` and on each
``lambda_g`` are placed on the log-precision scale, following Tipping (2001,
Appendix A) and scikit-learn's ``BayesianRidge`` and ``ARDRegression``. The
hyperparameters are estimated by MacKay's fixed-point updates of the evidence.

``fit_group_ard`` expects data that are already centred and weighted; the
``GroupARDRegression`` estimator does that preprocessing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np
from scipy.linalg import cho_solve, cholesky, solve_triangular

__all__ = ["GroupARDResult", "IterationState", "fit_group_ard"]

# Below this fraction of y'y, the residual sum of squares computed from the Gram
# matrix loses too much precision to cancellation; it is then computed directly.
_RSS_CANCELLATION_RATIO = 1e-6


@dataclass(frozen=True)
class GroupARDResult:
    """Output of :func:`fit_group_ard`.

    Attributes
    ----------
    coef : ndarray of shape (n_features,)
        Posterior mean of the weights. Pruned features are exactly zero.
    group_lambda : ndarray of shape (n_groups,)
        Estimated weight precision of each group. Pruned groups keep the value
        that caused them to be pruned.
    alpha : float
        Estimated noise precision.
    active : ndarray of shape (n_features,), dtype=bool
        Features that were not pruned.
    sigma : ndarray of shape (n_active, n_active)
        Posterior covariance of the active weights.
    n_iter : int
        Number of iterations run.
    converged : bool
        Whether the convergence criterion was met before ``max_iter``.
    scores : ndarray of shape (n_iter + 1,) or None
        Log evidence (plus log hyperprior) at each iteration and for the final
        posterior, if ``compute_score=True``.
    """

    coef: np.ndarray
    group_lambda: np.ndarray
    alpha: float
    active: np.ndarray
    sigma: np.ndarray
    n_iter: int
    converged: bool
    scores: np.ndarray | None


@dataclass(frozen=True)
class IterationState:
    """Snapshot passed to the ``callback`` of :func:`fit_group_ard`.

    ``coef`` is the posterior mean computed in this iteration (with newly pruned
    features set to zero); ``group_lambda``, ``alpha`` and ``active`` are the
    values after this iteration's updates.
    """

    iteration: int
    coef: np.ndarray
    group_lambda: np.ndarray
    alpha: float
    active: np.ndarray
    rss: float


@dataclass
class _Posterior:
    mu: np.ndarray
    diag_sigma: np.ndarray
    logdet_sigma: float
    rss: float
    sigma: np.ndarray | None = None


class _GramCache:
    """Gram matrix of the active columns, shrunk as features are pruned."""

    def __init__(self) -> None:
        self.idx: np.ndarray | None = None
        self.gram: np.ndarray | None = None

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


def _posterior_primal(X, y, idx, d, alpha, Xty, yty, cache, need_sigma):
    """Posterior via a Cholesky factor of the k x k matrix I + alpha Z'Z."""
    k = idx.size
    s = 1.0 / np.sqrt(d)
    gram = cache.get(X, idx)
    M = alpha * (s[:, None] * gram * s[None, :])
    M[np.diag_indices(k)] += 1.0
    L = cholesky(M, lower=True, check_finite=False)
    L_inv = solve_triangular(L, np.eye(k), lower=True, check_finite=False)
    xty = Xty[idx]
    mu = alpha * s * (L_inv.T @ (L_inv @ (s * xty)))
    diag_sigma = s**2 * np.einsum("ij,ij->j", L_inv, L_inv)
    logdet = -np.sum(np.log(d)) - 2.0 * np.sum(np.log(np.diag(L)))
    rss = yty - 2.0 * mu @ xty + mu @ gram @ mu
    if rss <= _RSS_CANCELLATION_RATIO * yty:
        resid = y - X[:, idx] @ mu
        rss = resid @ resid
    sigma = None
    if need_sigma:
        sigma = s[:, None] * (L_inv.T @ L_inv) * s[None, :]
    return _Posterior(mu, diag_sigma, float(logdet), float(rss), sigma)


def _posterior_dual(X, y, idx, d, alpha, need_sigma):
    """Posterior via a Cholesky factor of the n x n matrix I + alpha Z Z'."""
    n = X.shape[0]
    s = 1.0 / np.sqrt(d)
    Z = X[:, idx] * s
    B = alpha * (Z @ Z.T)
    B[np.diag_indices(n)] += 1.0
    R = cholesky(B, lower=True, check_finite=False)
    W = solve_triangular(R, Z, lower=True, check_finite=False)
    resid = cho_solve((R, True), y, check_finite=False)  # B^{-1} y = y - X mu
    mu = alpha * s * (Z.T @ resid)
    diag_sigma = s**2 * (1.0 - alpha * np.einsum("ij,ij->j", W, W))
    logdet = -np.sum(np.log(d)) - 2.0 * np.sum(np.log(np.diag(R)))
    sigma = None
    if need_sigma:
        sigma = s[:, None] * (np.eye(idx.size) - alpha * (W.T @ W)) * s[None, :]
    return _Posterior(mu, diag_sigma, float(logdet), float(resid @ resid), sigma)


def _posterior(X, y, idx, d, alpha, Xty, yty, cache, solver, need_sigma=False):
    if solver == "primal" or (solver == "auto" and idx.size <= X.shape[0]):
        return _posterior_primal(X, y, idx, d, alpha, Xty, yty, cache, need_sigma)
    return _posterior_dual(X, y, idx, d, alpha, need_sigma)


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
        Design matrix, already centred if an intercept is wanted, and with rows
        multiplied by the square root of any sample weights.
    y : ndarray of shape (n_samples,)
        Targets, transformed in the same way as ``X``.
    groups : ndarray of shape (n_features,)
        Integer group codes ``0 .. n_groups - 1``.
    n_eff : float, default=None
        Effective number of observations: the sum of the sample weights.
        Defaults to ``n_samples``.
    prune : bool, default=True
        Whether to drop groups whose precision reaches ``threshold_lambda``.
        Groups with infinite precision are always dropped.
    max_iter, tol
        Iteration limit, and the threshold on the L1 change in ``coef`` between
        iterations used to declare convergence (as in scikit-learn).
    threshold_lambda : float, default=1e4
        Precision above which a group is pruned.
    lambda_init : float, default=1.0
        Initial weight precision for every group.
    alpha_init : float, default=None
        Initial noise precision. Defaults to ``n_eff / (y'y + eps)``, which is
        ``1 / var(y)`` for centred data.
    alpha_1, alpha_2, lambda_1, lambda_2 : float, default=1e-6
        Shape and rate of the Gamma hyperpriors on the noise and weight precisions.
    compute_score : bool, default=False
        Whether to record the log evidence at each iteration.
    solver : {"auto", "primal", "dual"}, default="auto"
        ``"primal"`` factors a matrix the size of the active feature set;
        ``"dual"`` factors one the size of the sample set. ``"auto"`` picks the
        smaller one at every iteration.
    callback : callable, default=None
        Called after each iteration with an :class:`IterationState`.

    Returns
    -------
    GroupARDResult
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    groups = np.asarray(groups)
    if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.shape[0]:
        raise ValueError("X must be 2-D and y 1-D with the same number of rows.")
    n_samples, n_features = X.shape
    if groups.shape != (n_features,) or not np.issubdtype(groups.dtype, np.integer):
        raise ValueError("groups must be an integer array of shape (n_features,).")
    if n_features and groups.min() < 0:
        raise ValueError("groups must be non-negative integer codes.")
    if max_iter < 1:
        raise ValueError(f"max_iter must be at least 1; got {max_iter!r}.")
    if solver not in ("auto", "primal", "dual"):
        raise ValueError(f"solver must be 'auto', 'primal' or 'dual'; got {solver!r}.")

    n_groups = int(groups.max()) + 1 if n_features else 0
    n_eff = float(n_samples if n_eff is None else n_eff)
    hyper = (alpha_1, alpha_2, lambda_1, lambda_2)
    eps = np.finfo(np.float64).eps

    Xty = X.T @ y
    yty = float(y @ y)
    alpha = float(n_eff / (yty + eps) if alpha_init is None else alpha_init)
    group_lambda = np.full(n_groups, float(lambda_init))
    active = np.ones(n_features, dtype=bool)
    coef = np.zeros(n_features)
    coef_old = None
    scores = [] if compute_score else None
    cache = _GramCache()
    converged = False

    def score_of(post, idx, d):
        present = np.unique(groups[idx])
        return _log_evidence(post, d, group_lambda[present], alpha, n_eff, hyper)

    n_iter = 0
    for n_iter in range(1, max_iter + 1):
        idx = np.flatnonzero(active)
        d = group_lambda[groups[idx]]
        post = _posterior(X, y, idx, d, alpha, Xty, yty, cache, solver)
        coef = np.zeros(n_features)
        coef[idx] = post.mu
        if scores is not None:
            scores.append(score_of(post, idx, d))

        gamma = 1.0 - d * post.diag_sigma
        g_idx = groups[idx]
        present = np.bincount(g_idx, minlength=n_groups) > 0
        gamma_sum = np.bincount(g_idx, weights=gamma, minlength=n_groups)
        coef_sq_sum = np.bincount(g_idx, weights=post.mu**2, minlength=n_groups)
        with np.errstate(divide="ignore"):
            new_lambda = (gamma_sum + 2.0 * lambda_1) / (coef_sq_sum + 2.0 * lambda_2)
        group_lambda[present] = new_lambda[present]
        with np.errstate(divide="ignore"):
            alpha = (n_eff - gamma.sum() + 2.0 * alpha_1) / (post.rss + 2.0 * alpha_2)
        if not np.isfinite(alpha):
            raise FloatingPointError(
                "The noise precision diverged (the data are fitted exactly); "
                "use alpha_2 > 0."
            )

        keep = np.isfinite(group_lambda)
        if prune:
            keep &= group_lambda < threshold_lambda
        active &= keep[groups]
        coef[~active] = 0.0

        if callback is not None:
            callback(
                IterationState(
                    iteration=n_iter,
                    coef=coef.copy(),
                    group_lambda=group_lambda.copy(),
                    alpha=alpha,
                    active=active.copy(),
                    rss=post.rss,
                )
            )

        if coef_old is not None and np.sum(np.abs(coef_old - coef)) < tol:
            converged = True
            break
        coef_old = coef
        if not active.any():
            # Nothing left to estimate; the empty model is a fixed point.
            converged = True
            break

    # Recompute the posterior under the final hyperparameters and active set, so
    # that coef, sigma, alpha and group_lambda are mutually consistent.
    idx = np.flatnonzero(active)
    coef = np.zeros(n_features)
    if idx.size:
        d = group_lambda[groups[idx]]
        post = _posterior(X, y, idx, d, alpha, Xty, yty, cache, solver, need_sigma=True)
        coef[idx] = post.mu
        sigma = post.sigma
    else:
        d = np.zeros(0)
        post = _Posterior(np.zeros(0), np.zeros(0), 0.0, yty, None)
        sigma = np.zeros((0, 0))
    if scores is not None:
        scores.append(score_of(post, idx, d))

    return GroupARDResult(
        coef=coef,
        group_lambda=group_lambda,
        alpha=float(alpha),
        active=active,
        sigma=sigma,
        n_iter=n_iter,
        converged=converged,
        scores=None if scores is None else np.asarray(scores),
    )
