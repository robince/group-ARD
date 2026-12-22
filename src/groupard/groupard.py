"""scikit-learn estimator for Group ARD regression."""

from __future__ import annotations

import numbers
import warnings

import numpy as np
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.utils.validation import check_is_fitted, validate_data

from ._solver import fit_group_ard

_PRIORS = ("Ridge", "ARD", "GroupARD")


class GroupARDRegression(RegressorMixin, BaseEstimator):
    """Bayesian linear regression with a group-sparse ARD prior.

    Features in the same group share one prior precision, ``w_j ~ N(0, 1 /
    lambda_{g(j)})``. The precisions and the noise precision are estimated by
    maximising the evidence (type-II maximum likelihood), and groups whose
    precision exceeds ``threshold_lambda`` are pruned. With one group per feature
    this is :class:`~sklearn.linear_model.ARDRegression`; with a single group and
    no pruning it is :class:`~sklearn.linear_model.BayesianRidge`.

    Parameters
    ----------
    prior : {'GroupARD', 'ARD', 'Ridge'}, default='GroupARD'
        ``'GroupARD'`` uses ``groups``; ``'ARD'`` gives every feature its own
        precision; ``'Ridge'`` uses one precision for all features and never
        prunes (empirical-Bayes ridge, as in ``BayesianRidge``).
    groups : array-like of shape (n_features,), default=None
        Group label of each feature, of any hashable type; labels that compare
        equal are the same group. Only used with ``prior='GroupARD'``; ``None``
        puts each feature in its own group.
    extend_groups : bool, default=False
        If the number of labels differs from the number of features, truncate
        the labels, or put the extra features into one new group, instead of
        raising an error.
    max_iter : int, default=300
        Maximum number of iterations.
    tol : float, default=1e-3
        Stop when the L1 norm of the change in ``coef_`` falls below ``tol``.
    alpha_1, alpha_2 : float, default=1e-6
        Shape and rate of the Gamma hyperprior on the noise precision.
    lambda_1, lambda_2 : float, default=1e-6
        Shape and rate of the Gamma hyperprior on each group's precision.
    lambda_init : float, default=1.0
        Initial weight precision of every group.
    threshold_lambda : float, default=1e4
        Groups whose precision exceeds this are pruned. Ignored when
        ``prior='Ridge'``. The precision is in units of 1 / coef**2, so this
        threshold depends on the scale of ``X`` and ``y``.
    compute_score : bool, default=False
        Whether to record the log evidence at each iteration in ``scores_``.
    fit_intercept : bool, default=True
        Whether to fit an intercept. The intercept has a flat prior.
    copy_X : bool, default=True
        If False, ``X`` may be overwritten.
    verbose : bool, default=False
        Print a message on convergence.

    Attributes
    ----------
    coef_ : ndarray of shape (n_features,)
        Posterior mean of the weights; zero for pruned features.
    intercept_ : float
        Intercept.
    alpha_ : float
        Estimated noise precision.
    lambda_ : ndarray of shape (n_features,)
        Estimated weight precision of each feature (its group's precision).
    group_lambda_ : ndarray of shape (n_groups,)
        Estimated precision of each group.
    sigma_ : ndarray of shape (n_active, n_active)
        Posterior covariance of the weights of the active features, as in
        ``ARDRegression``. ``active_mask_`` gives the features.
    active_mask_ : ndarray of shape (n_features,), dtype=bool
        Features that were not pruned.
    groups_ : ndarray of shape (n_features,)
        Integer group code of each feature, ``0 .. n_groups - 1``, in sorted
        order of the labels, or in order of first appearance if the labels
        cannot be sorted.
    scores_ : ndarray of shape (n_iter_ + 1,)
        Log evidence plus log hyperprior at each iteration and for the final
        posterior, if ``compute_score=True``; otherwise empty.
    n_iter_ : int
        Number of iterations run.
    X_offset_ : ndarray of shape (n_features,)
        Weighted mean of ``X``, subtracted before fitting (zeros if
        ``fit_intercept=False``).
    X_scale_ : ndarray of shape (n_features,)
        Always ones; kept for compatibility with scikit-learn's linear models.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Feature names seen during fit, when ``X`` has string column names.
    """

    def __init__(
        self,
        *,
        prior="GroupARD",
        groups=None,
        extend_groups=False,
        max_iter=300,
        tol=1e-3,
        alpha_1=1e-6,
        alpha_2=1e-6,
        lambda_1=1e-6,
        lambda_2=1e-6,
        lambda_init=1.0,
        threshold_lambda=1e4,
        compute_score=False,
        fit_intercept=True,
        copy_X=True,
        verbose=False,
    ):
        self.prior = prior
        self.groups = groups
        self.extend_groups = extend_groups
        self.max_iter = max_iter
        self.tol = tol
        self.alpha_1 = alpha_1
        self.alpha_2 = alpha_2
        self.lambda_1 = lambda_1
        self.lambda_2 = lambda_2
        self.lambda_init = lambda_init
        self.threshold_lambda = threshold_lambda
        self.compute_score = compute_score
        self.fit_intercept = fit_intercept
        self.copy_X = copy_X
        self.verbose = verbose

    def fit(
        self, X: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | float | None = None
    ) -> "GroupARDRegression":
        """Fit the model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.
        y : array-like of shape (n_samples,)
            Target values.
        sample_weight : array-like of shape (n_samples,), default=None
            Frequency weights: a weight of 2 is equivalent to repeating the row.

        Returns
        -------
        self : object
            Fitted estimator.
        """
        self._check_params()
        # validate_data replaces the feature metadata, so if a later check fails, an
        # earlier fit's coefficients must not be used with the new feature names.
        if hasattr(self, "coef_"):
            del self.coef_
        X, y = validate_data(
            self,
            X,
            y,
            dtype=np.float64,
            force_writeable=True,
            y_numeric=True,
            ensure_min_samples=2,
        )
        # Always work on a float64 copy of y: it may share memory with X, which
        # is modified in place when copy_X=False.
        y = np.array(y, dtype=np.float64, copy=True)
        n_features = X.shape[1]
        sample_weight = _check_sample_weight(sample_weight, X.shape[0])
        groups = self._group_codes(n_features)

        if sample_weight is not None:
            # Rows with zero weight do not contribute to a frequency-weighted fit.
            positive = sample_weight > 0
            X, y, sample_weight = X[positive], y[positive], sample_weight[positive]
        elif self.copy_X:
            X = X.copy()
        n_eff = X.shape[0] if sample_weight is None else float(sample_weight.sum())

        # The computed mean of constant data can be off by round-off, so use the
        # constant itself; centring then gives exact zeros here and in predict.
        y_mean = y[0] if np.all(y == y[0]) else np.average(y, weights=sample_weight)
        y_var = np.average((y - y_mean) ** 2, weights=sample_weight)
        if self.fit_intercept:
            X_offset = np.average(X, axis=0, weights=sample_weight)
            X_offset = np.where(np.all(X == X[0], axis=0), X[0], X_offset)
            X -= X_offset
            y -= y_mean
        else:
            X_offset = np.zeros(n_features)
        if sample_weight is not None:
            sqrt_sw = np.sqrt(sample_weight)
            X *= sqrt_sw[:, None]
            y *= sqrt_sw

        # As in scikit-learn, the noise starts at the variance of y. Without an
        # intercept, that would be (almost) no noise for a constant target that the
        # model may not fit at all, so then start from the mean square instead.
        if not self.fit_intercept:
            y_mean_sq = y_var + y_mean**2
            if y_var < 1e-8 * y_mean_sq:
                y_var = y_mean_sq

        result = fit_group_ard(
            X,
            y,
            groups,
            n_eff=n_eff,
            prune=self.prior != "Ridge",
            max_iter=self.max_iter,
            tol=self.tol,
            threshold_lambda=self.threshold_lambda,
            lambda_init=self.lambda_init,
            alpha_init=1.0 / (y_var + np.finfo(np.float64).eps),
            alpha_1=self.alpha_1,
            alpha_2=self.alpha_2,
            lambda_1=self.lambda_1,
            lambda_2=self.lambda_2,
            compute_score=self.compute_score,
        )
        no_information = np.flatnonzero(result.group_lambda == 0)
        if no_information.size:
            warnings.warn(
                f"Groups with codes {no_information.tolist()} (see groups_) have only "
                "constant columns, so they carry no information and, with "
                "lambda_1=0, have no finite precision estimate; they were removed.",
                UserWarning,
            )
        if result.converged:
            if self.verbose:
                print(f"Converged after {result.n_iter} iterations")
        else:
            warnings.warn(
                f"GroupARDRegression did not converge within max_iter={self.max_iter} "
                "iterations; consider increasing max_iter or tol.",
                ConvergenceWarning,
            )

        self.coef_ = result.coef
        self.alpha_ = result.alpha
        self.group_lambda_ = result.group_lambda
        self.lambda_ = result.group_lambda[groups]
        self.sigma_ = result.sigma
        self._sigma_factor = result.sigma_factor
        self.active_mask_ = result.active
        self.groups_ = groups
        self.scores_ = result.scores if result.scores is not None else np.empty(0)
        self.n_iter_ = result.n_iter
        self.X_offset_ = X_offset
        self.X_scale_ = np.ones(n_features)
        if self.fit_intercept:
            self.intercept_ = float(y_mean - X_offset @ self.coef_)
        else:
            self.intercept_ = 0.0
        return self

    def __sklearn_is_fitted__(self) -> bool:
        # validate_data sets n_features_in_ before the remaining checks in fit,
        # so a failed first fit must not look fitted.
        return hasattr(self, "coef_")

    def predict(
        self, X: ArrayLike, return_std: bool = False
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Predict using the fitted model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples.
        return_std : bool, default=False
            Whether to also return the standard deviation of the posterior
            predictive distribution.

        Returns
        -------
        y_mean : ndarray of shape (n_samples,)
            Predictive mean.
        y_std : ndarray of shape (n_samples,)
            Predictive standard deviation, ``sqrt(1 / alpha_ + x' sigma_ x)``
            with ``x`` the active features centred by ``X_offset_``, as in
            ``BayesianRidge``. It is conditional on the estimated hyperparameters
            and omits the uncertainty of the intercept. The quadratic form is
            computed from a factor of ``sigma_``, which stays accurate when the
            posterior variances span many orders of magnitude. Only returned if
            ``return_std=True``.
        """
        check_is_fitted(self)
        X = validate_data(self, X, dtype=np.float64, reset=False)
        y_mean = X @ self.coef_ + self.intercept_
        if not return_std:
            return y_mean
        active = self.active_mask_
        Xa = X[:, active] - self.X_offset_[active]
        var = 1.0 / self.alpha_ + np.sum((Xa @ self._sigma_factor.T) ** 2, axis=1)
        return y_mean, np.sqrt(var)

    def _check_params(self):
        if self.prior not in _PRIORS:
            raise ValueError(
                f"The 'prior' parameter of {type(self).__name__} must be one of "
                f"{list(_PRIORS)}. Got {self.prior!r} instead."
            )
        _check_number("max_iter", self.max_iter, numbers.Integral, low=1)
        _check_number("tol", self.tol, numbers.Real, low=0)
        for name in ("alpha_1", "alpha_2", "lambda_1", "lambda_2"):
            _check_number(name, getattr(self, name), numbers.Real, low=0)
        _check_number("lambda_init", self.lambda_init, numbers.Real, low=0, open_low=True)
        _check_number(
            "threshold_lambda", self.threshold_lambda, numbers.Real, low=0, open_low=True
        )
        for name in ("extend_groups", "compute_score", "fit_intercept", "copy_X", "verbose"):
            if not isinstance(getattr(self, name), (bool, np.bool_)):
                raise ValueError(
                    f"The '{name}' parameter of GroupARDRegression must be a bool. "
                    f"Got {getattr(self, name)!r} instead."
                )

    def _group_codes(self, n_features):
        """Map ``groups`` to integer codes ``0 .. n_groups - 1``."""
        if self.prior != "GroupARD":
            if self.groups is not None:
                raise ValueError(
                    f"groups must be None when prior={self.prior!r}; use "
                    "prior='GroupARD' to fit with groups."
                )
            if self.prior == "Ridge":
                return np.zeros(n_features, dtype=np.intp)
            return np.arange(n_features, dtype=np.intp)
        if self.groups is None:
            return np.arange(n_features, dtype=np.intp)

        labels = _group_labels(self.groups)
        n_labels = len(labels)
        if n_labels != n_features and not self.extend_groups:
            raise ValueError(
                f"groups has {n_labels} labels but X has {n_features} features; "
                "set extend_groups=True to truncate or extend the labels."
            )
        labels = labels[:n_features]
        try:
            ordered = sorted(set(labels))
        except TypeError:  # labels of mixed or unorderable types
            ordered = list(dict.fromkeys(labels))
        code_of = {label: code for code, label in enumerate(ordered)}
        codes = np.array([code_of[label] for label in labels], dtype=np.intp)
        if codes.size < n_features:
            # Put the extra features into one new group.
            new_code = len(ordered)
            codes = np.concatenate(
                [codes, np.full(n_features - codes.size, new_code, dtype=np.intp)]
            )
        return codes


def _group_labels(groups):
    """Return the group labels as a list of hashable scalars, rejecting 2-D input."""
    if isinstance(groups, (str, bytes)):
        raise ValueError("groups must be a sequence of labels, not a single string.")
    ndim = getattr(groups, "ndim", None)  # arrays, pandas Series/Index/DataFrame
    if ndim is not None and ndim != 1:
        raise ValueError(f"groups must be 1-D; got a {ndim}-D {type(groups).__name__}.")
    try:
        labels = groups.tolist() if hasattr(groups, "tolist") else list(groups)
    except TypeError:
        raise ValueError(
            f"groups must be a 1-D sequence of labels; got {type(groups).__name__}."
        ) from None
    if not all(_is_hashable(label) for label in labels):
        raise ValueError("groups must be 1-D, with one hashable label per feature.")
    return labels


def _is_hashable(value):
    try:
        hash(value)
    except TypeError:
        return False
    return True


def _check_number(name, value, kind, low, open_low=False):
    """Raise ValueError unless ``value`` is a ``kind`` number above ``low``."""
    ok = isinstance(value, kind) and not isinstance(value, (bool, np.bool_))
    if ok:
        ok = value > low if open_low else value >= low
    if not ok:
        kind_name = "an int" if kind is numbers.Integral else "a float"
        bracket = "(" if open_low else "["
        raise ValueError(
            f"The '{name}' parameter of GroupARDRegression must be {kind_name} in the "
            f"range {bracket}{low}, inf]. Got {value!r} instead."
        )


def _check_sample_weight(sample_weight, n_samples):
    """Validate frequency weights; return None or a float64 array."""
    if sample_weight is None:
        return None
    sw = np.asarray(sample_weight)
    if np.iscomplexobj(sw):
        raise ValueError("Complex data not supported in sample_weight.")
    sw = sw.astype(np.float64, copy=False)
    if sw.ndim == 0:
        sw = np.full(n_samples, float(sw))
    if sw.ndim != 1 or sw.shape[0] != n_samples:
        raise ValueError(
            f"sample_weight.shape == {sw.shape}, expected {(n_samples,)}!"
        )
    if not np.all(np.isfinite(sw)):
        raise ValueError("sample_weight must be finite.")
    if np.any(sw < 0):
        raise ValueError("sample_weight must be non-negative.")
    if not sw.sum() > 0:
        raise ValueError("Sample weights must contain at least one non-zero number.")
    return sw
