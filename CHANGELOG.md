# Changelog

## 0.2.0

A rewrite for correctness, speed and compatibility with scikit-learn 1.6 and
later. See `IMPLEMENTATION_PLAN.md` for the design and `REVIEW.md` and
`CODEX_REVIEW.md` for the reviews it addresses.

### Breaking changes

- `alpha_init` is renamed `lambda_init`, and `alpha_threshold` is renamed
  `threshold_lambda`, matching `BayesianRidge` and `ARDRegression`. The old names
  raise `TypeError`. (`alpha` is the noise precision throughout.)
- `sigma_` now covers the active (unpruned) features only, with shape
  `(n_active, n_active)`, as in `ARDRegression`. `active_mask_` gives the
  features.
- `groups=None` with `prior="GroupARD"` (the default) now means one group per
  feature, which is ARD, instead of raising an error.
- Passing `groups` with `prior="Ridge"` or `prior="ARD"` raises an error instead
  of being ignored.
- `convergence_history_` is removed. Use `compute_score=True` and `scores_`, or
  the `callback` of `fit_group_ard`.
- `sample_weight` now means frequency weights: the noise update uses the total
  weight, and rows with zero weight have no effect.
- `model.py` is removed; `fit_group_ard` replaces it. The examples moved to
  `examples/`.

### Fixed

- Works with scikit-learn 1.8 and later, where every fit failed. The estimator
  no longer uses private scikit-learn functions.
- Fitting no longer crashes when features are pruned on the last iteration, and
  `coef_`, `sigma_`, `alpha_` and `lambda_` always describe the same posterior.
- Constant targets and single-sample input are handled (the latter with
  scikit-learn's standard error).
- A badly scaled column no longer causes other predictive features to be
  dropped (the pseudo-inverse is replaced by Cholesky and SVD factorisations).
- Group labels of any hashable type are accepted and never merged; fractional
  labels are no longer truncated.
- `model.py`'s Group ARD option never updated the group precisions.
- Constant columns and targets are centred exactly even when their mean is not
  exact in floating point, and a failed refit no longer leaves the previous coefficients in use with
  new feature names.
- With `fit_intercept=False` and an (almost) constant target, the noise precision
  starts from the mean square of `y` rather than from `1 / eps`, which amplified
  round-off and could give identical columns different coefficients.
- The noise update no longer loses accuracy when the fit nearly interpolates.
- Inputs whose squares overflow float64 raise a clear error asking for
  rescaling, and groups of constant columns with `lambda_1=0` are removed with
  a warning instead of producing NaN or infinite precisions.

### Added

- `RegressorMixin` behaviour: `score`, `is_regressor`, default scoring in
  cross-validation, `n_features_in_`, `feature_names_in_`, and sample-weight
  metadata routing. The estimator passes `check_estimator`.
- `predict(X, return_std=True)`.
- `compute_score` and `scores_`, `group_lambda_`, and a `ConvergenceWarning`
  when `max_iter` is reached.
- `fit_group_ard`, a NumPy/SciPy solver with `GroupARDResult` and a per-iteration
  `callback`.
- Parameter validation.
- Examples in the format of scikit-learn's gallery (`examples/plot_*.py`), and
  `scripts/render_examples.py` to save their figures.

### Performance

- The Gram matrix is computed once, the group updates are vectorised, and the
  posterior uses a feature-space or sample-space factorisation, whichever is
  smaller. On the benchmark cases in the README, fits are 24 to 260 times
  faster, and problems with many more features than samples no longer need a
  features × features matrix during iterations.
- Fits with more features than samples no longer run an SVD at every iteration
  when they nearly interpolate the data. Centring leaves one empty direction in
  the sample space, which made the matrix look badly conditioned; it is now
  rotated out. A fit with 200 samples and 1000 features went from 3.7 s to 0.4 s.

### Packaging

- Requires scikit-learn 1.6 or later (previously 1.7.2), and declares NumPy
  (1.22.4 or later) and SciPy (1.9 or later; 1.8 crashes inside its bundled
  OpenBLAS on Apple Silicon) directly. CI tests scikit-learn 1.6.1 to 1.10.0, the minimum dependency
  versions, the built wheel, and scikit-learn pre-releases weekly.
