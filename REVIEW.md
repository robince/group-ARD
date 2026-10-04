# group-ARD review (2026-10-04)

I made no code changes. One side effect: `uv run` rebuilt `.venv` for Python 3.13.

The statistics are correct, but the package does not work on current sklearn. All 9 tests
pass on the installed sklearn 1.7.2. On 1.8.0 and 1.9.1 (1.9.1 is the latest release),
every `fit()` call crashes. I ran the code against sklearn 1.3.2, 1.5.2, 1.7.2, 1.8.0 and
1.9.1, and against sklearn's own estimators.

## Statistical correctness

The update rules are the standard MacKay/Tipping fixed-point updates, written correctly:

- γᵢ = 1 − αᵢΣᵢᵢ
- group precision α_k = (Σ_{i∈k}γᵢ + 2λ₁)/(Σ_{i∈k}μᵢ² + 2λ₂)
- noise precision β, using Tipping's log-scale Gamma hyperprior

As a numerical check, `prior='Ridge'` matches `BayesianRidge` to about 1e-12, and
`prior='ARD'` matches `ARDRegression` to about 2e-9, including the reported `alpha_` and
`lambda_`. These comparisons would make much stronger tests than the current ones, which
only compare the estimator against itself.

## Bugs, most serious first

1. **Broken on sklearn ≥ 1.8** (`groupard.py:86`). `_preprocess_data` now returns 6 values.
   It also applies the √(sample weight) scaling itself by default. So just unpacking 6
   values would apply sample weights twice, because the `_rescale_data` call at line 97
   would scale the data again.
2. **Crash when pruning happens on the last iteration** (`groupard.py:196-198`).
   `Sigma_hat` was computed with the old active set, but `active_idx` comes from the new
   one. With small `max_iter` this crashed 324 of 1200 random fits. I saw 0 crashes when
   fits converged normally, but any slow fit that reaches `max_iter` is exposed. Related:
   `coef_` is the posterior mean under the previous iteration's α and β, while `alpha_`
   and `lambda_` report the updated values (a gap of about 3e-4 in my test). sklearn's
   `ARDRegression` fixes both by recomputing Σ and μ once after the loop.
3. **Sample weights handled wrongly in the β update** (line 147). It uses `len(X)` where
   it should use `sample_weight.sum()`, which is what `BayesianRidge` does. With all
   weights set to 2, the noise precision comes out as 6.6, but duplicating the data gives
   13.6 (the true value is 11.1).
4. **Constant `y` crashes**: `1/np.var(y)` gives inf. sklearn adds an eps here.
5. **Group labels are forced to `int`**. String labels raise an error, and float labels
   are silently truncated (0.5 is merged into group 0). Calling
   `np.unique(groups, return_inverse=True)` on the raw labels fixes this.
6. **`model.py` never actually runs Group ARD.** Line 13 accepts `'Group ARD'`, but the
   update at line 49 checks for `'GroupARD'`, so the group precisions stay at their
   starting value of 1e-5 and the fit is close to plain least squares. `example.py` uses
   this path, so `plots/group-ard.png` may not show Group ARD at all.
7. **It isn't a full sklearn regressor.** Without `RegressorMixin` there is no `score()`,
   `is_regressor()` returns False, and `n_features_in_` is never set. `check_estimator`
   fails 4 checks.

## Scientific and conceptual improvements

- **The pruning threshold depends on the units of `y`.** Scaling `y` by 0.01 prunes every
  feature, giving R² = 0. sklearn's `ARDRegression` has the same problem. A threshold on
  α/β (prior variance relative to noise variance) does not depend on the units of `y`. A
  threshold on α·‖xᵢ‖²/β also does not depend on the scale of X. For groups, you could
  threshold on each group's Σγ (its effective degrees of freedom).
- **Pruning is permanent.** Tipping & Faul's fast marginal-likelihood method can add groups
  back and is much faster when there are many features and few survive. It extends to
  groups naturally. Zhang & Rao's BSBL is the step after that, adding correlation within
  each group.
- **Convergence is not reported.** The stopping test is an absolute L1 change in the
  coefficients, which depends on units, and MacKay updates don't always increase the
  evidence. Consider a relative tolerance, an optional log-evidence trace (`BayesianRidge`
  has `compute_score`/`scores_`), and a `ConvergenceWarning` when `max_iter` is reached.
  Right now that case is silent.
- **The naming clashes with sklearn.** `alpha_init` and `alpha_threshold` refer to the
  weight precisions, but the fitted attribute for those is `lambda_`. Worse,
  `BayesianRidge(alpha_init=...)` means the *noise* precision. I'd suggest renaming to
  `lambda_init` and `threshold_lambda`, with a deprecation period.
- **Add `predict(..., return_std=True)`.** The predictive variance is 1/β + diag(XΣXᵀ),
  which is cheap once `sigma_` exists, and it is a main reason to use a Bayesian model.

## Speed

- Compute XᵀX and Xᵀy once, before the loop. At the moment they are recomputed every
  iteration.
- Replace `pinvh` with a Cholesky factorisation of I + β·D^-½XᵀXD^-½. Because α ranges
  from about 1e-6 to 1e4, this rescaled form is much better conditioned.
- Replace the Python loops with `alpha[groups]` and `np.bincount`.
- When there are fewer samples than features, use the Woodbury identity, as
  `ARDRegression` does.

I wrote a quick prototype of the first three changes. It gives the same coefficients
(within 1e-9) and is 10–20× faster:

| Data size     | Current | Prototype |
|---------------|---------|-----------|
| n=300, p=600  | 6.0s    | 0.21s     |
| n=200, p=1500 | 18.2s   | 0.80s     |
| n=2000, p=400 | 0.27s   | 0.02s     |

Also, `convergence_history_` keeps a full copy of the coefficients every iteration, so it
should be opt-in.

## Supporting several sklearn versions

You don't need branches. Keep one codebase and test it against several sklearn versions.
Every break so far has come from private APIs: `LinearModel`, `_preprocess_data`,
`_rescale_data`, `_set_intercept`, `_decision_function` and `_check_sample_weight`.
Replacing them takes about 25 lines of your own code: weighted centering, √(weight)
scaling, `intercept = y_off − X_off·coef`, and `X @ coef + intercept`.

1. Put the algorithm in a pure numpy/scipy function, such as
   `fit_group_ard(X, y, groups, ...)` that returns a dataclass. `model.py` could become
   this. That function then doesn't depend on sklearn at all.
2. Make the estimator a thin wrapper on public base classes:
   `class GroupARDRegression(RegressorMixin, BaseEstimator)`.
3. The remaining version differences are in public APIs: `validate_data` versus
   `self._validate_data`, and `__sklearn_tags__` versus `_more_tags`. Handle these with a
   small `_compat.py`, or use the `sklearn-compat` helper package, which sklearn
   maintainers wrote for this purpose. `check_X_y` plus setting `n_features_in_` yourself
   is also fine.
4. Add `parametrize_with_checks` to the tests. In CI, run
   `uv run --with scikit-learn==X pytest` on the oldest and newest supported versions,
   plus a pre-release job to catch breaks early.
5. Change the `pyproject.toml` lower bound to the oldest version you test. The current
   `>=1.7.2` is stricter than needed, since the code runs on 1.3–1.7, and nothing blocks
   1.8+, where it actually breaks.

Branches only make sense if you need to ship fixes to people stuck on old sklearn
versions, which seems unlikely here.

I'd start with the decoupled rewrite: it fixes 1.8+, bugs 1–5 and 7, and the speed work in
one pass, with the sklearn comparisons as regression tests.
