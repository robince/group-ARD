# group-ARD implementation plan (for review)

Date: 2026-10-04. Based on `REVIEW.md` (Claude) and `CODEX_REVIEW.md` (Codex), both of
revision `f53bfaa`. Target release: **0.2.0**.

## Goals

1. Works on every sklearn release from 1.6 through 1.9.1, plus pre-releases. All of it
   lives in one codebase with no version branches.
2. Behaves like a standard sklearn regressor. It passes `check_estimator`. Its names,
   attributes and behaviour match `ARDRegression` and `BayesianRidge` wherever the models
   overlap. In those overlapping cases, the tests check numerical agreement with them.
3. Fixes every correctness defect that either review found (see the table at the end).
4. A faster and better-conditioned solver: the prototype ran 10 to 20 times faster and
   gave the same coefficients. A second form of the solver handles the case where
   there are more features than samples.
5. Writes down the statistical assumptions, so that users can see what the prior
   implies.

Not in scope for 0.2.0: multi-output `y`, sparse `X`, float32 support, and the research
extensions in Phase 5.

## Decisions to confirm

Each decision has a recommendation, and the rest of this plan assumes it. A change to
one of these affects only the phases named in its row.

| # | Decision | Recommendation | Why | Affects |
|---|---|---|---|---|
| D1 | Oldest supported sklearn | **1.6** | `validate_data` and `__sklearn_tags__` became public in 1.6, so we need no compatibility shim. Supporting older versions would need `sklearn-compat`, for little benefit. The current `>=1.7.2` is stricter than needed. | 3 |
| D2 | Meaning of `sample_weight` | **Frequency weights**: weight 2 means the same as repeating the row. | This is sklearn's convention and what `BayesianRidge` does. It also makes zero-weight rows have no effect. Heteroscedastic precision weights would need a separate parameter later. | 1, 2 |
| D3 | Renaming the weight-precision parameters | **Rename outright:** `alpha_init` becomes `lambda_init`, and `alpha_threshold` becomes `threshold_lambda`. | These are the names `BayesianRidge` and `ARDRegression` use. The package is not on PyPI, and old calls fail loudly with a `TypeError`. We will **not** reuse `alpha_init` for the noise precision, because old code would then silently change meaning. | 2 |
| D4 | What `groups=None` means | **One group per feature, which is ARD.** | `check_estimator` builds the estimator with default parameters and changes `n_features`, so the defaults must fit. Today, `groups=None` with `prior='GroupARD'` raises an error. | 2 |
| D5 | Shape of `sigma_` | **Active features only**, of shape `(n_active, n_active)`, as `ARDRegression` does. `active_mask_` maps it back to features. | A full `p × p` matrix uses about 800 MB at 10,000 features, even after heavy pruning. | 1, 2 |
| D6 | `convergence_history_` | **Remove it.** Add `scores_` (when `compute_score=True`), and give the solver function a `callback` hook for diagnostics. | The current history mixes values from different iterations, leaves out the final one, and keeps a full copy of the coefficients every iteration. | 1, 2, 4 |
| D7 | The `prior` parameter | **Keep it** (`'Ridge'`, `'ARD'` or `'GroupARD'`). Raise an error when `groups` is given with `'Ridge'` or `'ARD'`. | It is used in existing code. Today a `groups` argument is silently ignored in those modes. | 2 |
| D8 | Predictive standard deviation | **Match `BayesianRidge`:** `sqrt(1/alpha_ + (x − X_offset_)ᵀ Σ (x − X_offset_))`, with the quadratic form computed from the covariance factor. | This allows a parity test. It leaves out the intercept's own uncertainty, `1/(β·N)`, which is small, and the docs will say so. | 2 |

## Target architecture

```
src/groupard/
  __init__.py      exports GroupARDRegression, fit_group_ard, GroupARDResult
  _solver.py       uses only NumPy and SciPy, no sklearn imports
  groupard.py      sklearn adapter: validation, preprocessing, attributes, predict
tests/
  test_solver.py          posterior identities, primal = dual, stationarity
  test_estimator.py       API behaviour, validation, sample weights, edge cases
  test_sklearn_parity.py  agreement with BayesianRidge and ARDRegression
  test_sklearn_checks.py  parametrize_with_checks
  test_invariances.py     permutation, relabelling, rotation, scaling
benchmarks/bench_fit.py   timing script, not run in CI
examples/                 replaces example.py, skl_example*.py and model.py
.github/workflows/ci.yml
```

The estimator imports only these public sklearn names: `BaseEstimator`,
`RegressorMixin`, `validate_data`, `check_is_fitted` and `ConvergenceWarning`. It no
longer imports `LinearModel`, `_preprocess_data`, `_rescale_data`, `_set_intercept`,
`_decision_function`, `_check_sample_weight` or `sklearn.utils._param_validation`.
Breakage on new sklearn releases came from these private names, and sklearn makes no
stability promise for them.

---

## Phase 0: Tests that pin the bugs, and the CI skeleton (size S)

This phase comes first so that every later PR shows its effect on these tests.

- Add the regression tests listed below, each marked `xfail(strict=True)` and linked
  to its finding ID. Each later fix removes its marker.
- Add a GitHub Actions workflow with the version matrix from Phase 3. It starts out
  failing on sklearn 1.8 and newer.
- Add `pandas` to the dev dependencies, so the feature-name checks run.

## Phase 1: Solver core in `_solver.py` (size M)

### Interface

```python
@dataclass(frozen=True)
class GroupARDResult:
    coef: np.ndarray          # (p,); zero for pruned features
    group_lambda: np.ndarray  # (G,) weight precision for each group
    alpha: float              # noise precision
    active: np.ndarray        # (p,) bool
    sigma: np.ndarray         # (k, k) posterior covariance of the active features
    sigma_factor: np.ndarray  # (m, k) with sigma = sigma_factor.T @ sigma_factor
    n_iter: int
    converged: bool
    scores: np.ndarray | None # log evidence at each iteration, if requested

def fit_group_ard(
    X, y, groups, *, n_eff, prune=True, max_iter=300, tol=1e-3,
    threshold_lambda=1e4, lambda_init=1.0, alpha_init=None,
    alpha_1=1e-6, alpha_2=1e-6, lambda_1=1e-6, lambda_2=1e-6,
    compute_score=False, solver="auto", callback=None,
) -> GroupARDResult
```

- The caller passes `X` and `y` already centred and weighted. `groups` holds integer
  codes from 0 to G−1. `n_eff` is the sum of the weights. It defaults to the number
  of rows, which is right only for unweighted data; the docstring says so.
- Ridge mode is a single group with `prune=False`. ARD mode is one group per feature.
  One code path covers all three priors.
- `solver` takes `"auto"`, `"primal"` or `"dual"`. The tests use it to force each form;
  the estimator always passes `"auto"`.
- `callback(state)` runs once per iteration with a read-only snapshot. The examples
  that plot per-iteration R² use it, and it replaces `convergence_history_`.

### Numerical specification

Notation: `d_j = λ_{g(j)}` for each active feature j, `D = diag(d)`, `Z = X D^{-1/2}`.
Here λ is the weight precision and β the noise precision. `n_eff` replaces `len(X)`
everywhere. (This section was revised after the Phase 1 Codex review.)

**Primal form,** for when k ≤ n (k is the number of active features):
- `M = I_k + β·ZᵀZ = L Lᵀ` (Cholesky). Every eigenvalue of M is at least 1 in exact
  arithmetic, but when `β·ZᵀZ` is huge the identity is lost to rounding, and
  Cholesky can fail or become inaccurate; the SVD form below then takes over. This
  replaces `pinvh`, whose relative cut-off threw away valid directions (Codex
  finding 7).
- `μ = β D^{-1/2} M^{-1} Zᵀy` (via `cho_solve`)
- `γ_j = 1 − d_j Σ_jj = 1 − colsum((L^{-1})²)_j`, exactly 0 for an all-zero column.
  For columns with `β‖z_j‖² < 1e-4` this subtraction loses relative accuracy, so
  they use the equivalent `γ_j = [M^{-1}(M − I)]_jj`, at O(k²) per such column.
- `log|Σ| = −Σ log d − 2 Σ log L_ii`
- `ZᵀZ` and `Zᵀy` come from `G = XᵀX` and `Xᵀy`, computed once. The active set only
  ever shrinks, so each later iteration just takes a subset with `np.ix_`.
- The residual sum of squares is `yᵀy − 2μᵀXᵀy + μᵀGμ`. If this falls below
  `1e-6·yᵀy`, the subtraction loses precision, so we instead compute `y − Xμ`
  directly at O(nk) cost.

**Dual form (Woodbury),** for when k > n:
- `B = I_n + β·Z Zᵀ = R Rᵀ` (Cholesky), with the same caveat as M.
- `μ = β D^{-1/2} Zᵀ B^{-1} y`
- The residual is exactly `y − Xμ = B^{-1} y`, so there is no subtraction to lose
  precision.
- `γ_j = β‖R^{-1}z_j‖²`, which avoids the cancellation in `1 − d_j Σ_jj`.
- `log|Σ| = −Σ log d − 2 Σ log R_ii`, using Sylvester's identity `|M| = |B|`.
- Cost is O(n²k + n³) per iteration, against O(k³) for the primal form.

**SVD form,** for badly conditioned problems: with the thin SVD `Z = U S Vᵀ` and
`t_r = β s_r²`, `M^{-1} = V diag(1/(1+t)) Vᵀ` plus the projector onto the null space
of Z (zero when V is square). Then `μ = β D^{-1/2} V (s ⊙ (Uᵀy)/(1+t))`,
`γ = (t/(1+t)) · (V∘V)`, `log|Σ| = −Σ log d − Σ log(1+t)`, and the residual is
`U((Uᵀy)/(1+t))`, plus `y − UUᵀy` only when U does not span the sample space. The
identity term is exact, so nothing is lost when `t` is huge. For the returned
covariance of a wide design (k > n), the null-space part comes from a full SVD, so
`M^{-1} = V_full diag(1/(1+t), 1, …, 1) V_fullᵀ` is a sum of positive terms and
stays positive semi-definite. The final posterior of a wide design always uses
this form, so the dual Cholesky form is used only during iterations.

**Covariance factor.** The result also carries `F` with `Σ = FᵀF` (`F = L^{-1}D^{-1/2}`
from the primal form, or `diag(√f) V_fullᵀ D^{-1/2}` from the SVD form). Quadratic
forms `xᵀΣx = ‖Fx‖²` are sums of positive terms, so they stay accurate even when
the variances span more than about 1e16 in directions that mix features, which a
dense `Σ` cannot represent. The Cholesky forms have relative error about `eps·t_max` in the
smallest posterior variances, so the SVD form is used when an upper bound on
`t_max` (the trace of `βZᵀZ`, or, if that is too large, the largest absolute row
sum of the formed matrix) exceeds `1e-6/eps` during iterations, or `1/sqrt(eps)`
for the final posterior that gives `sigma_`. It is also used if Cholesky fails.

With `"auto"`, the choice is made again at every iteration. A problem with more
features than samples starts in the dual form and moves to the primal form once
pruning brings k down to n or below. At that point the Gram matrix of the remaining
active columns is computed once.

**One iteration.** This is the same order as `ARDRegression` and `BayesianRidge`,
which keeps the parity tests exact.
1. Compute the posterior (μ, γ) and the residual sum of squares. If
   `compute_score` is set, record the log evidence for this posterior and the
   current hyperparameters, before they are updated (as `BayesianRidge` does).
2. Clip γ below at 0, which only removes round-off.
3. Noise precision: `β ← (n_eff − Σγ + 2α₁) / (rss + 2α₂)`. The numerator can be
   zero or negative when `n_eff` is below the number of well-determined parameters,
   for example with frequency weights that sum to 1. In that case use the EM
   update `β ← (n_eff + 2α₁) / (rss + Σγ/β + 2α₂)`, which is always positive.
4. Sum γ and μ² within each group with `np.bincount`, then set
   `λ_g ← (Σ_{j∈g} γ_j + 2λ₁) / (Σ_{j∈g} μ_j² + 2λ₂)` for each active group. If the
   numerator is 0 (no evidence for any variance, e.g. an all-zero column with
   `λ₁ = 0`) or the denominator is 0, set `λ_g = inf`. No 0/0 is evaluated.
5. Keep only groups with finite, positive λ and, if pruning is on, `λ_g <
   threshold_lambda`. Set coefficients of dropped features to 0.
6. Stop if `iter > 0 and ‖μ − μ_prev‖₁ < tol` (sklearn's convergence test), or if
   no features are active.

**After the loop:** if any feature is active, compute the posterior again from the
final λ and β, and the active set. This fixes the crash and the mismatched outputs
(finding R2/C2). If none are active, `coef = 0`, `sigma` has shape `(0, 0)`, and β is
set to the optimum of the empty model, `(n_eff + 2α₁)/(yᵀy + 2α₂)`. If `max_iter`
was reached without converging, set `converged=False`; the estimator then issues a
`ConvergenceWarning`. With `compute_score`, a final score for this posterior is
appended, so `scores` has `n_iter + 1` entries.

**Initial values:** `β₀ = 1/(yᵀy/n_eff + eps)` if `alpha_init` is None, which is
`1/(var(y) + eps)` for centred data; the estimator passes `1/(weighted var(y) +
eps)` explicitly, as sklearn does. `λ₀ = lambda_init`. This fixes the crash on a
constant `y` (R4/C5).

**Log evidence:** this follows `BayesianRidge`'s convention, with Gamma hyperpriors on
log precision as in Tipping's Appendix A.
`L = Σ_{active g}(λ₁ log λ_g − λ₂ λ_g) + α₁ log β − α₂ β + ½[Σ_{active j} log d_j +
n_eff log β − β·rss − Σ_j d_j μ_j² + log|Σ| − n_eff log 2π]`.
With a single group this is `BayesianRidge`'s score. The tests check every entry
except the last: `BayesianRidge` computes its final score from the previous
iteration's coefficients with the new residual, whereas ours uses the final
posterior throughout.

### Phase 1 tests (`test_solver.py`)

- Posterior identities on small problems, against `np.linalg.inv`:
  `coef = βΣXᵀy` and `Σ = (βXᵀX + D)^{-1}`. These must hold for every `max_iter` from
  1 to 5.
- The primal and dual forms agree to 1e-9 after one iteration (fixed
  hyperparameters) on problems with n > p, n < p, duplicated columns, and highly
  correlated columns. After 10 iterations they agree to 1e-10 on the
  well-conditioned design and 1e-6 on the others, because the fixed-point
  iteration amplifies round-off by roughly the condition number.
- Stationarity: at tight convergence, a finite-difference gradient of the evidence
  with respect to each `log λ_g` is close to 0. This reproduces Codex's independent
  check.
- Badly scaled columns, with feature scales 1e-6, 1 and 1e6: in ARD mode with
  `λ₂ → 0`, each coefficient scales by the inverse of its feature's scale, and no
  predictive feature is dropped. This is a regression test for the `pinvh` problem.
- Everything pruned: the result is `coef = 0`, `sigma` has shape `(0, 0)`, and
  nothing crashes.

## Phase 2: Rewrite the estimator on the public sklearn API (size M)

```python
class GroupARDRegression(RegressorMixin, BaseEstimator):
    def __init__(self, *, prior="GroupARD", groups=None, extend_groups=False,
                 max_iter=300, tol=1e-3, alpha_1=1e-6, alpha_2=1e-6,
                 lambda_1=1e-6, lambda_2=1e-6, lambda_init=1.0,
                 threshold_lambda=1e4, compute_score=False,
                 fit_intercept=True, copy_X=True, verbose=False): ...
    def fit(self, X, y, sample_weight=None): ...
    def predict(self, X, return_std=False): ...
```

**Inside `fit`:**
1. Run our own parameter validation: check types and ranges (`max_iter ≥ 1`,
   `tol ≥ 0`, the hyperprior parameters ≥ 0, `threshold_lambda > 0`, and so on), and
   raise `ValueError` with messages in sklearn's style. We write this ourselves
   because sklearn's `_parameter_constraints` mechanism is private.
2. Call `validate_data(self, X, y, dtype=np.float64, y_numeric=True,
   ensure_min_samples=2)`. This sets `n_features_in_` and `feature_names_in_`, and
   gives the error message that `check_fit2d_1sample` expects.
3. Validate the sample weights ourselves: 1-D, the right length, finite, not
   negative, and with a positive sum. Drop rows whose weight is zero.
4. Normalise the groups. The labels must be a 1-D array, and any hashable type such
   as strings works. Convert them with `np.unique(labels, return_inverse=True)` on
   the original values, without casting to `int`. This fixes R5. `extend_groups`
   keeps its current behaviour. With `prior='Ridge'` or `'ARD'`, passing `groups`
   raises an error (D7).
5. Preprocess with our own code, about 25 lines: weighted means `X_offset_` and
   `y_offset_`; centring, done in place if `copy_X=False`; multiplying rows by √w;
   and `n_eff = Σw`. `X_scale_` is set to ones, matching `ARDRegression`.
6. Call `fit_group_ard`, then set the attributes and issue a `ConvergenceWarning` if
   it did not converge.

**Fitted attributes:**

| Attribute | Notes |
|---|---|
| `coef_`, `intercept_`, `alpha_`, `lambda_` (n_features,), `sigma_`, `scores_`, `n_iter_`, `X_offset_`, `X_scale_`, `n_features_in_`, `feature_names_in_` | Same names and meanings as `ARDRegression`. `sigma_` covers active features only (D5). |
| `groups_` (n_features,), `group_lambda_` (n_groups,), `active_mask_` (n_features,) | Specific to this package. `group_lambda_` is new. |

**`predict(X, return_std=False)`:** calls `check_is_fitted` and
`validate_data(reset=False)`, so reordered DataFrame columns are detected, and returns
`X @ coef_ + intercept_`. With `return_std=True`, it computes the standard deviation as
in D8, using only the active columns.

`score()`, `is_regressor()`, default scoring in `cross_val_score`, `clone()`, and
`set_fit_request(sample_weight=...)` for metadata routing all come from the base
classes without further code.

### Phase 2 tests

- **Parity with `BayesianRidge`** (`prior='Ridge'`). Compare `coef_`, `intercept_`,
  `alpha_`, `lambda_`, `sigma_`, `scores_`, `n_iter_` and `predict(return_std=True)`,
  for `max_iter` in {1, 5, 300}, with and without non-uniform sample weights, and
  with `fit_intercept` both on and off. Both estimators recompute the posterior after
  the loop, so they should agree to about 1e-10 even when they stop early.
- **Parity with `ARDRegression`** (`prior='ARD'`). Compare the same quantities, with
  `sigma_` compared on the active block, on problems with n > p and with n < p (the
  second exercises the dual form).
- GroupARD with one feature per group gives the same result as ARD. GroupARD with a
  single group gives the same result as Ridge when nothing is pruned.
- **Sample weights:** weight 2 gives the same fit as duplicating the rows; zero-weight
  rows give the same fit as removing them (Codex's example of 200 zero-weight rows);
  integer weights give the same fit as repeating rows; all-ones gives the same fit as
  passing None.
- **Edge cases:** a constant `y` gives `coef_ = 0` and `intercept_ =` the constant. A
  single sample raises sklearn's standard error. String group labels work. Float
  labels such as 0.5 are kept as separate groups. A 2-D `groups` array is rejected,
  and so is a length mismatch. `groups` given with `prior='ARD'` raises. Reaching
  `max_iter` issues a `ConvergenceWarning`.
- **Feature names:** fit on a DataFrame, then predict with its columns reordered;
  this must raise.
- **sklearn checks:** `parametrize_with_checks` on `GroupARDRegression()`,
  `GroupARDRegression(prior='Ridge')` and `GroupARDRegression(prior='ARD')`. The
  current code fails 4 of these.
- **Invariances** (`test_invariances.py`), suggested by Codex:
  - Permuting the features and their group labels permutes the coefficients the same
    way.
  - Relabelling the groups changes nothing.
  - Rotating the columns within a group by an orthogonal matrix Q gives coefficients
    rotated by Qᵀ, with the same predictions and the same λ, because the prior is
    isotropic within each group.
  - Scaling `y` by c, with pruning off and λ₁ and λ₂ near 0, scales the coefficients
    by c and λ by 1/c². This also documents why the pruning threshold depends on the
    units of `y`.

## Phase 3: Packaging and the CI matrix (size S)

- In `pyproject.toml`, set `scikit-learn>=1.6`, and add `scipy>=1.9` (SciPy 1.8.x
  segfaults inside its bundled OpenBLAS Cholesky on Apple Silicon in repeated fits) and
  `numpy>=1.22.4` (the lowest NumPy the minimum-versions job can resolve, because
  the pandas test dependency needs it) as **direct** dependencies, because the solver now imports SciPy
  itself. Keep `requires-python >=3.10`; the resolver already knows sklearn 1.8 and
  later need Python 3.11 or newer. Set no upper bounds. Set the version to 0.2.0.
- The CI jobs, each running
  `uv venv --python P && uv pip install -e . "scikit-learn==S" pytest pandas && pytest -q`:

| Python | sklearn | Purpose |
|---|---|---|
| 3.10 | 1.6.1 | Minimum versions, also run with `--resolution lowest-direct` to test the numpy and scipy minimums |
| 3.11 | 1.7.2 | |
| 3.12 | 1.8.0 | The first release with the new `_preprocess_data` |
| 3.13 | 1.9.1 | Latest release |
| newest | pre-release (`--prerelease allow`) | Runs weekly on a schedule and is allowed to fail; it gives early warning of breaks |

- Tests must run without a display (matplotlib's `Agg` backend) and write only to
  pytest's `tmp_path` or `plots/`, as `AGENTS.md` requires.

## Phase 4: Examples, documentation, cleanup (size S)

- Delete `model.py`, which has the unreachable Group ARD update (R6/C3). Rewrite
  `example.py` as `examples/synthetic_groups.py`. It will call `fit_group_ard` with a
  `callback` for the per-iteration R² plot, and its plot text will no longer use
  Helvetica or the loops that ran over `range(len(groups))`. Then regenerate
  `plots/group-ard.png` and `plots/ard.png`.
- In `skl_example*.py`: update to the new parameter names; show group selection
  through `group_lambda_` and `active_mask_` rather than through coefficient size;
  and describe repeated-CV standard deviations as spread across folds, not as
  confidence intervals.
- Rewrite the README:
  - The model and the objective being maximised, including the convention that the
    hyperprior is on log precision, which is where the `+2·shape` comes from.
  - "Ridge" here means empirical-Bayes ridge, which is the same as `BayesianRidge`.
  - This is empirical Bayes: `sigma_` is conditional on the estimated
    hyperparameters and on the groups that were kept.
  - The prior depends on how features are scaled, so standardise inside CV, or
    normalise each group deliberately when the features are scientific basis
    functions.
  - Group size: `E‖w_g‖² = |g|/λ_g`. Equal variance per coefficient and equal total
    variance per group are different assumptions.
  - The method selects or drops whole groups. It does not drop individual features
    within a group that it keeps.
  - The pruning threshold depends on units, and pruning cannot be undone.
  - Sample weights are frequency weights.
  - A table showing which settings reproduce `BayesianRidge` and `ARDRegression`.
- Update `AGENTS.md`, which still refers to the root-level `groupard.py` and
  `model.py`.
- Add `CHANGELOG.md` with an entry for 0.2.0, listing the renamed parameters, the new
  shape of `sigma_`, the removed `convergence_history_`, and the new meaning of
  `groups=None`.

## Phase 5: Optional research extensions, after 0.2.0 (size M to L, each separate)

None of these change the default behaviour, so the parity tests stay valid.

1. **A pruning threshold that does not depend on units.** Prune a group when
   `r_g = λ_g / (β · mean_{j∈g} ‖x_j‖²)` exceeds T. This ratio is unchanged when `y`
   or `X` is rescaled. For orthogonal columns, `γ_j ≈ 1/(1+r_j)`, so T has a clear
   meaning in terms of effective degrees of freedom. It would be controlled by a new
   option, for example `threshold_mode='absolute'|'relative'`. Note that rescaling
   the prior by group size changes **only** the hyperprior and this threshold; with a
   flat hyperprior, the evidence maximum is unchanged when λ is rescaled. So this
   option also answers the question Codex raised about group size.
2. **Delayed pruning, or letting groups come back:** a block version of Tipping and
   Faul's fast marginal-likelihood method. This also speeds up fits where there are
   many groups and the answer is sparse.
3. **More stable updates:** an option `update='mackay'|'em'`. The EM update,
   `λ_g = |g| / (‖μ_g‖² + tr Σ_gg)`, increases the evidence at every step, and
   damping is a middle ground. Useful when `scores_` shows oscillation.
4. Sparsity within groups (sparse-group ARD), or correlation within each block
   (Zhang and Rao's BSBL).
5. Accept `groups` as a mapping from feature name to group label, for DataFrame
   input.
6. Support float32, with the `preserves_dtype` tag.

## Performance acceptance

`benchmarks/bench_fit.py` repeats the cases from `REVIEW.md` and adds one with many
more features than samples. These are targets for the PR description, not CI checks.

| Case | Current | Prototype (primal only) | Target in 0.2.0 |
|---|---|---|---|
| n=300, p=600, 60 groups | 6.0 s | 0.21 s | ≤ 0.25 s, or faster using the dual form |
| n=200, p=1500, 100 groups | 18.2 s | 0.80 s | ≤ 0.3 s using the dual form |
| n=2000, p=400, 40 groups | 0.27 s | 0.02 s | ≤ 0.03 s |
| n=500, p=20000, 2000 groups | not measured | – | finishes without allocating any `p × p` array |

The coefficients must also match the current implementation to within 1e-8 on these
cases at tight `tol`.

## How each finding is addressed

R = `REVIEW.md` (Claude), C = `CODEX_REVIEW.md`.

| Finding | Where it is fixed or decided |
|---|---|
| R1/C1: breaks on sklearn 1.8+, and the weights would be applied twice | Phase 2 (own preprocessing, no private API), Phase 3 (CI) |
| R2/C2: crash when the last iteration prunes; outputs from different iterations | Phase 1 (recompute after the loop), with identity tests at every `max_iter` |
| R3/C4: weights counted wrongly in the β update; zero-weight rows have an effect | D2, Phases 1 and 2 (`n_eff = Σw`, weighted var(y), drop zero-weight rows) |
| R4/C5: constant `y`; a single sample; no parameter validation | Phase 1 (eps in the initial value), Phase 2 (`ensure_min_samples=2`, own validation) |
| R5/C (small): float labels truncated; groups not checked to be 1-D | Phase 2, step 4 |
| R6/C3: `model.py` never updates the groups; the example is wrong | Phase 4 (delete it; examples call `fit_group_ard`; plots regenerated) |
| R7/C6: not a regressor; no `score`; no `n_features_in_` or feature names | Phase 2 (`RegressorMixin`, `validate_data`) |
| C7: `pinvh` drops valid directions | Phase 1 (Cholesky of the rescaled matrix), with the badly-scaled-columns test |
| R8: pruning threshold depends on units | Documented in Phase 4; option in Phase 5.1 |
| R9/C: pruning cannot be undone | Documented in Phase 4; Phase 5.2 |
| R10/C: convergence is not reported; tolerance depends on units; evidence may not increase | `ConvergenceWarning`, `scores_` (Phases 1 and 2); EM or damping in Phase 5.3; the `tol` test stays as sklearn's |
| R11: `alpha_*` names clash with sklearn | D3 |
| R12: no `return_std` | Phase 2, D8 |
| R13/C (performance): Gram recomputed each iteration; `pinvh`; Python loops; no Woodbury form | Phase 1 (cached Gram, Cholesky, `bincount`, primal and dual forms) |
| R14/C: history uses memory and mixes iterations | D6 |
| C: `p × p` covariance always stored | D5 |
| R15/C: private API; how to support several versions | Architecture section, Phase 3 |
| R16/C: dependency bounds; Python 3.11 for sklearn 1.9 | Phase 3 |
| C (statistics): log-precision hyperprior; empirical Bayes; scaling; group size; selection only at group level; "Ridge" naming | Phase 4 README; group size also in Phase 5.1 |
| C (examples): coefficient size used as selection; CV spread presented as uncertainty | Phase 4 |
| C (tests): invariances; correlated or rank-deficient designs; primal = dual | Phases 1 and 2 test lists |

## Order of PRs

1. Phase 0: tests that pin the bugs (`xfail`), and CI.
2. Phase 1: the solver and its tests. The old estimator stays in place.
3. Phase 2: the estimator rewrite, and the `xfail` markers removed.
4. Phase 3: packaging, and the full CI matrix required to pass.
5. Phase 4: documentation, examples, plots, and the 0.2.0 changelog.
6. Phase 5 items, each as its own PR if wanted.

Phases 1 and 2 can be merged into one PR if separate reviews are not needed. They are
split here because Phase 1 can be checked against the current code before any API
changes.
