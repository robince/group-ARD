# Group ARD package review

Review date: 2026-10-04  
Reviewed revision: `f53bfaa` (`clean up structure and add tests`)

The core grouped-ARD equations are sound, but there are correctness issues beyond
sklearn compatibility. I would maintain one implementation with a thin sklearn
adapter; separate branches for sklearn releases should not be necessary.

This review covered both implementations, the examples and tests, the statistical
equations, and additional numerical experiments. No package code, dependencies,
or existing environment were changed during the review. sklearn 1.9.1 was tested
in an isolated temporary environment.

## Verification

| Verification | Result |
|---|---|
| Existing tests, sklearn 1.7.2 | 9 passed |
| Existing tests, sklearn 1.9.1 | 8 failed; the remaining test accepted an unrelated `ValueError` |
| Tightly converged ARD/Ridge cases against sklearn | Coefficients agreed to approximately 1e-10 or better |
| Independent grouped marginal-likelihood gradient check | Consistent with a stationary solution |

The existing suite was run without writing bytecode or a pytest cache:

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src .venv/bin/python -m pytest -q -p no:cacheprovider
```

The latest-version test used the same source and tests with the temporary
environment's Python interpreter. The sklearn 1.8 compatibility finding below
was checked against upstream source; it was not a separate runtime test.

## Findings, in priority order

### 1. Current sklearn releases break every normal fit

[src/groupard/groupard.py](src/groupard/groupard.py), line 86, expects five outputs
from `_preprocess_data`; sklearn 1.8 and 1.9 return six. On 1.9.1, normal fits fail
with:

```text
ValueError: too many values to unpack (expected 5)
```

There is a second trap: the newer helper also applies sample weights itself.
Merely accepting the sixth output would cause this package's subsequent
rescaling to apply weights again. This is visible in the official
[1.8 source](https://raw.githubusercontent.com/scikit-learn/scikit-learn/1.8.0/sklearn/linear_model/_base.py)
and
[1.9.1 source](https://raw.githubusercontent.com/scikit-learn/scikit-learn/1.9.1/sklearn/linear_model/_base.py).

The declared dependency, `scikit-learn>=1.7.2`, currently permits these broken
combinations.

### 2. The returned posterior can be inconsistent, and final pruning can crash fitting

In [src/groupard/groupard.py](src/groupard/groupard.py), the loop beginning at
line 136 computes the posterior, updates precisions, changes the active set, and
then potentially exits. It never recomputes the posterior using those final
precisions and active features before assembling the covariance at line 194.

Consequences:

- `coef_` and `sigma_` need not correspond to the reported `alpha_` and `lambda_`.
- If the final iteration removes some features, the covariance has the wrong
  shape for its destination.

A deterministic five-feature example crashed with both `max_iter=1` and
`max_iter=2`. In a Ridge example without pruning, stopping after one iteration
gave a covariance approximately **203% away**, in relative Frobenius norm, from
the covariance implied by the returned precisions. This discrepancy becomes
small after tight convergence, but the output contract should hold regardless
of stopping time.

Recompute the final posterior before assigning attributes.

### 3. The standalone Group ARD implementation never updates group precisions

[model.py](model.py), line 13, accepts `'Group ARD'`, while the update at line 49
checks `'GroupARD'`. That update branch is unreachable.

Assigning all features to one group or giving every feature its own group
produced identical coefficients and unchanged initial precisions. Consequently,
[example.py](example.py) does not demonstrate the intended Group ARD algorithm.

The duplicate implementations should eventually share one solver.

### 4. Sample weights have an incorrect or insufficiently specified statistical interpretation

At [src/groupard/groupard.py](src/groupard/groupard.py), line 147, the noise update
counts every row, including zero-weight rows.

Adding 200 zero-weight rows to a 20-observation example changed noise precision
from **0.840 to 11.311**, and changed the coefficients. Zero-weight observations
should have no effect.

More generally, two different models need distinguishing:

- **Frequency weights**, equivalent to repeating observations: the likelihood's
  observation count uses the total weight.
- **Relative noise-precision weights**: counting observations is appropriate for
  strictly positive weights, but this represents heteroscedastic noise.

The current implementation fails sklearn's sample-weight replication-equivalence
check. Decide the intended semantics explicitly; correcting only the weighted
residual calculation is insufficient.

### 5. Constant targets fail

[src/groupard/groupard.py](src/groupard/groupard.py), line 130, initializes noise
precision as `1 / np.var(y)`. Constant targets therefore produce infinity and
fail inside the matrix computation. This also affects single-observation input.

Use a finite initialization and defined behavior for degenerate data. Parameter
validation should also enforce valid precisions, prior parameters, iteration
counts, tolerances and weights.

### 6. The class is missing part of the sklearn regressor interface

[src/groupard/groupard.py](src/groupard/groupard.py), line 7, inherits private
`LinearModel`, which does not provide `RegressorMixin`.

On sklearn 1.7.2:

- `is_regressor(estimator)` returns `False`.
- `.score()` is absent.
- `cross_val_score(..., scoring=None)` fails.
- Fitting does not set `n_features_in_` or preserve feature names.

The examples' explicit `scoring='r2'` hides the missing default score. Missing
feature-name validation also matters scientifically: reordered dataframe columns
should be detected.

### 7. The pseudoinverse can silently discard valid posterior directions

At [src/groupard/groupard.py](src/groupard/groupard.py), line 139, the precision
matrix is positive definite when the precisions are positive. A rank-truncating
pseudoinverse is therefore a questionable default.

For example, `pinvh(diag([1e20, 2]))` returned diagonal `[1e-20, 0]`, whereas the
second posterior variance should be `0.5`. A badly scaled regression example
consequently discarded a strongly predictive feature. This follows from
`pinvh`'s relative eigenvalue cutoff, documented by
[SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.pinvh.html).

Prefer Cholesky-based solves, with scaling/preconditioning and an explicit
numerical-failure strategy. For severe conditioning problems, an augmented
QR/SVD formulation can avoid forming normal equations.

## Statistical assessment

The statistical model itself is coherent. Using $a_g$ for a group's weight
precision and $\beta$ for noise precision, the intended posterior is

$$
\Sigma=(\beta X^\top X+A)^{-1},\qquad
\mu=\beta\Sigma X^\top y,
$$

where $A_{jj}=a_{g(j)}$. Here $X$ and $y$ denote the data after any intended
centering and weighting transformation. The group effective degrees of freedom
are

$$
\gamma_g=|g|-a_g\,\operatorname{tr}(\Sigma_{gg}),
$$

and the implemented update

$$
a_g^{\rm new}
=\frac{\gamma_g+2\lambda_1}
       {\|\mu_g\|^2+2\lambda_2}
$$

is the appropriate grouped extension of the Tipping/sklearn update. **There is
no missing group-size factor:** it is already contained in $\gamma_g$.

One subtle documentation point: the `+2*shape` convention follows optimization
of the posterior density in **log precision**, as in Tipping's Appendix A.
Conventional MAP in precision coordinates would involve `shape - 1`. This
deserves an explicit objective in the documentation, rather than mechanically
changing the updates.
[Tipping, 2001](https://www.jmlr.org/papers/volume1/tipping01a/tipping01a.pdf)

Several modeling choices should also be made explicit:

- **This is empirical Bayes.** Hyperparameters are estimated, and `sigma_` is
  conditional on those estimates and the retained model. It does not include
  uncertainty about hyperparameters or which groups belong in the model.
- **Group sparsity is distinct from within-group sparsity.** A relevant group can
  retain individually unhelpful coefficients. A sparse-group extension would
  require another level of shrinkage.
- **Scaling defines the prior.** A common coefficient variance within a group
  depends on the units and basis used for its features. Standardization within
  CV is sensible for many predictors, but scientific basis functions may require
  a deliberate group normalization instead.
- **Group size affects prior signal magnitude.** At equal precision,
  $E\|w_g\|^2=|g|/a_g$. Equal per-coefficient variance and equal total group
  variance are different prior assumptions; neither is universally correct.
- **Pruning is irreversible and threshold-dependent.** Correlated groups can
  compete, and an early deletion cannot recover. Consider delayed pruning or an
  optimizer that permits groups to re-enter.
- **Coefficient convergence alone is weak evidence of optimization convergence.**
  Track the actual evidence objective and relative changes in precisions, expose
  a convergence flag, and warn when the iteration limit is reached. The
  fixed-point updates do not guarantee monotonic evidence improvement; damping
  or EM updates are options when this matters.
  [Tipping, Appendix A](https://www.jmlr.org/papers/volume1/tipping01a/tipping01a.pdf)

## Numerical efficiency and other improvements

The most useful performance improvements would be:

- **Cache sufficient statistics when the feature-space approach is appropriate.**
  `X.T @ X` and `X.T @ y` are repeatedly recomputed. Cache once and subset as
  groups disappear.
- **Choose feature-space or observation-space factorization according to
  dimensions.** When features greatly outnumber observations, use
  $C=\beta^{-1}I+\sum_g a_g^{-1}X_gX_g^\top$. This factors an $n\times n$
  matrix and provides a useful interpretation as estimating group variance
  components. With few groups, the group Gram matrices can also be cached.
- **Avoid mandatory full covariance storage.** The current final allocation
  remains $p\times p$, even after heavy pruning—about 800 MB for 10,000
  features. Store an active covariance or factorization and make expansion
  optional.
- **Vectorize group reductions.** Indexed precision lookup and `np.bincount`
  can replace repeated Python loops and full-length group masks.
- **Make detailed history optional and internally consistent.** It currently
  mixes old precisions with updated quantities, omits the converged iteration,
  and calls a residual sum of squares `mse`.

These are algorithmic opportunities, not measured speedup claims; no performance
benchmark was performed in this review.

There are smaller validation and presentation issues too. Fractional group
labels are silently truncated to integers, potentially merging groups; group
arrays should be explicitly one-dimensional. The “Ridge” option is
empirical-Bayes ridge, rather than ordinary fixed-penalty ridge. The examples
should distinguish coefficient magnitude from group selection and identify
repeated-CV standard deviations as descriptive variability, not confidence
intervals.

## Maintaining compatibility across sklearn versions

I recommend the following separation within **one package and one main branch**:

| Component | Responsibility |
|---|---|
| NumPy/SciPy solver | Posterior calculations, precision updates, pruning, convergence and diagnostics |
| sklearn estimator | Public estimator interface, validation, feature names, scoring and metadata routing |
| Small compatibility module, if needed | Isolated differences in public sklearn interfaces across supported versions |

The estimator should inherit `RegressorMixin, BaseEstimator`, own its modest
centering/weighting/intercept logic, and use public `validate_data` and
`check_is_fitted`. This removes dependence on `LinearModel`, `_preprocess_data`,
`_rescale_data`, `_set_intercept` and `_decision_function`. sklearn explicitly
provides no stability guarantee for private APIs.
[Compatibility policy](https://scikit-learn.org/stable/glossary.html#term-backwards-compatibility)

The existing minimum is sklearn 1.7.2, so public `validate_data`, introduced in
1.6, is already available throughout the declared range. If supporting older
versions becomes useful, a small shim or
[sklearn-compat](https://sklearn-compat.readthedocs.io/en/latest/) can bridge
validation and tag changes. Neither approach requires duplicating the
statistical solver.
[Validation API](https://scikit-learn.org/stable/modules/generated/sklearn.utils.validation.validate_data.html)

Test the minimum supported release, each supported minor series, and the latest
release in CI, with an additional prerelease job. Python compatibility belongs
in that matrix too: sklearn 1.9.1 requires Python >=3.11, while this package
currently supports Python >=3.10.

Before optimizing, prioritize regression tests for the defects above,
independent posterior identities, nonuniform and zero weights, and sklearn
estimator checks. Then add scientific checks for group-label and
feature-permutation invariance, rotations within groups, correlated/rank-deficient
designs, and agreement between feature-space and observation-space solvers.
These would protect the mathematics independently of whichever sklearn version
wraps it.
