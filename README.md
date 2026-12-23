# group-ARD

Group Automatic Relevance Determination (Group ARD) regression, as a
scikit-learn compatible estimator.

Group ARD is Bayesian linear regression in which features are partitioned into
known groups and every feature in a group shares one prior variance. It sits
between empirical-Bayes ridge (one variance for all features) and ARD (one per
feature). Like the group lasso, it selects or discards the coefficients of a group
jointly: groups with no effect have their variance driven towards zero and can be
pruned as a whole.

![Group ARD fit to synthetic grouped data](plots/group-ard.png)

The figure comes from [`examples/synthetic_groups.py`](examples/synthetic_groups.py).
Five groups share a prior variance each, and groups 1 and 3 have no effect. Group
ARD pools the evidence within each group: for the three groups with an effect,
the estimated prior standard deviation (lower left) is close to the true one, and
the two groups with no effect are shrunk (to 0.02 and 0.3), though with the
default settings not pruned. The same fit with one group per feature
([`plots/ard.png`](plots/ard.png)) scatters much more within each group.

## Installation

```sh
pip install git+https://github.com/robince/group-ARD
```

Requires Python 3.10 or later, scikit-learn 1.6 or later, NumPy 1.22.4 or later
and SciPy 1.9 or later.

## Quick start

```python
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from groupard import GroupARDRegression

rng = np.random.default_rng(0)
X = rng.normal(size=(200, 7))
y = X[:, 2:4] @ [1.0, -0.5] + 0.5 * rng.normal(size=200)

groups = ["demographic", "demographic", "body", "body", "serum", "serum", "serum"]
model = make_pipeline(StandardScaler(), GroupARDRegression(groups=groups))
model.fit(X, y)

est = model[-1]
est.groups_          # integer code of each feature's group: [1 1 0 0 2 2 2]
est.group_lambda_    # precision (1 / prior variance) of each group, in code order
est.active_mask_     # features in groups that were not pruned
y_mean, y_std = model.predict(X[:5], return_std=True)
```

`groups` takes one label per feature, of any hashable type. With `groups=None`
each feature gets its own group, which is ARD. `prior="Ridge"` and `prior="ARD"`
give the two limiting cases directly.

## Examples

These follow the format of scikit-learn's example gallery, and use its datasets.

**[Comparing Linear Bayesian Regressors with groups](examples/plot_group_ard.py)**
extends scikit-learn's example of the same name to grouped features. When whole
groups are informative or not, sharing one precision per group removes most of
the noise that `ARDRegression` leaves (coefficient RMSE 0.52, against 0.90 for
`ARDRegression` and 2.83 for `BayesianRidge`).

![Coefficients of the linear models](plots/plot_group_ard_1.png)

**[Selecting variables in an additive model](examples/plot_group_ard_splines.py)**
expands each variable of the Friedman #1 problem into splines, so that each
variable is a group.

![Estimated effect of each variable](plots/plot_group_ard_splines_2.png)

Group ARD is the most accurate of the four models from 100 samples on. With 50
samples for 140 features `LassoCV` is better, and the 95% intervals of both ARD
models are much too narrow (see [What the prior assumes](#what-the-prior-assumes)).

![Accuracy and calibration by sample size](plots/plot_group_ard_splines_3.png)

**[Diabetes dataset with splines](examples/plot_group_ard_diabetes.py)** is a real
dataset on which Group ARD, `ARDRegression` and `BayesianRidge` predict about
equally well.

**[Fit time](examples/plot_group_ard_timing.py)** compares the time to fit with
scikit-learn's estimators.

![Fit time by number of features](plots/plot_group_ard_timing_1.png)

## The model

With `g(j)` the group of feature `j`:

- likelihood: `y ~ N(b + X w, 1/α)`;
- prior: `w_j ~ N(0, 1/λ_{g(j)})`;
- the intercept `b` is not regularised. As in scikit-learn's linear models, it is
  handled by centring `X` and `y` on their (weighted) means before fitting, and
  the hyperparameters are then estimated from the centred data with `n` (the sum
  of the weights) observations. This is a plug-in convention: integrating `b` out
  under a flat prior would instead use `n − 1` in the noise update.

The noise precision `α` and the group precisions `λ_g` are estimated by
maximising

```
L(α, λ) = log p(y | α, λ)
          + alpha_1·log α − alpha_2·α
          + Σ_{active groups g} (lambda_1·log λ_g − lambda_2·λ_g)
```

The first term is the log evidence (marginal likelihood) of the centred data.
The other terms are Gamma hyperpriors with shape and rate `(alpha_1, alpha_2)`
and `(lambda_1, lambda_2)`, written as densities over `log α` and `log λ_g`:
a Gamma density for a precision `τ` becomes `τ^shape·exp(−rate·τ)` over `log τ`,
because of the Jacobian of the change of variables (Tipping 2001, Appendix A).
This is scikit-learn's convention for `BayesianRidge` and `ARDRegression`. The
defaults (1e-6) make the hyperpriors nearly flat, so `L` is then close to plain
type-II maximum likelihood. `scores_` (with `compute_score=True`) records `L`,
including the constant `−(n/2)·log 2π`.

`L` is maximised with MacKay's fixed-point updates. Writing `Σ` and `μ` for the
posterior covariance and mean of the weights, and `γ_j = 1 − λ_{g(j)} Σ_jj` for
how well weight `j` is determined by the data (between 0 and 1):

```
λ_g ← (Σ_{j∈g} γ_j + 2·lambda_1) / (Σ_{j∈g} μ_j² + 2·lambda_2)
α   ← (n − Σ_j γ_j + 2·alpha_1) / (‖y − Xμ‖² + 2·alpha_2)
```

Setting the derivatives of `L` with respect to `log λ_g` and `log α` to zero
gives exactly these fixed points; the `+2·shape` terms come from the log-scale
hyperpriors. The group size enters through the sum of the `γ_j`, so no separate
group-size factor is needed. If the numerator of the `α` update is not positive,
which can happen when `n` is the sum of small weights, the always-positive EM
update is used for that step instead. With `prior="GroupARD"` or `"ARD"`, a group
is pruned once `λ_g` reaches or exceeds `threshold_lambda`; `prior="Ridge"` never prunes.
A group whose columns are all constant carries no information. With the default
hyperprior its precision settles at the hyperprior's mode `lambda_1/lambda_2` and
it stays, with coefficient 0; with `lambda_1=0`, `L` has no finite optimum for it
(it increases as `λ_g → 0`), so it is reported with `λ_g = 0` and removed, with a
warning. Iteration stops when the L1 change in the coefficients falls
below `tol`, and the posterior is then recomputed under the final
hyperparameters, so `coef_`, `sigma_`, `alpha_` and `lambda_` always agree with
each other.

## Relation to scikit-learn

| GroupARDRegression | Same model and updates as |
|---|---|
| `prior="Ridge"` | `BayesianRidge` |
| `prior="ARD"`, or `groups=None` | `ARDRegression` |
| `groups=` one label per feature | none |

The parameter and attribute names follow those estimators: `alpha_` is the noise
precision, `lambda_` the per-feature weight precision, and `sigma_` the posterior
covariance of the active features (as in `ARDRegression`). Further attributes are
`group_lambda_`, `groups_` and `active_mask_`. The test suite checks the two
equivalences numerically, including fits stopped after one iteration. Remaining
differences in implementation and output:

- **Scores.** Our `scores_` has `n_iter_ + 1` entries: `L` for the posterior at
  the start of each iteration, then for the final posterior. `BayesianRidge`
  matches except for its last entry, which pairs the previous iteration's
  coefficients with the new residual. `ARDRegression` scores after updating the
  hyperparameters but before recomputing the posterior, so its `scores_` are not
  comparable.
- **Predictive standard deviation.** `predict(return_std=True)` centres `X`
  before the quadratic form, as `BayesianRidge` does from scikit-learn 1.9.
  Earlier `BayesianRidge`, and `ARDRegression`, use uncentred `X`, so they differ
  when there is an intercept.
- **Older scikit-learn.** Before 1.7, `BayesianRidge`'s `sigma_` was wrong when
  there were fewer samples than features, and its sample weights counted rows
  rather than total weight.
- **Accuracy.** With more features than samples, `ARDRegression`'s coefficients
  can differ from the exact posterior mean in the sixth significant digit. In one
  such case, checked against 40-digit arithmetic during development (not part of
  the test suite), `ARDRegression` was 6e-6 from the exact posterior mean at its
  own hyperparameters and this package 1.5e-14.
  When the fit nearly interpolates the data, these errors can grow until the two take different paths and stop at different
  solutions.
- **Edge cases.** When every group is pruned, `alpha_` is set to its optimum for
  the empty model; `ARDRegression` keeps its last update.

## What the prior assumes

- **This is empirical Bayes.** The hyperparameters are point estimates, so
  `sigma_` and the predictive standard deviation are conditional on them and on
  the groups that were kept. They do not include uncertainty about the
  hyperparameters or about which groups belong in the model. The predictive
  standard deviation also leaves out the uncertainty of the intercept.
- **With more features than samples, check calibration.** The evidence can then be
  highest when the model fits the training data almost exactly. The estimated
  noise falls towards the limit set by `alpha_2`, and the predictive intervals can
  be far too narrow. This also happens with `ARDRegression`, and `alpha_` is then
  not an estimate of the noise.
- **A higher maximised evidence does not mean better groups.** Splitting a group
  can only increase the maximum of the evidence itself (without the hyperprior
  terms, which are negligible at their defaults), so the maximum for ARD is at
  least as high as for Group ARD. Use cross-validation to compare groupings.
- **Scaling defines the prior.** All features in a group share one prior variance
  for their coefficients, so they should be on comparable scales. Standardise
  inside cross-validation (as in the quick start), or, for scientific basis
  functions, normalise each group deliberately.
- **Group size matters.** With precision `λ_g`, the expected squared norm of a
  group's coefficients is `|g|/λ_g`. Equal variance per coefficient, which is what
  this model assumes, is not the same as equal total variance per group.
- **Selection is by group.** A group is kept or pruned as a whole. Within a kept
  group, coefficients are shrunk but none are removed individually.
- **Pruning depends on units and cannot be undone.** `threshold_lambda` is in
  units of 1/coefficient², so rescaling `y` or `X` changes which groups are pruned.
  Once pruned, a group never comes back. With the default `tol`, the fit often
  stops while groups with no effect have been shrunk to near zero but not yet
  pruned (as in the figure above); `group_lambda_` shows how strongly. The same is
  true of `ARDRegression`.
- **"Ridge" here is empirical-Bayes ridge.** Its penalty is estimated from the
  data, as in `BayesianRidge`, not fixed as in `sklearn.linear_model.Ridge`.
- **Sample weights are frequency weights.** A weight of 2 is the same as
  repeating the row, and rows with zero weight have no effect.
- **The updates are not guaranteed to increase the evidence at every step.** Use
  `compute_score=True` to inspect `scores_` if convergence looks doubtful. A
  `ConvergenceWarning` is raised when `max_iter` is reached.

## The solver

`fit_group_ard(X, y, groups, ...)` is the underlying solver. It uses only NumPy
and SciPy. It expects:

- `X` and `y` already centred on their (weighted) means;
- with sample weights `w`, rows of the centred `X` and `y` multiplied by `√w`,
  and `n_eff=w.sum()` passed explicitly (the default, the number of rows, is
  right only without weights);
- `groups` as integer codes `0 .. n_groups − 1`, without gaps.

Its `callback` receives the state after every iteration, which the synthetic
example uses to plot `R²` per iteration.

With `solver="auto"` (the default, and what the estimator uses), each iteration
factors whichever is smaller: a matrix the size of the active features (primal
form), or one the size of the sample (dual, Woodbury form). Forcing
`solver="primal"` on a wide design forms a features × features matrix. The
matrix is rescaled by the prior precisions so that all its eigenvalues are at
least 1. If it is badly conditioned in the dual form, directions of the sample
space in which `X` is zero, such as the one that centring removes, are first
rotated out; if that is not enough, the solver switches to an SVD that keeps the
identity term exact. The posterior covariance is also returned as a factor,
which `predict(return_std=True)` uses so that predictive variances stay accurate
when posterior variances span many orders of magnitude. The iterations never form
a features × features matrix when there are more features than samples, but the
returned `sigma_` needs memory proportional to the square of the number of
active features.

Timings for `GroupARDRegression(groups=...).fit` with `max_iter=100, tol=0`, best
of 3, on an Apple M1 Max (Python 3.13, NumPy 2.3, SciPy 1.16, scikit-learn 1.7.2,
default BLAS threads), from
`benchmarks/bench_fit.py --reference-src <0.1.0 source>`:

| samples × features (groups) | 0.1.0 | 0.2.0 | speed-up |
|---|---|---|---|
| 300 × 600 (60) | 4.72 s | 0.104 s | 45× |
| 200 × 1500 (100) | 17.7 s | 0.067 s | 260× |
| 2000 × 400 (40) | 0.590 s | 0.025 s | 24× |
| 500 × 20000 (2000) | not run: needs a 3.2 GB matrix | 0.656 s | |

## Development

```sh
uv sync                                   # environment with dev tools
uv run pytest -q                          # tests
scripts/test-matrix.sh                    # tests on scikit-learn 1.6.1 to 1.10.0
uv run python examples/synthetic_groups.py   # regenerate the figure at the top
uv run python scripts/render_examples.py  # regenerate the example figures
uv run python benchmarks/bench_fit.py     # timings (--check: estimator vs solver)
```

See [`CHANGELOG.md`](CHANGELOG.md) for changes.

## Acknowledgements

This project is a fork of [mobeets/group-ARD](https://github.com/mobeets/group-ARD)
by Jay H ([mobeets](https://github.com/mobeets)), who wrote the original Group ARD
implementation, its description and the first synthetic example. Version 0.2.0
rewrote the code, but the idea for the package and its starting point are theirs.

## References

1. Tipping, M. E. (2001). Sparse Bayesian learning and the relevance vector
   machine. *Journal of Machine Learning Research*, 1, 211–244.
2. MacKay, D. J. C. (1992). Bayesian interpolation. *Neural Computation*, 4(3),
   415–447.
3. Yuan, M., & Lin, Y. (2006). Model selection and estimation in regression with
   grouped variables. *Journal of the Royal Statistical Society: Series B*, 68(1),
   49–67.
4. Yu, T., et al. (2015). Grouped automatic relevance determination and its
   application in channel selection for P300 BCIs. *IEEE Transactions on Neural
   Systems and Rehabilitation Engineering*, 23(6), 1068–1077. (This appears to
   be the same model, under the name group-sparse Bayesian linear discriminant
   analysis.)
