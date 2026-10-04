# group-ARD

Group Automatic Relevance Determination (Group ARD) regression, as a
scikit-learn compatible estimator.

Group ARD is Bayesian linear regression in which features are partitioned into
known groups and every feature in a group shares one prior variance. It sits
between empirical-Bayes ridge (one variance for all features) and ARD (one per
feature), in the same way that the group lasso sits between ridge and the lasso.
Groups with no effect have their variance driven towards zero and can be pruned
as a whole.

![Group ARD fit to synthetic grouped data](plots/group-ard.png)

The figure comes from [`examples/synthetic_groups.py`](examples/synthetic_groups.py).
Five groups share a prior variance each, and groups 1 and 3 have no effect. Group
ARD pools the evidence within each group, so its prior standard deviations (lower
left) sit close to the true values. The same fit with one group per feature
([`plots/ard.png`](plots/ard.png)) scatters much more within each group.

## Installation

```sh
pip install git+https://github.com/robince/group-ARD
```

Requires Python 3.10 or later, scikit-learn 1.6 or later, NumPy and SciPy.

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

## The model

For centred data, with `g(j)` the group of feature `j`:

- likelihood: `y ~ N(X w, 1/α)`, with a flat prior on the intercept;
- prior: `w_j ~ N(0, 1/λ_{g(j)})`;
- hyperpriors: `Gamma(alpha_1, alpha_2)` on `α` and `Gamma(lambda_1, lambda_2)` on
  each `λ_g`, as in `BayesianRidge` and `ARDRegression`.

`α` and the `λ_g` are estimated by maximising the evidence (type-II maximum
likelihood) with MacKay's fixed-point updates. Writing `Σ` and `μ` for the
posterior covariance and mean, and `γ_j = 1 − λ_{g(j)} Σ_jj` for how well
weight `j` is determined by the data:

```
λ_g ← (Σ_{j∈g} γ_j + 2·lambda_1) / (Σ_{j∈g} μ_j² + 2·lambda_2)
α   ← (n − Σ_j γ_j + 2·alpha_1) / (‖y − Xμ‖² + 2·alpha_2)
```

The group size enters through the sum of the `γ_j`, so no separate group-size
factor is needed. The `+2·shape` terms come from placing the Gamma hyperpriors on
the log precisions (Tipping 2001, Appendix A), which is also scikit-learn's
convention. A group is pruned once `λ_g` exceeds `threshold_lambda`. Iteration
stops when the L1 change in the coefficients falls below `tol`, and the posterior
is then recomputed under the final hyperparameters, so `coef_`, `sigma_`,
`alpha_` and `lambda_` always agree with each other.

## Relation to scikit-learn

| GroupARDRegression | scikit-learn equivalent |
|---|---|
| `prior="Ridge"` | `BayesianRidge` |
| `prior="ARD"`, or `groups=None` | `ARDRegression` |
| `groups=` one label per feature | none |

The parameter and attribute names follow those estimators: `alpha_` is the noise
precision, `lambda_` the per-feature weight precision, `sigma_` the posterior
covariance of the active features (as in `ARDRegression`), and `scores_` the log
evidence per iteration when `compute_score=True`. Further attributes are
`group_lambda_`, `groups_` and `active_mask_`. The test suite checks the two
equivalences numerically, including fits stopped after one iteration. The known
differences are all on scikit-learn's side:

- `BayesianRidge` computes its final `scores_` entry from the previous
  iteration's coefficients with the new residual; we use the final posterior.
- `predict(return_std=True)` centres `X` before the quadratic form, as
  `BayesianRidge` does from version 1.9. Earlier `BayesianRidge`, and
  `ARDRegression`, do not centre.
- Before 1.7, `BayesianRidge`'s `sigma_` was wrong when there were fewer samples
  than features, and its sample weights counted rows rather than total weight.
- For more features than samples, `ARDRegression`'s coefficients can be several
  digits less accurate than ours.

## What the prior assumes

- **This is empirical Bayes.** The hyperparameters are point estimates, so
  `sigma_` and the predictive standard deviation are conditional on them and on
  the groups that were kept. They do not include uncertainty about the
  hyperparameters or about which groups belong in the model. The predictive
  standard deviation also leaves out the uncertainty of the intercept.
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
and SciPy and takes data that are already centred (and, with weights, scaled by
the square root of the weights). Its `callback` receives the state after every
iteration, which the synthetic example uses to plot `R²` per iteration.

Each iteration factors whichever is smaller: a matrix the size of the active
features (primal form), or one the size of the sample (dual, Woodbury form). The
matrix is rescaled by the prior precisions so that all its eigenvalues are at
least 1. When even that is badly conditioned, it switches to an SVD that keeps
the identity term exact. The posterior covariance is also returned as a factor,
which `predict(return_std=True)` uses so that predictive variances stay accurate
when posterior variances span many orders of magnitude.

Timings for 100 iterations on one laptop
([`benchmarks/bench_fit.py`](benchmarks/bench_fit.py)):

| samples × features (groups) | 0.1.0 | 0.2.0 |
|---|---|---|
| 300 × 600 (60) | 4.8 s | 0.11 s |
| 200 × 1500 (100) | 17 s | 0.08 s |
| 2000 × 400 (40) | 0.59 s | 0.03 s |
| 500 × 20000 (2000) | not run: needs a 3.2 GB matrix | 0.67 s |

## Development

```sh
uv sync                                   # environment with dev tools
uv run pytest -q                          # tests
scripts/test-matrix.sh                    # tests on scikit-learn 1.6.1 to 1.9.1
uv run python examples/synthetic_groups.py   # regenerate plots/
uv run python benchmarks/bench_fit.py     # timings (--check: estimator vs solver)
```

See [`CHANGELOG.md`](CHANGELOG.md) for changes, and
[`IMPLEMENTATION_PLAN.md`](IMPLEMENTATION_PLAN.md) for the design of 0.2.0 and
possible extensions.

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
