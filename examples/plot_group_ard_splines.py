"""
==========================================================
Selecting variables in an additive model with Group ARD
==========================================================

Expanding a variable into several columns, for example with
:class:`~sklearn.preprocessing.SplineTransformer`, creates a natural group: the
columns only make sense together. Group ARD then gives one precision per
*variable*, so it selects variables rather than single basis functions.

We use the Friedman #1 problem (:func:`~sklearn.datasets.make_friedman1`), in
which only the first five variables matter:

.. math::
    y = 10 \\sin(\\pi x_0 x_1) + 20 (x_2 - 0.5)^2 + 10 x_3 + 5 x_4 + \\epsilon

The first term is an interaction, so no additive model can be exactly right.
"""

# %%
# Build the model
# ---------------
# There are 20 variables, 15 of them irrelevant, and 7 spline functions per
# variable, which makes 140 features for 200 samples. The splines are
# standardised because the features in a group share a prior variance.
import numpy as np
from sklearn.datasets import make_friedman1
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from groupard import GroupARDRegression

N_VARIABLES = 20
N_SPLINES = 7
groups = np.repeat(np.arange(N_VARIABLES), N_SPLINES)


def additive(regressor):
    """Spline expansion of each variable, followed by a linear regressor."""
    splines = SplineTransformer(
        n_knots=6, degree=3, include_bias=False, extrapolation="linear"
    )
    return make_pipeline(splines, StandardScaler(), regressor)


X, y = make_friedman1(n_samples=200, n_features=N_VARIABLES, noise=1.0, random_state=0)
model = additive(GroupARDRegression(groups=groups)).fit(X, y)

# %%
# Relevance of each variable
# --------------------------
# The estimated prior standard deviation of a group measures how much the
# variable contributes.
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
GRAY = "#b5b4ad"

prior_std = 1 / np.sqrt(model[-1].group_lambda_)
fig, ax = plt.subplots(figsize=(8, 3.5), layout="constrained")
ax.bar(range(5), prior_std[:5], width=0.7, color=BLUE, label="used by Friedman #1")
ax.bar(range(5, N_VARIABLES), prior_std[5:], width=0.7, color=GRAY, label="irrelevant")
ax.set_xticks(range(N_VARIABLES), [f"$x_{{{j}}}$" for j in range(N_VARIABLES)])
ax.set_ylabel("prior standard deviation")
ax.set_title("Estimated relevance of each variable")
ax.legend(frameon=False)

# %%
# Estimated effect of each variable
# ---------------------------------
# The contribution of variable `g` is the product of its spline columns and
# their coefficients, and the matching block of `sigma_` gives its posterior
# standard deviation. The dashed lines are the true additive effects; for
# :math:`x_0` and :math:`x_1` this is the interaction averaged over the other
# variable. The columns are centred over the grid, so the curves and their
# intervals describe the centred effects.
grid = np.linspace(0.01, 0.99, 100)
interaction = 10 * (1 - np.cos(np.pi * grid)) / (np.pi * grid)
truth = [interaction, interaction, 20 * (grid - 0.5) ** 2, 10 * grid, 5 * grid, 0 * grid]

regressor = model[-1]
features = model[:-1].transform(np.tile(grid[:, None], N_VARIABLES))
kept = np.flatnonzero(regressor.active_mask_)

fig, axes = plt.subplots(2, 3, figsize=(10, 5.5), sharex=True, sharey=True, layout="constrained")
for g, ax in enumerate(axes.flat):
    columns = features[:, groups == g]
    columns = columns - columns.mean(axis=0)
    effect = columns @ regressor.coef_[groups == g]
    std = np.zeros_like(grid)
    if regressor.active_mask_[groups == g].all():
        block = np.ix_(groups[kept] == g, groups[kept] == g)
        std = np.sqrt(np.einsum("ij,jk,ik->i", columns, regressor.sigma_[block], columns))
    ax.fill_between(grid, effect - 1.96 * std, effect + 1.96 * std,
                    color=BLUE, alpha=0.2, linewidth=0, label="95% credible interval")
    ax.plot(grid, effect, color=BLUE, linewidth=2, label="estimate")
    ax.plot(grid, truth[g] - truth[g].mean(), color="#383838", linestyle="--",
            linewidth=1.5, label="true effect")
    ax.set_title(f"$x_{g}$" + (" (irrelevant)" if g == 5 else ""))
axes[0, 0].legend(frameon=False, fontsize=8, loc="lower right")
fig.supylabel("effect on y (centred)")

# %%
# Comparison across sample sizes
# ------------------------------
# We compare the test :math:`R^2` with other linear models on the same spline
# features, averaged over 8 datasets, and the share of test targets inside the
# 95% predictive interval for the models that provide one.
import warnings

import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ARDRegression, BayesianRidge, LassoCV

regressors = {
    "GroupARDRegression": GroupARDRegression(groups=groups, max_iter=1000),
    "ARDRegression": ARDRegression(max_iter=1000),
    "BayesianRidge": BayesianRidge(),
    "LassoCV": LassoCV(cv=5),
}
sizes = [50, 100, 200, 400]
rows = []
for n_samples in sizes:
    for seed in range(8):
        X, y = make_friedman1(
            n_samples=n_samples + 1000, n_features=N_VARIABLES, noise=1.0, random_state=seed
        )
        X_train, X_test = X[:n_samples], X[n_samples:]
        y_train, y_test = y[:n_samples], y[n_samples:]
        for name, regressor in regressors.items():
            with warnings.catch_warnings():
                # LassoCV stops early on some of its smallest penalties.
                warnings.simplefilter("ignore", ConvergenceWarning)
                fitted = additive(regressor).fit(X_train, y_train)
            row = {"n_samples": n_samples, "model": name, "R2": fitted.score(X_test, y_test)}
            if name != "LassoCV":
                mean, std = fitted.predict(X_test, return_std=True)
                row["coverage"] = np.mean(np.abs(y_test - mean) < 1.96 * std)
            rows.append(row)
summary = pd.DataFrame(rows).groupby(["model", "n_samples"]).mean().unstack()
print(summary.round(2).to_string())

styles = {
    "GroupARDRegression": (BLUE, "o"),
    "ARDRegression": (ORANGE, "s"),
    "BayesianRidge": (AQUA, "^"),
    "LassoCV": (YELLOW, "D"),
}
fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
for name, (color, marker) in styles.items():
    for ax, column in zip(axes, ["R2", "coverage"]):
        if summary.loc[name, column].notna().all():
            ax.plot(sizes, summary.loc[name, column], color=color, marker=marker,
                    markersize=8, linewidth=2, label=name)
axes[0].set_ylabel("test $R^2$")
axes[0].set_title("Accuracy (mean of 8 datasets)")
axes[0].legend(frameon=False)
axes[1].axhline(0.95, color="#383838", linestyle="--", linewidth=1)
axes[1].set_ylim(0, 1.02)
axes[1].set_ylabel("coverage of the 95% interval")
axes[1].set_title("Calibration (dashed line: nominal level)")
for ax in axes:
    ax.set_xscale("log")
    ax.set_xticks(sizes, sizes)
    ax.minorticks_off()
    ax.set_xlabel("training samples (140 features)")

# %%
# From 100 samples on, the group prior is the most accurate of the four. With only
# 50 samples for 140 features it is not: `LassoCV` predicts better, and the
# intervals of both ARD models are far too narrow. There are then enough
# features to fit the training data exactly, the estimated noise falls towards
# zero, and point estimates of the precisions ignore how uncertain they are.
# Check calibration on held-out data before relying on `return_std` when there
# are more features than samples.

plt.show()
