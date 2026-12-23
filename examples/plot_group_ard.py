"""
==================================================
Comparing Linear Bayesian Regressors with groups
==================================================

This example extends scikit-learn's `Comparing Linear Bayesian Regressors
<https://scikit-learn.org/stable/auto_examples/linear_model/plot_ard.html>`_ to
features that come in known groups. It compares three priors on the weights:

- :class:`~sklearn.linear_model.BayesianRidge`: one precision for all features;
- :class:`~sklearn.linear_model.ARDRegression`: one precision per feature;
- :class:`~groupard.GroupARDRegression`: one precision per group of features.

The data suit the group prior by construction: whole groups are informative or
not. The other examples use data that were not generated from the model.
"""

# %%
# Generate a synthetic dataset
# ----------------------------
# As in the scikit-learn example, `X` and `y` are linearly linked, there are as
# many features as samples, and only some features are informative. With
# `shuffle=False` the 15 informative features come first, so they fill the first
# 3 of 20 groups of 5 features.
import numpy as np
from sklearn.datasets import make_regression

X, y, true_weights = make_regression(
    n_samples=100,
    n_features=100,
    n_informative=15,
    noise=8,
    shuffle=False,
    coef=True,
    random_state=42,
)
groups = np.arange(X.shape[1]) // 5

# %%
# Fit the regressors
# ------------------
import pandas as pd
from sklearn.linear_model import ARDRegression, BayesianRidge, LinearRegression

from groupard import GroupARDRegression

models = {
    "LinearRegression": LinearRegression(),
    "BayesianRidge": BayesianRidge(),
    "ARDRegression": ARDRegression(),
    "GroupARDRegression": GroupARDRegression(groups=groups),
}
coefs = pd.DataFrame({"True weights": true_weights})
for name, model in models.items():
    coefs[name] = model.fit(X, y).coef_

error = coefs.drop(columns="True weights").sub(coefs["True weights"], axis=0)
rmse = (error**2).mean() ** 0.5
print("Root mean squared error of the coefficients")
print(rmse.round(2).to_string())

# %%
# Plot the true and estimated coefficients
# ----------------------------------------
# The colour scale is linear between -1 and 1 and logarithmic beyond.
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm

fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
image = ax.imshow(
    coefs.T,
    aspect="auto",
    cmap="RdBu_r",
    norm=SymLogNorm(linthresh=1, vmin=-100, vmax=100),
    interpolation="nearest",
)
ax.set_yticks(range(coefs.shape[1]), coefs.columns)
for edge in range(5, 100, 5):
    ax.axvline(edge - 0.5, color="white", linewidth=0.5)
ax.set_xlabel("feature (white lines separate the groups)")
ax.set_title("Coefficients of the linear models")
fig.colorbar(image, ax=ax, label="coefficient")

# %%
# With as many samples as features, ordinary least squares fits the noise.
# `BayesianRidge` gives every weight the same prior variance, so it leaves many
# non-zero weights on the noise features. `ARDRegression` decides feature by
# feature. `GroupARDRegression` pools the evidence of the five features in a
# group, which removes most of the remaining noise.
#
# Compare the evidence of the three priors
# ----------------------------------------
# `GroupARDRegression` can fit all three models, with one definition of the score
# (the scores of `ARDRegression` are computed at a different point of its
# iteration, so they cannot be compared directly).
COLORS = {"GroupARD": "#257de0", "ARD": "#f47230", "Ridge": "#00b894"}

fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
for prior, color in COLORS.items():
    model = GroupARDRegression(
        prior=prior, groups=groups if prior == "GroupARD" else None, compute_score=True
    ).fit(X, y)
    ax.plot(model.scores_, color=color, linewidth=2, label=f"prior={prior!r}")
    print(f"prior={prior!r}: final log evidence {model.scores_[-1]:.1f}")
ax.set_xlabel("iteration")
ax.set_ylabel("log evidence")
ax.set_title("Log evidence of the three priors")
ax.legend(frameon=False)

# %%
# The evidence of the single-precision model is far lower, so the data clearly
# support a sparser prior. ARD reaches a higher evidence than Group ARD even
# though its coefficients are worse. This is expected: Group ARD is ARD with the
# precisions within each group set equal, and maximising the evidence over more
# precisions can only increase the maximum. (The scores also include the
# hyperprior terms, which are negligible at their default values but would matter
# with informative hyperpriors.) The maximised evidence is therefore not a fair
# comparison between models with very different numbers of precisions; use
# cross-validation for that.

plt.show()
