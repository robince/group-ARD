"""
=========================================
Fit time of Group ARD and related models
=========================================

This example measures how the time to fit grows with the number of features for
:class:`~groupard.GroupARDRegression` and scikit-learn's Bayesian linear models.
All models use their default settings, so the times include the number of
iterations each one needs. Timings depend on the computer and the BLAS library.
"""

# %%
# Time the fits
# -------------
# There are 200 samples, and the first 4 groups of 5 features are informative. We
# keep the shortest of up to 3 runs, and do not repeat runs longer than 0.3 s. Some
# fits stop at the default limit of 300 iterations; the table shows which.
import warnings
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.datasets import make_regression
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ARDRegression, BayesianRidge

from groupard import GroupARDRegression

warnings.simplefilter("ignore", ConvergenceWarning)

sizes = [50, 100, 200, 500, 1000]
rows = []
for n_features in sizes:
    X, y = make_regression(
        n_samples=200, n_features=n_features, n_informative=20, noise=20, shuffle=False,
        random_state=0,
    )
    models = {
        "GroupARDRegression": GroupARDRegression(groups=np.arange(n_features) // 5),
        "GroupARDRegression(prior='ARD')": GroupARDRegression(prior="ARD"),
        "ARDRegression": ARDRegression(),
        "BayesianRidge": BayesianRidge(),
    }
    for name, model in models.items():
        times = []
        for _ in range(3):
            start = perf_counter()
            model.fit(X, y)
            times.append(perf_counter() - start)
            if times[-1] > 0.3:
                break
        rows.append((name, n_features, 1000 * min(times), model.n_iter_))
results = pd.DataFrame(rows, columns=["model", "n_features", "time (ms)", "iterations"])
table = results.pivot(index="model", columns="n_features")
print(table.round(1).to_string())

# %%
# Plot the results
# ----------------
import matplotlib.pyplot as plt

styles = {
    "GroupARDRegression": ("#257de0", "o"),
    "ARDRegression": ("#f47230", "s"),
    "BayesianRidge": ("#00b894", "^"),
    "GroupARDRegression(prior='ARD')": ("#f2a600", "D"),
}
fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
for name, (color, marker) in styles.items():
    ax.plot(sizes, table.loc[name, "time (ms)"], color=color, marker=marker, markersize=8,
            linewidth=2, label=name)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xticks(sizes, sizes)
ax.minorticks_off()
ax.set_xlabel("features (200 samples)")
ax.set_ylabel("fit time (ms)")
ax.set_title("Time to fit with default settings")
ax.legend(frameon=False)

# %%
# `GroupARDRegression(prior='ARD')` and `ARDRegression` fit the same model with the
# same updates, but not with the same linear algebra. `ARDRegression` inverts a
# matrix with an eigendecomposition and forms the posterior covariance of all
# active features at every iteration; `GroupARDRegression` uses a Cholesky factor
# and forms the covariance once, at the end.
#
# With more features than samples these fits nearly interpolate the training
# data, and rounding errors in the explicit inverse can then send the two along
# different paths, so their iteration counts, and the solutions they reach, can
# differ.

plt.show()
