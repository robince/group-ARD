"""
==============================================
Group ARD on the diabetes dataset with splines
==============================================

This example applies Group ARD to real data, where the true model is unknown. As
in the additive-model example, each variable of the diabetes dataset is expanded
into splines and forms one group; the binary variable `sex` stays a single column.
"""

# %%
# Load the data and define the groups
# -----------------------------------
# :class:`~sklearn.compose.ColumnTransformer` names its outputs, so the group of
# each feature can be read from the expanded feature names.
from sklearn.compose import make_column_transformer
from sklearn.datasets import load_diabetes
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

X, y = load_diabetes(return_X_y=True, as_frame=True)
continuous = [name for name in X.columns if name != "sex"]


def expand():
    splines = SplineTransformer(
        n_knots=4, degree=3, include_bias=False, extrapolation="linear"
    )
    columns = make_column_transformer(
        (splines, continuous), ("passthrough", ["sex"]), verbose_feature_names_out=False
    )
    return make_pipeline(columns, StandardScaler())


names = expand().fit(X).get_feature_names_out()
groups = [name.split("_sp_")[0] for name in names]
print(f"{X.shape[1]} variables, {len(groups)} features, {len(set(groups))} groups")

# %%
# Cross-validated comparison
# --------------------------
# The same folds are used for every model. The folds overlap, so the standard
# deviation describes the spread between folds and is not a standard error.
import pandas as pd
from sklearn.linear_model import ARDRegression, BayesianRidge
from sklearn.model_selection import RepeatedKFold, cross_val_score

from groupard import GroupARDRegression

models = {
    "BayesianRidge, linear": make_pipeline(StandardScaler(), BayesianRidge()),
    "BayesianRidge, splines": make_pipeline(expand(), BayesianRidge()),
    "ARDRegression, splines": make_pipeline(expand(), ARDRegression(max_iter=1000)),
    "GroupARDRegression, splines": make_pipeline(
        expand(), GroupARDRegression(groups=groups, max_iter=1000)
    ),
}
cv = RepeatedKFold(n_splits=5, n_repeats=5, random_state=0)
scores = pd.DataFrame({name: cross_val_score(model, X, y, cv=cv) for name, model in models.items()})
print(scores.agg(["mean", "std"]).T.round(3).to_string())

# %%
# Which variables are used?
# -------------------------
import matplotlib.pyplot as plt
import numpy as np

regressor = models["GroupARDRegression, splines"].fit(X, y)[-1]
labels = np.array(groups)
prior_std = pd.Series(1 / np.sqrt(regressor.lambda_)).groupby(labels).first()
prior_std = prior_std.sort_values()

fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
axes[0].barh(prior_std.index, prior_std, height=0.7, color="#257de0")
axes[0].set_xlabel("estimated prior standard deviation")
axes[0].set_title("Relevance of each variable")

jitter = np.random.RandomState(0).uniform(-0.15, 0.15, len(scores))
for row, name in enumerate(scores):
    axes[1].plot(scores[name], row + jitter, "o", color="#84b9f3", markersize=5)
    axes[1].plot([scores[name].mean()] * 2, [row - 0.3, row + 0.3], color="#0f4a96", linewidth=3)
axes[1].set_yticks(range(scores.shape[1]), scores.columns)
axes[1].set_xlabel("test $R^2$ (dots: 25 folds, line: mean)")
axes[1].set_title("Cross-validated accuracy")

# %%
# Two of the ten variables, `s2` and `s4`, are almost removed. `sex` has a single
# column, so its prior standard deviation is not on quite the same footing as that
# of the variables with five spline columns. The serum measurements `s1` to `s6`
# are strongly correlated, so the choice between them should not be
# over-interpreted.
#
# The accuracy is about the same for all four models: the differences are small
# compared with the spread between folds. On these data the gain from the group
# prior is a simpler description of the model, not better predictions.

plt.show()
