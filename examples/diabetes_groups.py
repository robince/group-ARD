"""Group ARD with interpretable feature groups on the diabetes data.

Compares priors by repeated cross-validation, then fits Group ARD with three
groups (demographics, body measurements, blood serum) and reports what the model
selects. Group selection is read from the estimated group precisions and the
active mask, not from coefficient sizes: a kept group can have small
coefficients, and Group ARD does not select features within a kept group.

Run from the repository root: ``uv run python examples/diabetes_groups.py``.
"""

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import ARDRegression, BayesianRidge, LinearRegression
from sklearn.model_selection import RepeatedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from groupard import GroupARDRegression

GROUP_NAMES = ["demographics", "body", "blood serum"]


def main():
    data = load_diabetes()
    X, y, names = data.data, data.target, data.feature_names
    # age, sex | bmi, bp | s1 .. s6
    groups = np.array([0, 0, 1, 1, 2, 2, 2, 2, 2, 2])
    n_features = X.shape[1]

    models = {
        "LinearRegression": LinearRegression(),
        "BayesianRidge": BayesianRidge(),
        "ARDRegression": ARDRegression(),
        "GroupARD, prior='Ridge'": GroupARDRegression(prior="Ridge"),
        "GroupARD, prior='ARD'": GroupARDRegression(prior="ARD"),
        "GroupARD, one group": GroupARDRegression(groups=np.zeros(n_features)),
        "GroupARD, 3 groups": GroupARDRegression(groups=groups),
    }
    cv = RepeatedKFold(n_splits=5, n_repeats=10, random_state=42)
    print("Test R^2 across 50 folds: mean (s.d. across folds; not a confidence interval)")
    for name, model in models.items():
        scores = cross_val_score(make_pipeline(StandardScaler(), model), X, y, cv=cv)
        print(f"  {name:26s} {scores.mean():.4f} ({scores.std():.4f})")

    # Standardise first: the prior is on the scale of the inputs, and features
    # sharing a group's prior variance should be on comparable scales.
    X_std = StandardScaler().fit_transform(X)
    model = GroupARDRegression(groups=groups, compute_score=True).fit(X_std, y)

    print(f"\nFitted in {model.n_iter_} iterations; noise s.d. {1 / np.sqrt(model.alpha_):.1f}")
    print(f"{'group':14s} {'precision':>10s} {'prior s.d.':>10s}  kept")
    for g, name in enumerate(GROUP_NAMES):
        lam = model.group_lambda_[g]
        kept = model.active_mask_[groups == g].all()
        print(f"{name:14s} {lam:10.4g} {1 / np.sqrt(lam):10.3g}  {'yes' if kept else 'no'}")

    print(f"\n{'feature':8s} {'group':14s} {'coef':>9s} {'posterior s.d.':>15s}")
    sd = np.zeros(n_features)
    sd[model.active_mask_] = np.sqrt(np.diag(model.sigma_))
    for j, name in enumerate(names):
        print(f"{name:8s} {GROUP_NAMES[groups[j]]:14s} {model.coef_[j]:9.2f} {sd[j]:15.2f}")


if __name__ == "__main__":
    main()
