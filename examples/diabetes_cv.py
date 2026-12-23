"""Cross-validated comparison with scikit-learn's Bayesian linear models.

Fits ARDRegression, BayesianRidge and GroupARDRegression (two feature groups) to
the diabetes data inside a standardising pipeline, with 5-fold cross-validation
repeated 10 times.

Run from the repository root: ``uv run python examples/diabetes_cv.py``.
"""

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import ARDRegression, BayesianRidge
from sklearn.model_selection import RepeatedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from groupard import GroupARDRegression


def main():
    X, y = load_diabetes(return_X_y=True)
    print(f"Dataset shape: {X.shape}")

    # Group 0: age, sex, bmi, bp, s1; group 1: s2 to s6.
    groups = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    models = {
        "ARDRegression": ARDRegression(),
        "BayesianRidge": BayesianRidge(),
        "GroupARD (2 groups)": GroupARDRegression(groups=groups),
    }
    cv = RepeatedKFold(n_splits=5, n_repeats=10, random_state=42)

    # The spread is the standard deviation of R^2 across the 50 test folds. It
    # describes fold-to-fold variability; it is not a confidence interval for
    # the mean, because the folds overlap and are not independent.
    print("Test R^2 across folds: mean (s.d.)")
    for name, model in models.items():
        scores = cross_val_score(make_pipeline(StandardScaler(), model), X, y, cv=cv)
        print(f"  {name:20s} {scores.mean():.4f} ({scores.std():.4f})")


if __name__ == "__main__":
    main()
