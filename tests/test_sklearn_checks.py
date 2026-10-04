"""scikit-learn's estimator API checks."""

from sklearn.utils.estimator_checks import parametrize_with_checks

from groupard import GroupARDRegression


@parametrize_with_checks(
    [
        GroupARDRegression(),
        GroupARDRegression(prior="ARD"),
        GroupARDRegression(prior="Ridge"),
    ]
)
def test_sklearn_compatible_estimator(estimator, check):
    check(estimator)
