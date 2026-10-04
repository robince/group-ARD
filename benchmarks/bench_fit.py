"""Time Group ARD fits on synthetic problems.

Run from the repository root: ``uv run python benchmarks/bench_fit.py``.
Not part of the test suite. The cases match IMPLEMENTATION_PLAN.md.

To compare with another version of the package, extract its source and pass
the directory that contains its ``groupard`` package, for example for 0.1.0::

    git archive <0.1.0 commit> src/groupard | tar -x -C /tmp/groupard-0.1.0
    uv run python benchmarks/bench_fit.py --reference-src /tmp/groupard-0.1.0/src

The reference version is skipped above 5000 features, because 0.1.0 forms a
features x features matrix.
"""

import argparse
import importlib
import sys
import time
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning

from groupard import GroupARDRegression, fit_group_ard

# (n_samples, n_features, group_size)
CASES = [(300, 600, 10), (200, 1500, 15), (2000, 400, 10), (500, 20000, 10)]

# Above this many features, solvers that form a p x p matrix are skipped.
DENSE_LIMIT = 5000


def make_problem(n_samples, n_features, group_size, seed=3):
    rng = np.random.RandomState(seed)
    X = rng.randn(n_samples, n_features)
    n_informative = 2 * group_size
    y = X[:, :n_informative] @ rng.randn(n_informative) + rng.randn(n_samples)
    groups = np.arange(n_features) // group_size
    return X, y, groups


def best_of(fn, repeats):
    times = []
    result = None
    for _ in range(repeats):
        start = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - start)
    return min(times), result


def check_agreement(estimator_max_features=None):
    """Compare GroupARDRegression and fit_group_ard coefficients at tight tol."""
    print("max |coef difference| between GroupARDRegression and fit_group_ard, tol=1e-10")
    for n, p, size in CASES:
        if estimator_max_features is not None and p > estimator_max_features:
            continue
        X, y, groups = make_problem(n, p, size)
        est = GroupARDRegression(groups=groups, tol=1e-10, max_iter=3000).fit(X, y)
        res = fit_group_ard(
            X - X.mean(axis=0), y - y.mean(), groups, tol=1e-10, max_iter=3000,
            alpha_init=1.0 / (np.var(y) + np.finfo(np.float64).eps),
        )
        diff = np.abs(est.coef_ - res.coef).max()
        same = np.array_equal(est.active_mask_, res.active)
        print(f"  n={n} p={p}: {diff:.1e}, same active set: {same}, "
              f"iterations {est.n_iter_} / {res.n_iter}")


def load_reference(src):
    """Import GroupARDRegression from another source tree, then restore ours."""
    ours = {k: sys.modules.pop(k) for k in list(sys.modules)
            if k == "groupard" or k.startswith("groupard.")}
    sys.path.insert(0, src)
    try:
        return importlib.import_module("groupard").GroupARDRegression
    finally:
        sys.path.remove(src)
        for k in [k for k in sys.modules if k == "groupard" or k.startswith("groupard.")]:
            del sys.modules[k]
        sys.modules.update(ours)


def main(max_iter=100, repeats=3, estimator_max_features=None, reference_src=None):
    reference = load_reference(reference_src) if reference_src else None
    print(f"max_iter={max_iter}, tol=0, best of {repeats} (- = skipped)")
    header = ["n", "p", "groups", "reference", "estimator", "auto", "primal", "dual",
              "active"]
    print("".join(f"{h:>11}" for h in header))
    for n, p, size in CASES:
        X, y, groups = make_problem(n, p, size)
        row = {}
        if reference is not None and p <= DENSE_LIMIT:
            ref = reference(groups=groups, max_iter=max_iter, tol=0.0)
            row["reference"], _ = best_of(lambda: ref.fit(X, y), repeats)
        if estimator_max_features is None or p <= estimator_max_features:
            est = GroupARDRegression(groups=groups, max_iter=max_iter, tol=0.0)
            row["estimator"], _ = best_of(lambda: est.fit(X, y), repeats)
        Xc, yc = X - X.mean(axis=0), y - y.mean()
        active = None
        for solver in ("auto", "primal", "dual"):
            if solver == "primal" and p > DENSE_LIMIT:
                continue
            row[solver], res = best_of(
                lambda: fit_group_ard(Xc, yc, groups, max_iter=max_iter, tol=0.0, solver=solver),
                repeats,
            )
            if solver == "auto":
                active = int(res.active.sum())
        cells = [n, p, p // size]
        cells += [f"{row[k]:.3f}s" if k in row else "-" for k in header[3:8]]
        cells.append(active)
        print("".join(f"{c:>11}" for c in cells))


if __name__ == "__main__":
    # The timings use tol=0 to run exactly max_iter iterations.
    warnings.simplefilter("ignore", ConvergenceWarning)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--estimator-max-features", type=int, default=-1,
        help="skip GroupARDRegression on larger cases (-1: no limit); use 5000 when "
        "benchmarking 0.1.0, which forms a p x p matrix",
    )
    parser.add_argument(
        "--reference-src", default=None,
        help="directory containing another version's groupard package to time alongside",
    )
    parser.add_argument(
        "--check", action="store_true",
        help="instead of timing, check that the estimator and solver agree",
    )
    args = parser.parse_args()
    limit = None if args.estimator_max_features < 0 else args.estimator_max_features
    if args.check:
        check_agreement(limit)
    else:
        main(args.max_iter, args.repeats, limit, args.reference_src)
