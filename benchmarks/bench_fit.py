"""Time Group ARD fits on synthetic problems.

Run from the repository root: ``uv run python benchmarks/bench_fit.py``.
Not part of the test suite. The cases match IMPLEMENTATION_PLAN.md.
"""

import argparse
import time

import numpy as np

from groupard import GroupARDRegression, fit_group_ard

# (n_samples, n_features, group_size)
CASES = [(300, 600, 10), (200, 1500, 15), (2000, 400, 10), (500, 20000, 10)]


def make_problem(n_samples, n_features, group_size, seed=3):
    rng = np.random.RandomState(seed)
    X = rng.randn(n_samples, n_features)
    n_informative = 2 * group_size
    y = X[:, :n_informative] @ rng.randn(n_informative) + rng.randn(n_samples)
    groups = np.arange(n_features) // group_size
    return X, y, groups


def best_of(fn, repeats):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - start)
    return min(times), result


def main(max_iter=100, repeats=3, max_features=None):
    print(f"max_iter={max_iter}, best of {repeats}")
    print(f"{'n':>6} {'p':>6} {'groups':>6}  {'estimator':>9} {'primal':>8} {'dual':>8}  active")
    for n, p, size in CASES:
        if max_features is not None and p > max_features:
            continue
        X, y, groups = make_problem(n, p, size)
        est = GroupARDRegression(groups=groups, max_iter=max_iter, tol=0.0)
        t_est, _ = best_of(lambda: est.fit(X, y), repeats)
        Xc, yc = X - X.mean(axis=0), y - y.mean()
        timings = {}
        for solver in ("primal", "dual"):
            if solver == "primal" and p > 5000:
                timings[solver] = float("nan")  # would form a p x p Gram matrix
                continue
            timings[solver], res = best_of(
                lambda: fit_group_ard(Xc, yc, groups, max_iter=max_iter, tol=0.0, solver=solver),
                repeats,
            )
        print(
            f"{n:>6} {p:>6} {p // size:>6}  {t_est:>8.3f}s {timings['primal']:>7.3f}s "
            f"{timings['dual']:>7.3f}s  {est.active_mask_.sum()}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-features", type=int, default=None, help="skip larger cases")
    args = parser.parse_args()
    main(args.max_iter, args.repeats, args.max_features)
