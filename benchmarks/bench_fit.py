"""Time Group ARD fits on synthetic problems.

Run from the repository root: ``uv run python benchmarks/bench_fit.py``.
Not part of the test suite. The cases match IMPLEMENTATION_PLAN.md.

To compare with another version of the package, extract its source and pass
the directory that contains its ``groupard`` package, for example for 0.1.0::

    mkdir -p /tmp/groupard-0.1.0
    git archive <0.1.0 commit> src/groupard | tar -x -C /tmp/groupard-0.1.0
    uv run --with scikit-learn==1.7.2 python benchmarks/bench_fit.py \
        --reference-src /tmp/groupard-0.1.0/src
    uv run --with scikit-learn==1.7.2 python benchmarks/bench_fit.py --check \
        --reference-src /tmp/groupard-0.1.0/src

0.1.0 does not run on scikit-learn 1.8 or later, hence the pinned version.

The second command checks that converged coefficients agree to within 1e-8.

The reference version is skipped above 5000 features, because 0.1.0 forms a
features x features matrix.
"""

import argparse
import importlib
import sys
import time
import warnings
from pathlib import Path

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


def check_agreement(estimator_max_features=None, reference=None, tol=1e-8):
    """Compare returned coefficients: estimator vs solver, and vs a reference version.

    Fits use tol=1e-10 and max_iter=3000. Returns True if at least one case was
    compared, every difference is below ``tol``, and the current fits converged;
    a reference fit that hits max_iter is reported but does not fail the check.
    """
    ok, compared = True, 0
    print(f"max |coef difference|, tol=1e-10, max_iter=3000 (pass if < {tol:g})")
    for n, p, size in CASES:
        if estimator_max_features is not None and p > estimator_max_features:
            continue
        if reference is not None and p > DENSE_LIMIT:
            continue
        X, y, groups = make_problem(n, p, size)
        kw = dict(groups=groups, tol=1e-10, max_iter=3000)
        est = GroupARDRegression(**kw).fit(X, y)
        res = fit_group_ard(
            X - X.mean(axis=0), y - y.mean(), groups, tol=1e-10, max_iter=3000,
            alpha_init=1.0 / (np.var(y) + np.finfo(np.float64).eps),
        )
        diffs = {"solver": np.abs(est.coef_ - res.coef).max()}
        if reference is not None:
            ref = reference(**kw).fit(X, y)
            diffs["reference"] = np.abs(est.coef_ - ref.coef_).max()
            ref_iter = ref.n_iter_
        line = ", ".join(f"vs {k} {v:.1e}" for k, v in diffs.items())
        iters = f"iterations {est.n_iter_} (converged: {res.converged})"
        if reference is not None:
            hit = " (hit max_iter)" if ref_iter >= 3000 else ""
            iters += f", reference {ref_iter}{hit}"
        print(f"  n={n} p={p}: {line}; {iters}")
        ok &= res.converged and all(v < tol for v in diffs.values())
        compared += 1
    if not compared:
        print("no cases compared (check --estimator-max-features)")
        ok = False
    print("PASS" if ok else "FAIL")
    return ok


def load_reference(src):
    """Import GroupARDRegression from another source tree, then restore ours."""
    src = str(Path(src).resolve())
    if not (Path(src) / "groupard" / "__init__.py").is_file():
        raise SystemExit(f"--reference-src: no groupard package in {src}")
    ours = {k: sys.modules.pop(k) for k in list(sys.modules)
            if k == "groupard" or k.startswith("groupard.")}
    sys.path.insert(0, src)
    try:
        module = importlib.import_module("groupard")
        location = Path(module.__file__).resolve()
        if not location.is_relative_to(src):
            raise SystemExit(f"--reference-src: imported {location}, not from {src}")
        print(f"reference: {location}")
        return module.GroupARDRegression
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
        reference = load_reference(args.reference_src) if args.reference_src else None
        sys.exit(0 if check_agreement(limit, reference) else 1)
    else:
        main(args.max_iter, args.repeats, limit, args.reference_src)
