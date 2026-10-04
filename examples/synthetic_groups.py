"""Group ARD versus per-feature ARD on synthetic grouped data.

Five groups of covariates share a prior variance each; two groups have no
effect at all. The script fits ``GroupARDRegression`` with the group labels and
with one group per feature (ARD), and saves one figure for each to ``plots/``.

With the default settings, the groups with no effect are shrunk (here to prior
standard deviations of about 0.02 and 0.3) but not pruned: the fit meets the
coefficient-change tolerance before their precision reaches the absolute
``threshold_lambda`` of 1e4. Per-feature ARD has no group to pool evidence over,
so its estimates scatter much more within each group.

Run from the repository root: ``uv run python examples/synthetic_groups.py``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from groupard import GroupARDRegression, fit_group_ard  # noqa: E402

SIGNAL = "#2a78d6"  # coefficients in groups with an effect
NULL = "#eb6834"  # coefficients in groups with no effect
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#e4e3df"
BAND = "#f0efec"
SURFACE = "#fcfcfb"


def make_data(seed: int = 222):
    """Grouped covariates; groups 1 and 3 have no effect."""
    rng = np.random.RandomState(seed)
    n_samples, n_features, n_groups = 200, 50, 5
    group_precision = rng.randn(n_groups) ** 2
    group_precision[[1, 3]] = np.inf
    groups = np.sort(rng.randint(0, n_groups, size=n_features))
    prior_var = 1.0 / group_precision[groups]
    coef = np.sqrt(prior_var) * rng.randn(n_features)
    X = rng.randn(n_samples, n_features)
    y = X @ coef + 3.0 * rng.randn(n_samples)  # noise sd 3
    train = np.argsort(np.random.RandomState(555).rand(n_samples)) < n_samples // 2
    return X, y, groups, coef, prior_var, train


def r_squared(y, y_hat):
    return 1.0 - np.sum((y - y_hat) ** 2) / np.sum((y - y.mean()) ** 2)


def r_squared_trace(X, y, train, groups):
    """Train and test R^2 after each iteration, via the solver's callback."""
    Xtr, ytr = X[train], y[train]
    x_mean, y_mean = Xtr.mean(axis=0), ytr.mean()
    trace = []

    def record(state):
        intercept = y_mean - x_mean @ state.coef
        trace.append([r_squared(y[m], X[m] @ state.coef + intercept) for m in (train, ~train)])

    fit_group_ard(Xtr - x_mean, ytr - y_mean, groups, callback=record)
    return np.array(trace)


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_SECONDARY)
    ax.tick_params(colors=INK_SECONDARY, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def group_bands(ax, groups):
    """Shade alternate groups and label each one along the top."""
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        if g % 2 == 0:
            ax.axvspan(idx[0] - 0.5, idx[-1] + 0.5, color=BAND, zorder=0, linewidth=0)
        ax.text((idx[0] + idx[-1]) / 2, 1.0, f"group {g}", transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=8, color=INK_SECONDARY)
    ax.set_xlim(-0.5, groups.size - 0.5)
    ax.set_xticks([])


def plot_fit(title, X, y, groups, fit_groups, coef, prior_var, train, path):
    est = GroupARDRegression(groups=fit_groups).fit(X[train], y[train])
    test_r2 = est.score(X[~train], y[~train])
    # Per-iteration diagnostics; the estimator's final posterior is recomputed
    # after the last iteration, so its score is reported separately.
    trace = r_squared_trace(X, y, train, est.groups_)
    null = prior_var == 0
    colors = np.where(null, NULL, SIGNAL)
    idx = np.arange(coef.size)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), facecolor=SURFACE)
    fig.suptitle(title, color=INK, fontsize=12, x=0.01, ha="left")
    for ax in axes.flat:
        style(ax)

    ax = axes[0, 0]
    group_bands(ax, groups)
    ax.bar(idx, coef, width=0.7, color="#c3c2b7", label="true", zorder=1)
    ax.scatter(idx, est.coef_, s=18, c=colors, zorder=2, label="estimated",
               edgecolors=SURFACE, linewidths=0.8)
    ax.axhline(0, color=INK_SECONDARY, linewidth=0.8)
    ax.set_ylabel("coefficient", color=INK_SECONDARY, fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("True (bars) and estimated (dots) coefficients", color=INK, fontsize=10,
                 loc="left", pad=16)

    ax = axes[0, 1]
    lim = 1.1 * np.abs(np.r_[coef, est.coef_]).max()
    ax.plot([-lim, lim], [-lim, lim], color=GRID, linewidth=1.5, zorder=0)
    for mask, color, label in ((~null, SIGNAL, "group with an effect"),
                               (null, NULL, "group with no effect")):
        ax.scatter(coef[mask], est.coef_[mask], s=22, color=color, label=label,
                   edgecolors=SURFACE, linewidths=0.8)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("true coefficient", color=INK_SECONDARY, fontsize=9)
    ax.set_ylabel("estimated coefficient", color=INK_SECONDARY, fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("Estimated against true", color=INK, fontsize=10, loc="left")

    ax = axes[1, 0]
    group_bands(ax, groups)
    est_sd = np.where(est.active_mask_, 1.0 / np.sqrt(est.lambda_), np.nan)
    ax.set_yscale("log")
    floor = 1e-2
    for g in np.unique(groups):
        members = np.flatnonzero(groups == g)
        true_sd = np.sqrt(prior_var[members[0]])
        ax.hlines(max(true_sd, floor), members[0] - 0.4, members[-1] + 0.4,
                  color=INK, linewidth=1.5, zorder=2)
    ax.scatter(idx, est_sd, s=18, c=colors, zorder=3, edgecolors=SURFACE, linewidths=0.8)
    pruned = ~est.active_mask_
    ax.scatter(idx[pruned], np.full(pruned.sum(), floor), s=18, marker="x",
               color=INK_SECONDARY, zorder=3)
    ax.set_ylim(floor / 2, None)
    ax.set_ylabel("prior standard deviation", color=INK_SECONDARY, fontsize=9)
    ax.set_title("Prior s.d.: estimated (dots; × = pruned) and true (lines; 0 at the floor)",
                 color=INK, fontsize=10, loc="left", pad=16)

    ax = axes[1, 1]
    iters = np.arange(1, len(trace) + 1)
    ax.plot(iters, trace[:, 0], color=SIGNAL, linewidth=2)
    ax.plot(iters, trace[:, 1], color=NULL, linewidth=2)
    ax.text(iters[-1], trace[-1, 0], " train", color=INK_SECONDARY, fontsize=8, va="center")
    ax.text(iters[-1], trace[-1, 1], " test", color=INK_SECONDARY, fontsize=8, va="center")
    ax.set_xlim(0, iters[-1] * 1.12)
    ax.set_ylim(0, 1)
    ax.set_xlabel("iteration", color=INK_SECONDARY, fontsize=9)
    ax.set_ylabel("$R^2$", color=INK_SECONDARY, fontsize=9)
    ax.set_title(f"Variance explained by iteration (fitted model: test $R^2$ = {test_r2:.2f})",
                 color=INK, fontsize=10, loc="left")

    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return est, test_r2


def main(out_dir: Path = Path("plots")) -> dict:
    X, y, groups, coef, prior_var, train = make_data()
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, fit_groups, title in (
        ("group-ard", groups, "Group ARD: one prior variance per group"),
        ("ard", np.arange(groups.size), "ARD: one prior variance per feature"),
    ):
        est, test_r2 = plot_fit(title, X, y, groups, fit_groups, coef, prior_var, train,
                                out_dir / f"{name}.png")
        results[name] = (est, test_r2)
        print(f"{name}: test R^2 = {test_r2:.3f}, "
              f"{est.active_mask_.sum()} of {groups.size} features kept "
              f"-> {out_dir / f'{name}.png'}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("plots"))
    main(parser.parse_args().out_dir)
