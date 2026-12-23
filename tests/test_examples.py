"""Smoke tests: the examples run and write their figures."""

import importlib
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


@pytest.mark.parametrize(
    "name, n_figures",
    [
        ("plot_group_ard", 2),
        ("plot_group_ard_diabetes", 1),
        ("plot_group_ard_splines", 3),
        ("plot_group_ard_timing", 1),
    ],
)
def test_gallery_example(name, n_figures, tmp_path, monkeypatch):
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mplconfig"))
    pytest.importorskip("matplotlib")
    spec = importlib.util.spec_from_file_location(
        "render_examples", ROOT / "scripts" / "render_examples.py"
    )
    render_examples = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(render_examples)
    paths = render_examples.render(EXAMPLES / f"{name}.py", tmp_path / "plots")
    assert len(paths) == n_figures
    assert all(path.stat().st_size > 0 for path in paths)


def test_synthetic_example(tmp_path, monkeypatch):
    # Keep matplotlib's configuration and font cache inside tmp_path.
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mplconfig"))
    pytest.importorskip("matplotlib")
    monkeypatch.syspath_prepend(str(EXAMPLES))
    synthetic_groups = importlib.import_module("synthetic_groups")

    results = synthetic_groups.main(tmp_path)
    assert (tmp_path / "group-ard.png").stat().st_size > 0
    assert (tmp_path / "ard.png").stat().st_size > 0
    # Pooling within groups should not do worse than per-feature ARD here.
    group_est, group_r2 = results["group-ard"]
    ard_est, ard_r2 = results["ard"]
    assert group_est.group_lambda_.shape == (5,)
    assert ard_est.group_lambda_.shape == (50,)
    assert group_r2 > 0.8
    assert group_r2 >= ard_r2
    sys.modules.pop("synthetic_groups", None)
