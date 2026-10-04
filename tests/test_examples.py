"""Smoke test: the synthetic example runs and writes its figures."""

import importlib
import sys
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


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
