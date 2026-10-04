"""Smoke test: the synthetic example runs and writes its figures."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))

import synthetic_groups  # noqa: E402


def test_synthetic_example(tmp_path):
    results = synthetic_groups.main(tmp_path)
    assert (tmp_path / "group-ard.png").stat().st_size > 0
    assert (tmp_path / "ard.png").stat().st_size > 0
    # Pooling within groups should not do worse than per-feature ARD here.
    group_test_r2 = results["group-ard"][1][-1, 1]
    ard_test_r2 = results["ard"][1][-1, 1]
    assert group_test_r2 > 0.8
    assert group_test_r2 >= ard_test_r2
