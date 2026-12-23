"""Run the gallery examples (examples/plot_*.py) and save their figures.

Run from the repository root: ``uv run python scripts/render_examples.py [name ...]``.
Figures are saved as ``plots/<example>_<number>.png``, numbered from 1.
"""

from __future__ import annotations

import argparse
import runpy
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def render(script: Path, out_dir: Path) -> list[Path]:
    """Run one example and save every figure it leaves open."""
    plt.close("all")
    show = plt.show
    plt.show = lambda *args, **kwargs: None  # the Agg backend cannot show figures
    try:
        runpy.run_path(str(script), run_name="__main__")
        out_dir.mkdir(parents=True, exist_ok=True)
        paths = []
        for number in plt.get_fignums():
            path = out_dir / f"{script.stem}_{number}.png"
            plt.figure(number).savefig(path, dpi=110)
            paths.append(path)
        return paths
    finally:
        plt.show = show
        plt.close("all")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", help="example names, such as plot_group_ard")
    parser.add_argument("--out-dir", type=Path, default=Path("plots"))
    args = parser.parse_args()
    scripts = [EXAMPLES / f"{n}.py" for n in args.names] or sorted(EXAMPLES.glob("plot_*.py"))
    for script in scripts:
        print(f"== {script.name}")
        for path in render(script, args.out_dir):
            print(f"-> {path}")
