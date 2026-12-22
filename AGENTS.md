# Repository Guidelines

## Project Structure & Module Organization
- Package: `src/groupard/`. `_solver.py` holds the NumPy/SciPy solver (`fit_group_ard`, no sklearn imports); `groupard.py` holds the sklearn estimator `GroupARDRegression`, which uses only public sklearn APIs.
- Tests: `tests/` (solver, estimator, sklearn parity, sklearn checks, invariances, regressions, examples).
- Examples: `examples/`. `plot_*.py` are in sphinx-gallery format; `scripts/render_examples.py` runs them and saves `plots/plot_*.png`. `synthetic_groups.py` regenerates `plots/ard.png` and `plots/group-ard.png`; `diabetes_*.py` print tables. Run from the repo root.
- Benchmarks: `benchmarks/bench_fit.py` (not run in CI).
- Config: `pyproject.toml` (Python >= 3.10, scikit-learn >= 1.6), `uv.lock` (managed with `uv`); CI in `.github/workflows/ci.yml`.

## Build, Test, and Development Commands
- Install deps (preferred): `uv sync`  — creates env and installs `project` and dev groups.
- Run an example: `uv run python examples/diabetes_cv.py`.
- Run the CI version matrix locally: `scripts/test-matrix.sh`.
- Benchmark: `uv run python benchmarks/bench_fit.py` (`--check` compares estimator and solver).
- Add a dev tool: `uv add --group dev pytest`
- Fallback without uv: `python -m venv .venv && source .venv/bin/activate && pip install -e .` (optional for local import) and `pip install -r <generated>` if you export requirements.

## Coding Style & Naming Conventions
- Follow PEP 8, 4-space indentation; keep lines reasonably short (~88–100 cols).
- Names: `snake_case` for functions/vars, `CapWords` for classes, module-level constants `UPPER_SNAKE_CASE`.
- Type hints for new/edited public functions; concise docstrings (one-line summary + key args/returns).
- Keep sklearn estimator API consistent (`fit`, `predict`, attributes like `coef_`, `intercept_`).

## Testing Guidelines
- Framework: `pytest` (in the dev group).
- Location: `tests/`, files named `test_*.py`.
- Focus: deterministic tests. Prefer independent oracles (direct matrix inverses, evidence computed in observation space, parity with `BayesianRidge`/`ARDRegression`) over self-consistency; gate parity on the sklearn version where sklearn's own behaviour changed.
- Run: `uv run pytest -q` or `pytest -q` if your venv is active.

## Commit & Pull Request Guidelines
- Commits: short, present-tense imperative (e.g., "add sklearn wrapper", "fix tolerance check"). Group related changes; keep diffs focused.
- PRs: include a clear description, rationale, and minimal reproducible steps (commands/inputs). Link issues if applicable. Include before/after metrics or small plots saved to `plots/` when behavior changes.
- CI: tests run headless and must not write outside the repo or pytest's `tmp_path`.

## Notes & Tips
- Examples use `matplotlib`, which is in the dev group.
- NumPy and SciPy are direct dependencies (the solver imports them).
- Do not import private sklearn names (`sklearn.*._*`); they break across releases.

