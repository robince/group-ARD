#!/usr/bin/env bash
# Run the test suite locally against the same Python / scikit-learn matrix as CI.
# Usage: scripts/test-matrix.sh [extra pytest args]
set -uo pipefail

MATRIX=(
  "3.10 1.6.1 highest"
  "3.10 1.6.1 lowest-direct"
  "3.11 1.7.2 highest"
  "3.12 1.8.0 highest"
  "3.13 1.9.1 highest"
  "3.14 1.10.0 highest"
)

root="$(cd "$(dirname "$0")/.." && pwd)"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
status=0

for entry in "${MATRIX[@]}"; do
  read -r py sk res <<<"$entry"
  env="$tmp/py$py-sk$sk-$res"
  echo "=== Python $py, scikit-learn $sk ($res)"
  uv venv -q --python "$py" "$env" &&
    VIRTUAL_ENV="$env" uv pip install -q --resolution "$res" -e "$root" -r "$root/pyproject.toml" \
      "scikit-learn==$sk" "pytest>=8.4.2" "pandas>=2.3.3" "matplotlib>=3.8" &&
    (cd "$root" && MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 \
      "$env/bin/python" -m pytest -q -p no:cacheprovider "$@") || status=1
done
exit $status
