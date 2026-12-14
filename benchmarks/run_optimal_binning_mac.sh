#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

THREADS="$(sysctl -n hw.logicalcpu 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 1)"
export ACE_BENCH_THREADS="$THREADS"
export RAYON_NUM_THREADS="$THREADS"
export OMP_NUM_THREADS="$THREADS"
export OPENBLAS_NUM_THREADS="$THREADS"
export VECLIB_MAXIMUM_THREADS="$THREADS"
export MKL_NUM_THREADS="$THREADS"
export NUMEXPR_NUM_THREADS="$THREADS"
export RUSTFLAGS="-C target-cpu=native"

VENV="${ACE_BINNING_VENV:-$ROOT/.venv-optimal-binning}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if [ ! -x "$VENV/bin/python" ]; then
  "$PYTHON_BIN" -m venv "$VENV"
fi

source "$VENV/bin/activate"
python -m pip install --upgrade pip "maturin>=1.16,<2"
python -m pip install -e ".[benchmark]"
maturin develop --release

echo "Using $THREADS logical CPU threads"
python benchmarks/benchmark_optimal_binning.py "$@"
