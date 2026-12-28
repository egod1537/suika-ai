#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
export PYTORCH_ENABLE_MPS_FALLBACK=0
exec .venv/bin/python -m perception.cli job "$@"
