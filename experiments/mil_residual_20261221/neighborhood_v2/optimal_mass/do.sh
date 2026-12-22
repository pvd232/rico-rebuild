#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE
export ELAN_TOOLCHAIN=leanprover/lean4:v4.37.0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PATH="$HOME/google-cloud-sdk/bin:$HOME/.local/bin:/opt/homebrew/bin:$PATH"
exec .venv/bin/python -Bu -m verified.run
