#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
if [[ -d benchmark/.git ]]; then cd benchmark; fi
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PATH="$HOME/google-cloud-sdk/bin:$HOME/.local/bin:/opt/homebrew/bin:$PATH"
exec .venv/bin/python -Bu benchmark.py
