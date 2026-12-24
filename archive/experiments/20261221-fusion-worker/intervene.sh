#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
if [[ -d intervention/.git ]]; then cd intervention; fi
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PATH="$HOME/google-cloud-sdk/bin:$HOME/.local/bin:/opt/homebrew/bin:$PATH"
exec .venv/bin/python -Bu controller.py fusion_intervention_1221
