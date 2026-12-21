#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
if [[ -d study/.git ]]; then cd study; fi
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PATH="$HOME/google-cloud-sdk/bin:$HOME/.local/bin:/opt/homebrew/bin:$PATH"
if [[ $# -lt 2 || "$1" = joint_spot_1221 ]]; then
    echo 'Usage: bash controller/preserve.sh scores_joint_1221 FILES...' >&2
    exit 2
fi
exec .venv/bin/python -Bu controller.py "$@"
