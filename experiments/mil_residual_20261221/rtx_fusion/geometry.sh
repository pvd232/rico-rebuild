#!/bin/bash
set -euo pipefail
umask 077
test "$(hostname -s)" = vp-gpu-1797894737-80620763413118
export VIRTUAL_ENV="$PWD/env" PATH="$PWD/env/bin:$PATH" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1
mkdir -p diagnostic; cp fusion.py inspect_gates.py diagnostic/; touch diagnostic/__init__.py
for seed in 123464 123465 123466; do
 until test -s results/dual_$seed/complete && test -s results/gate_$seed/complete;do sleep 8;done
 python -m diagnostic.inspect_gates "$seed"
done
echo FINISHED
