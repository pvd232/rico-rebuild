#!/bin/bash
set -euo pipefail
umask 077
base=$PWD
exec 9>cross.lock
flock -n 9 || exit 9
test "$(hostname -s)" = vp-gpu-1797897263-51301148701300
grep -qx READY setup.log
export VIRTUAL_ENV="$base/env" PATH="$base/env/bin:$PATH" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1
export P="$base/common" R="$base/common" D="$base/common" MPLCONFIGDIR="$base/common/mpl"
export BAMI_FACTOR=a arm=a
export BASE="$base"
test "$(curl -fsS -H Metadata-Flavor:Google http://metadata.google.internal/computeMetadata/v1/instance/id)" = 2110569442223325917
mkdir -p crossover
for seed in 123464 123465 123466;do
 while ! test -s "results/joint_$seed/complete" || ! test -s "results/response_$seed/complete"; do sleep 5;done
 for name in response joint;do
  (cd "model_$name/a_$seed";sha256sum -c ck.sha)
 done
 for name in response joint;do
  export J="$base/model_$name" CONDITION="$name"
  export PYTHONPATH="$J/a_$seed/lib:$J:$P:$P/src"
  echo START "$name" "$seed" "$(date -u)"
  ( cd "$J"; python -P "$BASE/crossover.py" "a_$seed" )
  ( cd crossover; sha256sum "${name}_$seed.npz" >"${name}_$seed.sha.tmp"; mv "${name}_$seed.sha.tmp" "${name}_$seed.sha" )
  echo DONE "$name" "$seed" "$(date -u)"
 done
done
echo COMPLETE
