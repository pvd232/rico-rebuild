#!/bin/bash
set -euo pipefail
umask 077
base=$PWD
exec 9>fits.lock
flock -n 9 || exit 9
test "$(hostname -s)" = vp-gpu-1797897263-51301148701300
grep -qx READY setup.log
export VIRTUAL_ENV="$base/env" PATH="$base/env/bin:$PATH" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1
export P="$base/common" R="$base/common" D="$base/common" MPLCONFIGDIR="$base/common/mpl"
export BAMI_FACTOR=a arm=a
mkdir -p results
export BASE="$base"
export PYTHONPATH="$base/frozen:$P:$P/src"
if ! test -e .built; then
 python build.py
 cp joint.py frozen/arm/
 python apply.py
 for name in zero response joint;do
  mkdir -p "model_$name"
  cp -a frozen/arm "model_$name/"
  ln -s "$base/frozen/work" "model_$name/work"
 done
 touch .built
fi
fit(){
 export seed=$2 key=a_$2
 local id=$1_$2
 local out=$base/results/$id
 export J="$base/model_$1" CONDITION="$1"
 export PYTHONPATH="$J:$P:$P/src"
 cd "$J"
 mkdir -p "$out"
 if test -s "$out/complete"; then return; fi
 echo START "$id" "$(date -u)"
 if ! test -s "$key/training.json"; then
   python -m arm.raw_fit "$J/work" "$J/$key" "$seed" mask256 >"$out/train.log" 2>&1
 fi
 echo REPLAY "$id" "$(date -u)"
 PYTHONPATH="$J/$key/lib:$PYTHONPATH" python -P -m arm.predict "$key" >"$out/predict.log" 2>&1
 cd "$key"
 sha256sum model.pt training_snapshot.pt teacher.pt spec.json config.json training.json tune_predictions.npz >ck.sha
 tar cf "$out/metrics.tar" predictions.npz replay.json spec.json config.json training.json ck.sha
 tar cf - model.pt training_snapshot.pt teacher.pt spec.json config.json training.json tune_predictions.npz lib ck.sha | zstd -T2 -3 -o "$out/fit.tar.zst"
 cd "$out"
 sha256sum metrics.tar fit.tar.zst train.log predict.log >done.tmp
 mv done.tmp complete
 echo DONE "$id" "$(date -u)"
}
for s in 123464 123465 123466; do
 fit zero "$s" & z=$!
 fit response "$s" & r=$!
 fit joint "$s" & j=$!
 wait "$z";wait "$r";wait "$j"
done
echo COMPLETE
