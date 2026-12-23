#!/bin/bash
set -euo pipefail
umask 077
base=$PWD
exec 9>fits.lock
flock -n 9 || exit 9
test "$(hostname -s)" = vp-gpu-1797894737-80620763413118
grep -qx READY setup.log
export VIRTUAL_ENV="$base/env" PATH="$base/env/bin:$PATH" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1
export P="$base/common" R="$base/common" D="$base/common" MPLCONFIGDIR="$base/common/mpl"
export BAMI_FACTOR=a arm=a
mkdir -p results
if ! test -d gate; then
 mkdir gate
 cp -a frozen/arm gate/
 cp -a frozen/work gate/
 cp fusion.py gate/arm/
 (cd gate && python arm/fusion.py)
fi
fit(){
 export seed=$2 key=a_$2
 local id=$1_$2
 local out=$base/results/$id
 export J="$base/frozen"
 if [[ $1 == gate ]];then export J="$base/gate";fi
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
pair(){
 fit gate "$1" & local gatepid=$!
 fit dual "$1" & local dualpid=$!
 wait "$gatepid"; wait "$dualpid"
}
pair 123464 & first=$!
sleep 36
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
if (( free > 69700 ));then
 pair 123465 & second=$!
 wait "$first"; pair 123466; wait "$second"
else
 wait "$first"; pair 123465; pair 123466
fi
echo COMPLETE
