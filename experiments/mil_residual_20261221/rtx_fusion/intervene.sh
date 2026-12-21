#!/bin/bash
set -euo pipefail
umask 077
if test "${1:-}" != worker;then
 worker(){ ssh -S /tmp/rtx3396944462 -o BatchMode=yes gpu "test \"\$(hostname -s)\" = vp-gpu-1797894737-80620763413118 && cd fusion/recovery && $1"; }
 COPYFILE_DISABLE=1 tar cf - intervene.py intervene.sh intervention.json | worker 'test ! -e probe.pid && tar xf -'
 shasum -a 256 intervene.py intervene.sh intervention.json | worker 'set -eu; sha256sum -c -; nohup bash intervene.sh worker >intervene.log 2>&1 </dev/null & echo $! >probe.pid; cat probe.pid'
 echo INTERVENTION_SENT
 exit 0
fi
base=$(cd .. && pwd)
export VIRTUAL_ENV="$base/env" PATH="$base/env/bin:$PATH" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1
export P="$base/common" R="$base/common" D="$base/common" MPLCONFIGDIR="$base/common/mpl" J="$base/frozen"
export PYTHONPATH="$base:$J:$P:$P/src" BAMI_FACTOR=a arm=a
python -m recovery.intervene
cd "$J"
for seed in 123464 123465 123466;do
 export seed key=a_$seed
 (cd "$key"; sha256sum -c ck.sha)
 PYTHONPATH="$J/$key/lib:$PYTHONPATH" python -P -m arm.probe_recovered "$key"
done
echo INTERVENED
