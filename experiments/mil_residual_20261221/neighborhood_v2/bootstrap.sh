#!/bin/bash
set -euo pipefail
umask 077
exec 9>bootstrap.lock
flock -n 9
base=$PWD
bash setup.sh >setup.log 2>&1
source env.sh
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
url=gs://vp-7abedf2190d7f262fa7880e6b27ab921/allocate/neighborhood-v2-1221/4082735540267670526
get(){
  gcloud --project=jep-casanare-03 --account=vp-worker@jep-casanare-03.iam.gserviceaccount.com storage cp -q "$url/$1#$2" "$1"
  echo "$3  $1" | sha256sum -c -
  zstd -dc "$1"|tar xf -
}
get string_b_123464.tar.zst 1797908642367141 554c7b85c971a12bcaaf30e596a0f4336adfafbd63c6f7fbeb2cd6489d097ac5
get fit_U_b_123464.tar.zst 1797909081872349 bd7a2d7b1b351d05acff7700311544241209d13fa0533a756107ac8d7fd19784
(cd fit_U/b_123464; sha256sum -c receipt.sha)
python prepare.py
if ! cmp -s expected.json audit.json; then python -m placement.restore; fi
cmp expected.json audit.json
cp -a frozen/work/{M,priors.npz} string/work/
cp -a frozen/work/sensitivity/lib string/work/sensitivity/
cp -a frozen/work/sensitivity/independent/{cell_pool.pt,dependency.pt} string/work/sensitivity/independent/
cp -a frozen/arm string/
python -m placement.parity
echo PARITY_OK >reference.log
bash gate.sh > gate.log 2>&1
python -m placement.checks
python -m placement.monitor U 123464 16
echo READY_C
