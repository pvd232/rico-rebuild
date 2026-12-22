set -euo pipefail
umask 077
base=$PWD
exec 9>reference.lock
flock -n 9
if ! grep -qsx READY setup.log; then bash setup.sh >setup.log 2>&1; fi
source env.sh
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
if ! test -f audit.json; then python prepare.py;fi
if ! cmp -s expected.json audit.json; then python -m placement.restore; fi
cmp expected.json audit.json
export J="$base/string" BAMI_FACTOR=b arm=b seed=123464 key=b_123464
export PYTHONPATH="$J:$P:$P/src"
cd "$J"
cp -a "$base"/frozen/work/{M,priors.npz} work/
cp -a "$base"/frozen/work/sensitivity/lib work/sensitivity/
cp -a "$base"/frozen/work/sensitivity/independent/{cell_pool.pt,dependency.pt} work/sensitivity/independent/
cp -a "$base"/frozen/arm .
echo TRAIN "$(date -u)"
if ! test -s "$key/training.json"; then python -m arm.raw_fit "$J/work" "$J/$key" "$seed" mask256 >"$base/train.log" 2>&1;fi
PYTHONPATH="$J/$key/lib:$PYTHONPATH" python -P -m arm.predict "$key"
cd "$base"
python -m placement.parity
echo PARITY_OK "$(date -u)"
