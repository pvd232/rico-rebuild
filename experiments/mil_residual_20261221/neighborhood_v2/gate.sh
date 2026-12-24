set -euo pipefail
umask 077
base=$PWD
source env.sh
export J="$base/string" BAMI_FACTOR=b arm=b seed=123464 key=b_123464
export PYTHONPATH="$J/$key/lib:$J:$P:$P/src:$base"
while ! test -s parity.json; do kill -0 "$(cat pid)" || exit 5; sleep 3; done
grep -q PARITY_OK reference.log
cd "$J"
python -P -m placement.sentinel "$key"
cd "$base"
python -m placement.correct
cp -al string/work/{M,priors.npz} corrected/work/
cp -al string/work/sensitivity/lib corrected/work/sensitivity/
cp -al string/work/sensitivity/independent/{cell_pool.pt,dependency.pt} corrected/work/sensitivity/independent/
echo MASK_OK
