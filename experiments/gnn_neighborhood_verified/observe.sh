#!/bin/bash
# Rebuild the hash-pinned inputs. The U trace is read-only pairing evidence.
set -euo pipefail
umask 077
base=$PWD
exec 9>observe.lock
flock -n 9
sha256sum -c source.sha > integrity.log
bash setup.sh >setup.log 2>&1
source env.sh
python -m placement.checks
python -m placement.fixture
python prepare.py
if ! cmp -s expected.json audit.json; then python -m placement.restore; fi
cmp expected.json audit.json
cp -a frozen/work/{M,priors.npz} string/work/
cp -a frozen/work/sensitivity/lib string/work/sensitivity/
cp -a frozen/work/sensitivity/independent/{cell_pool.pt,dependency.pt} string/work/sensitivity/independent/
cp -a frozen/arm string/
python -m placement.correct
cp -al string/work/{M,priors.npz} corrected/work/
cp -al string/work/sensitivity/lib corrected/work/sensitivity/
cp -al string/work/sensitivity/independent/{cell_pool.pt,dependency.pt} corrected/work/sensitivity/independent/
python - <<'PY'
import json
from pathlib import Path
def read(p): return json.loads(Path(p).read_text())
old=read('evidence/correction.json')
current=read('corrected/work/sensitivity/independent/correction.json')
for field in ("input","availability","hgnc_order","corrected","missing_by_split"):
    if old[field]!=current[field]:raise ValueError(field)
if not read("evidence/sentinel.json")["training_restored_exact"]:raise ValueError("masking")
if read("evidence/parity.json")["tune_max_abs"]!=0:raise ValueError("reference")
PY
touch inputs.checked
if [[ "$RUN_SEED" =~ ^[UGH]12346[456]$ ]];then
  seed=${RUN_SEED:1}
  arm=${RUN_SEED:0:1}
  echo "Starting $arm $seed $(date -u)"
  sha256sum -c source.sha >/dev/null
  bash fit.sh "$arm" "$seed" > "${arm}_$seed.log" 2>&1
  (cd "fit_$arm/b_$seed";sha256sum -c receipt.sha >/dev/null)
  echo "Training complete"
  exit 0
fi
[[ "$RUN_SEED" =~ ^12346[56]$ ]]
for arm in U G; do
  sha256sum -c source.sha >/dev/null
  echo "Starting $arm $RUN_SEED $(date -u)"
  if [[ $arm = U ]];then
    bash fit.sh U "$RUN_SEED" > "U_$RUN_SEED.log" 2>&1
    (cd "fit_U/b_$RUN_SEED";grep -E '  (init.json|steps.jsonl|epochs.jsonl)$' receipt.sha > paired.sha;sha256sum -c paired.sha)
  else
    bash paired.sh "$arm" "$RUN_SEED"
  fi
  (cd "fit_$arm/b_$RUN_SEED"; sha256sum -c receipt.sha >/dev/null)
  echo "Completed $arm $RUN_SEED $(date -u)"
done
echo "Training complete"
