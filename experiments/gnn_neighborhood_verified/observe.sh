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
(cd fit_U/b_123464; sha256sum -c paired.sha)
touch inputs.checked
for arm in C D; do
  sha256sum -c source.sha >/dev/null
  echo "Starting $arm $(date -u)"
  bash paired.sh "$arm" 123464
  (cd "fit_$arm/b_123464"; sha256sum -c receipt.sha >/dev/null)
  echo "Completed $arm $(date -u)"
done
echo "Training complete"
