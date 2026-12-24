#!/usr/bin/env bash
set -euo pipefail
umask 077
base=$HOME/p8/g
bundle=$1
shift
cd "$base"
source env.sh
test -f inputs.checked
test -f obs.ready
if ! test -f B_0_1223/ready; then
    test ! -e B_0_1223
    cp "$bundle/rebuild.py" archive_rebuild.py
    python "$bundle/gpu_gem_prepare.py"
fi
export V2_ARM=G BAMI_FACTOR=b BAG=B_0_1223_original arm=b
export J="$base/run_B_0_1223_original_G"
export PYTHONPATH="$J:$P:$P/src:$base"
mkdir -p "$J"
if ! test -e "$J/work"; then
    cp -a string/arm "$J/arm"
    cp -a "$bundle/placement" "$J/placement"
    cp "$bundle/variant.py" "$J/variant.py"
    ln -s "$base/B_0_1223/work" "$J/work"
    cp B_0_1223/noise.npz "$J/arm/noise.npz"
    python - "$J" <<'PY'
import sys
from pathlib import Path

root = Path(sys.argv[1])
init = root / "placement/response_init.py"
source = init.read_text()
for before, after in (
    ("x.detach().cpu().double()", "x.detach().double()"),
    ("y.detach().cpu().double()", "y.detach().double()"),
    ("x.cpu().double() @ w.cpu().double()", "x.double() @ w.double()"),
):
    if source.count(before) != 1:
        raise ValueError(f"Unrecognized FIT projection source: {before}")
    source = source.replace(before, after)
init.write_text(source)
prediction = root / "arm/predict.py"
source = prediction.read_text()
before = "        outputs[split]=torch.cat(parts).cpu().numpy()"
if source.count(before) != 1:
    raise ValueError("Unrecognized prediction archive boundary")
prediction.write_text(source.replace(before, '        outputs[split+"_raw"]=out\n' + before))
PY
fi
cd "$J"
for seed in "$@"; do
    [[ $seed =~ ^12346[456]$ ]]
    export seed key=b_$seed
    export V2_OUT="$J/$key"
    echo "START same-GEM G $seed $(date -u)"
    if ! test -s "$key/training.json"; then
        test ! -e "$key"
        python -P -m variant "$J/work" "$V2_OUT" "$seed" mask256
    fi
    PYTHONPATH="$V2_OUT/lib:$PYTHONPATH" python -P -m arm.predict "$key"
    (cd "$key" && sha256sum *.json *.jsonl *.pt *.npz > receipt.sha)
    echo "FINISHED same-GEM G $seed $(date -u)"
done
