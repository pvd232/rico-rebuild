#!/bin/bash
set -euo pipefail
umask 077
base=$G_ROOT
source "$base/env.sh"
test -e "$base/inputs.checked"
test "$(id -un)" = machina
export V2_ARM=G BAMI_FACTOR=b seed=$1 arm=b J=$PWD key=b_$1
export V2_OUT="$J/$key" PYTHONPATH="$J:$base/rtx:$P:$P/src:$base"
cp -a "$base/string/arm" "$base/placement" .
ln -s "$base/corrected/work" work
python -P -m rtx.train_g
export PYTHONPATH="$V2_OUT/lib:$PYTHONPATH"
python -P -m arm.predict "$key"
cd "$key"
sha256sum *.json *.jsonl *.pt *.npz >receipt.sha
