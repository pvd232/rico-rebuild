#!/bin/bash
set -euo pipefail
umask 077
base=$PWD
source env.sh
export V2_ARM=$1 seed=$2
[[ "$1" =~ ^[UBCD]$ && "$2" =~ ^12346[456]$ ]]
test -s parity.json && test -s string/sentinel.json && grep -qx MASK_OK gate.log || exit 7
export J="$base/fit_$1" BAMI_FACTOR=b arm=b key=b_$seed
export PYTHONPATH="$J:$P:$P/src:$base"
export V2_OUT="$J/$key"
mkdir -p "$J"
if ! test -e "$J/work"; then
  cp -a string/arm "$J/"
  ln -s "$base/corrected/work" "$J/work"
fi
cd "$J"
echo START "$1" "$seed" "$(date -u)"
if ! test -s "$key/training.json"; then
  test ! -e "$key"
  python -P -m placement.integrate "$J/work" "$V2_OUT" "$seed" mask256
fi
export PYTHONPATH="$V2_OUT/lib:$PYTHONPATH"
python -P -m arm.predict "$key"
if [[ "$1" == U ]]; then python -P -m placement.sequence "$key"; fi
cd "$key"
sha256sum *.json *.jsonl *.pt *.npz >receipt.sha
echo FINISHED "$1" "$seed" "$(date -u)"
