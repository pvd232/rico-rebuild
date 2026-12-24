#!/bin/bash
set -euo pipefail
base=$PWD
source env.sh
export seed=123464 key=b_123464 arm=b BAMI_FACTOR=b
for a in "$@"; do
  export LABEL=$a V2_ARM=C J="$base/fit_$a"
  export V2_OUT="$J/$key"
  export PYTHONPATH="$V2_OUT/lib:$J:$P:$P/src:$base"
  (cd "$J"; python -P -m placement.probe "$key")
done
