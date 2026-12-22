#!/bin/bash
set -euo pipefail
umask 077
base=$PWD
source env.sh
export seed=123464 key=b_123464 arm=b BAMI_FACTOR=b
for a in U C; do
  export V2_ARM=$a J="$base/fit_$a"
  export V2_OUT="$J/$key"
  export PYTHONPATH="$V2_OUT/lib:$J:$P:$P/src:$base"
  (cd "$J"; python -P -m placement.diagnose "$key")
done
sha256sum donor_{U,C}.npz > donor.sha
