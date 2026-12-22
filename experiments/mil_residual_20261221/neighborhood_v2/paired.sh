#!/bin/bash
set -euo pipefail
umask 077
arm=$1
seed=$2
prefix=fit_$arm/b_$seed
test -s "fit_U/b_$seed/receipt.sha"
test ! -e "$prefix"
log="${arm}_$seed.log"
bash fit.sh "$arm" "$seed" >"$log" 2>&1 &
job=$!
until [[ -s "$prefix/epochs.jsonl" ]] && [[ $(wc -l < "$prefix/epochs.jsonl") -ge 5 ]]; do
    kill -0 "$job" 2>/dev/null || { tail -12 "$log"; exit 6; }
    sleep 5
done
env/bin/python -m placement.monitor "$arm" "$seed" 5
wait "$job"
env/bin/python -m placement.monitor "$arm" "$seed" 16
