#!/bin/bash
set -euo pipefail
umask 077
arm=$1
seed=$2
prefix=fit_$arm/b_$seed
test -s "fit_U/b_$seed/paired.sha"
test ! -e "$prefix"
log="${arm}_$seed.log"
# Own the child's process group. Stop both the wrapper and the generated
# training subprocess on mismatched pairing or invalid traces.
setsid bash fit.sh "$arm" "$seed" >"$log" 2>&1 &
job=$!
stop_on_failure(){
    kill -TERM -- "-$job" 2>/dev/null || true
    wait "$job" 2>/dev/null || true
}
trap stop_on_failure EXIT
until [[ -s "$prefix/epochs.jsonl" ]] && [[ $(wc -l < "$prefix/epochs.jsonl") -ge 5 ]]; do
    kill -0 "$job" 2>/dev/null || { tail -12 "$log"; exit 6; }
    sleep 1
done
env/bin/python -m placement.monitor "$arm" "$seed" 5
wait "$job"
trap - EXIT
env/bin/python -m placement.monitor "$arm" "$seed" 16
