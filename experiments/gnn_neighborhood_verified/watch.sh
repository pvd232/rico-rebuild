#!/bin/bash
# Collect sealed evidence as soon as each arm finishes. Keep failures visible.
set -euo pipefail
umask 077
job=inputs/gnn_replicate/$RUN_SEED
d=experiments/gnn_neighborhood_verified
read -r vm id < <(.venv/bin/python - "$job/worker.json" <<'PY'
import json,sys
w=json.load(open(sys.argv[1]))
if w["project"]!="jep-casanare-03" or w["model"]!="SPOT":raise ValueError("wrong worker")
print(w["name"],w["id"])
PY
)
sock=/tmp/gnn-retrieval-"$id"
test -S "$sock"
remote=(ssh -S "$sock" -o ForwardAgent=no -o BatchMode=yes gpu)
test "$("${remote[@]}" 'hostname -s')" = "$vm"
test "$("${remote[@]}" 'curl -fsS -H Metadata-Flavor:Google http://metadata.google.internal/computeMetadata/v1/instance/id')" = "$id"
for arm in U G; do
  prefix="fit_$arm/b_$RUN_SEED"
  echo "Waiting for $arm $(date -u)"
  state=$("${remote[@]}" "cd gnn_retrieval || exit 7
    while kill -0 \$(cat pilot.pid) 2>/dev/null && ! test -s '$prefix/receipt.sha'; do sleep 6; done
    if test -s '$prefix/receipt.sha';then echo complete
    elif test -s '$prefix/steps.jsonl';then echo partial
    else echo missing;fi")
  if [[ "$state" == missing ]]; then
    "${remote[@]}" "cd gnn_retrieval; cat pilot.log" >"$job/pilot.log"
    grep -q 'Lease margin reached' "$job/pilot.log" || exit 7
    break
  fi
  rc=0
  bash "$d/collect.sh" "$arm" $RUN_SEED >"$job/$arm.collection" 2>&1 || rc=$?
  echo "$arm collection status $rc $(date -u)"
  if [[ "$state" == partial && $rc == 8 ]]; then
    "${remote[@]}" "cd gnn_retrieval; cat pilot.log" >"$job/pilot.log"
    grep -q "Paused at $arm with code 8" "$job/pilot.log" || exit 7
    break
  fi
  [[ "$state" == complete && $rc == 0 ]] || exit 7
done
"${remote[@]}" 'cd gnn_retrieval; cat pilot.log' >"$job/pilot.log"
echo "Collected $(date -u)"
