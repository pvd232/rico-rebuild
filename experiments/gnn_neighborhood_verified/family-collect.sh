#!/bin/bash
# One job per Family64 seed. Check the matching U trace before release.
set -euo pipefail
umask 077
seed=$1
[[ $seed =~ ^12346[456]$ ]]
export RUN_SEED=H$seed
d=experiments/gnn_neighborhood_verified
job=inputs/gnn_replicate/$RUN_SEED
read -r vm id < <(.venv/bin/python - "$job/worker.json" <<'PY'
import sys,json
w=json.load(open(sys.argv[1]))
assert w["project"] == "jep-casanare-03" and w["model"]=="SPOT"
print(w["name"],w["id"])
PY
)
remote=(ssh -S "/tmp/gnn-retrieval-$id" -o ForwardAgent=no -o BatchMode=yes gpu)
verify_worker(){
  test "$("${remote[@]}" hostname -s)" = "$vm"
  test "$("${remote[@]}" 'curl -fsS -H Metadata-Flavor:Google http://metadata.google.internal/computeMetadata/v1/instance/id')" = "$id"
}
verify_worker
"${remote[@]}" 'cd gnn_retrieval || exit 7
  while kill -0 $(cat pilot.pid) 2>/dev/null && ! grep -qx "Training complete" pilot.log; do sleep 7; done
  cat pilot.log' >"$job/pilot.log"
grep -qx 'Training complete' "$job/pilot.log"
for ((i=0;i<120;i++));do
  if test -s "$job/fit_U/b_$seed/epochs.jsonl"; then break;fi
  sleep 5
done
bash "$d/collect.sh" H "$seed" > "$job/H.collection" 2>&1
verify_worker
vp release "$vm" >"$job/release.log" 2>&1
echo "H complete"
