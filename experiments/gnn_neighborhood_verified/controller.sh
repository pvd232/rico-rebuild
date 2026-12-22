#!/bin/bash
# Use the immutable allocation identity. No default worker aliases.
set -euo pipefail
umask 077
d=experiments/gnn_neighborhood_verified
j=inputs/gnn_observe
read -r vm id zone < <(.venv/bin/python - "$j/worker.json" <<'PY'
import sys,json
w=json.load(open(sys.argv[1]))
if w['project']!='jep-casanare-03' or w["model"]!="SPOT" or w["machine"]!="g2-standard-4":
    raise ValueError("unexpected worker")
print(w["name"],w["id"],w["zone"])
PY
)
s=/tmp/gnn-observe-"$id"
if ! ssh -S "$s" -O check gpu 2>/dev/null;then
  CLOUDSDK_ACTIVE_CONFIG_NAME=work gcloud compute ssh "$vm" --tunnel-through-iap --project=jep-casanare-03 --zone="$zone" --quiet -- -o ForwardAgent=no -o BatchMode=yes -o ConnectTimeout=90 -MNf -S "$s"
fi
verify_worker(){
  test "$(ssh -S "$s" gpu hostname -s)" = "$vm"
  test "$(ssh -S "$s" gpu 'curl -fsS -H Metadata-Flavor:Google http://metadata.google.internal/computeMetadata/v1/instance/id')" = "$id"
}
verify_worker
bash "$d/submit.sh" >"$j/submit.log" 2>&1
bash "$d/watch.sh" >"$j/watch.log" 2>&1 &
watcher=$!
echo "$watcher" > "$j/watch.pid"
bash "$d/certify-pilot.sh" "$watcher" >"$j/certify.log" 2>&1 &
certifier=$!
wait "$watcher"
grep -qx 'Training complete' "$j/pilot.log"
verify_worker
vp release "$vm" >"$j/release.log" 2>&1
wait "$certifier"
echo "C and D complete"
