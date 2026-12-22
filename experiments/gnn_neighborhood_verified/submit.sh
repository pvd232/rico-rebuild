#!/bin/bash
# Run from repository root on the private controller, after provisioning by vp.
set -euo pipefail
umask 077
d=experiments/gnn_neighborhood_verified
job=inputs/gnn_replicate/$RUN_SEED
read -r vm id zone < <(.venv/bin/python - "$job/worker.json" <<'PY'
import json,sys
w=json.load(open(sys.argv[1]))
if w["project"]!="jep-casanare-03" or w["model"]!="SPOT" or not w["zone"].startswith(("us-central1-","us-east1-","us-east4-","us-west1-","us-west4-","asia-east1-","asia-southeast1-")):
    raise ValueError("wrong worker")
print(w["name"],w["id"],w["zone"])
PY
)
sock=/tmp/gnn-retrieval-"$id"
test -S "$sock"
remote=(ssh -S "$sock" -o ForwardAgent=no -o BatchMode=yes gpu)
test "$("${remote[@]}" 'hostname -s')" = "$vm"
root="$PWD"
(cd "$job/reference"; shasum -a 256 -c "$root/$d/reference.sha")
test ! -e "$job/source.sha"
(cd "$d"; shasum -a 256 placement/*.py observe.sh setup.sh env.sh fit.sh paired.sh evidence/{correction,sentinel,parity}.json) >"$job/source.sha"
cat "$d/reference.sha" >>"$job/source.sha"
COPYFILE_DISABLE=1 tar --no-xattrs -cf - -C "$root/$d" placement observe.sh setup.sh env.sh fit.sh paired.sh evidence/{correction,sentinel,parity}.json -C "$root/$job/reference" . -C "$root/$job" source.sha |
  "${remote[@]}" "set -eu; umask 077; mkdir gnn_retrieval; cd gnn_retrieval; tar xf -; sha256sum -c source.sha"
"${remote[@]}" "set -eu; cd gnn_retrieval; export VM='$vm' INSTANCE='$id' ZONE='$zone' RUN_SEED='$RUN_SEED'; nohup bash observe.sh >pilot.log 2>&1 </dev/null & echo \$! >pilot.pid; cat pilot.pid"
