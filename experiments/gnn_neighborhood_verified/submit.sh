#!/bin/bash
# Run from repository root on the private controller, after provisioning by vp.
set -euo pipefail
umask 077
d=experiments/gnn_neighborhood_verified
job=inputs/gnn_fresh
read -r vm id zone < <(.venv/bin/python - "$job/worker.json" <<'PY'
import json,sys
w=json.load(open(sys.argv[1]))
if w["project"]!="jep-casanare-03" or w["model"]!="SPOT" or not w["zone"].startswith("asia-east1-"):
    raise ValueError("wrong worker")
print(w["name"],w["id"],w["zone"])
PY
)
sock=/tmp/gnn-independent-"$id"
if ! ssh -S "$sock" -O check gpu 2>/dev/null; then
  ssh -o ForwardAgent=no -o BatchMode=yes -o ConnectTimeout=25 -MNf -S "$sock" gpu
fi
remote=(ssh -S "$sock" -o ForwardAgent=no -o BatchMode=yes gpu)
test "$("${remote[@]}" 'hostname -s')" = "$vm"
root="$PWD"
(cd "$job/reference"; shasum -a 256 -c "$root/$d/reference.sha")
test ! -e "$job/source.sha"
(cd "$d"; shasum -a 256 placement/*.py reference.sh setup.sh env.sh gate.sh fit.sh paired.sh) > "$job/source.sha"
cat "$d/reference.sha" >> "$job/source.sha"
COPYFILE_DISABLE=1 tar cf - -C "$root/$d" placement reference.sh setup.sh env.sh gate.sh fit.sh paired.sh -C "$root/$job/reference" . -C "$root/$job" source.sha |
  "${remote[@]}" "set -eu; umask 077; mkdir gnn_fresh; cd gnn_fresh; tar xf -; sha256sum -c source.sha"
"${remote[@]}" "set -eu; cd gnn_fresh; export VM='$vm' INSTANCE='$id' ZONE='$zone'; nohup bash -c 'bash reference.sh >reference.log 2>&1 && bash gate.sh >gate.log 2>&1 && echo complete >R.done' </dev/null >launch.log 2>&1 & echo \$! >pid; cat pid"
