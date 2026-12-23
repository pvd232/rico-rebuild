#!/bin/bash
# Keep worker-produced files private. Admit a fit only after complete digest replay.
set -euo pipefail
umask 077
arm=$1
seed=$2
[[ "$arm" =~ ^[UBCDEFGH]$ && "$seed" =~ ^12346[456]$ ]]
job=inputs/gnn_replicate/$RUN_SEED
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
rel=fit_$arm/b_$seed
dst="$job/$rel"
mkdir -p "$dst"
# On a protocol pause retain the prefix for an independent gate audit.
if ! "${remote[@]}" "cd gnn_retrieval/$rel && test -f receipt.sha"; then
  "${remote[@]}" "set -e; cd gnn_retrieval/$rel; test \$(wc -l <steps.jsonl) -ge 70; tar cf - spec.json config.json init.json steps.jsonl epochs.jsonl target.pt initial.pt teacher.pt" |
    tar xf - -C "$dst"
  echo "Partial evidence only. A complete fit receipt is absent."
  exit 8
fi
"${remote[@]}" "set -e; cd gnn_retrieval/$rel; sha256sum -c receipt.sha >/dev/null; tar cf - receipt.sha *.json *.jsonl *.pt *.npz" |
   tar xf - -C "$dst"
(cd "$dst"; shasum -a 256 -c receipt.sha)
if [[ $arm != U ]]; then
  reference="$job/fit_U/b_$seed"
  for ((i=0;i<180;i++)); do
    if [[ -s "$reference/epochs.jsonl" && -s "$reference/steps.jsonl" ]] &&
       [[ $(wc -l < "$reference/steps.jsonl") -eq 224 ]];then
      break
    fi
    sleep 5
  done
fi
(cd "$job"; PYTHONPATH=../../.. ../../../.venv/bin/python -m experiments.gnn_neighborhood_verified.placement.monitor "$arm" "$seed" 16)
