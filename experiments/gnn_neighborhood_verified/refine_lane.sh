#!/usr/bin/env bash
# Run one fixed lane sequentially, releasing only after verified retention.
set -euo pipefail
umask 077
zone=$1
previous=$2
shift 2
root="$HOME/Library/Application Support/RICO/phase2/$(git rev-parse HEAD)/viper"
first=$1
dir=experiments/gnn_neighborhood_verified
test "$(command -v python)" = "$VIRTUAL_ENV/bin/python"
if [[ ! -s $root/$first/hydrate.log ]]; then
  bash "$dir/phase1_prepare.sh" "$first" "$zone" "$previous"
fi
grep -qx STAGED "$root/$first/hydrate.log"
vm=$(jq -er .name "$root/$first/worker.json")
for key in "$@"; do
  if [[ $key != "$first" ]]; then
    mkdir -p "$root/$key"
    cp -n "$root/$first/worker.json" "$root/$key/worker.json" || cmp "$root/$first/worker.json" "$root/$key/worker.json"
  fi
  python -u -m experiments.gnn_neighborhood_verified.phase1_viper "$key"
  jq -e --arg vm "$vm" '.request.vm==$vm and .run and (.evidence["remote.json"]|fromjson|.sha256|length==64)' "$root/$key.json" >/dev/null
done
vp release "$vm"
