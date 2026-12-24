#!/usr/bin/env bash
# One durable job per worker. Reattachment reads the same completion marker.
set -euo pipefail
umask 077
key=$1
rev=$2
test "$(id -un)" = machina
test "$(cat rtx/revision)" = "$rev"
test -f inputs.checked
if mkdir "dispatch-$key" 2>/dev/null; then
  cat >"dispatch-$key/run" <<'JOB'
set -euo pipefail
key=$1
rev=$2
base=$PWD
trap 'echo $? > "$base/dispatch-$key/status"' EXIT
source env.sh
export G_COMMIT=$rev PYTHONPATH=$base
env/bin/python -P -u -m rtx.phase1 worker "$key"
cd "runs/$rev/$key"
data=b_123464
(cd "$data" && sha256sum --quiet -c receipt.sha)
tar cf retained.tar trial.json pass.json fit.log gpu.csv "$data"/{model-{8,12,16,20,24,28,32}.pt,epoch{8,12,16,20,24,28,32}.npz,receipt.sha,training.json,spec.json,epochs.jsonl,steps.jsonl,init.json,replay.json}
hash=$(sha256sum retained.tar | cut -d' ' -f1)
phase=rtx_phase1
if [[ $key == x* ]]; then phase=rtx_phase2; fi
uri="gs://vp-7abedf2190d7f262fa7880e6b27ab921/rico-rebuild/$phase/$rev/$key/$hash.tar"
gc(){ gcloud --quiet --account=vp-worker@jep-casanare-03.iam.gserviceaccount.com --project=jep-casanare-03 storage "$@"; }
gc cp --no-clobber retained.tar "$uri"
test "$(gc cat "$uri" | sha256sum | cut -d' ' -f1)" = "$hash"
printf '{"uri":"%s","sha256":"%s"}\n' "$uri" "$hash" > remote.json
JOB
  nohup bash "dispatch-$key/run" "$key" "$rev" >"dispatch-$key/log" 2>&1 </dev/null &
  echo $! >"dispatch-$key/pid"
fi
timeout 3000 bash -c 'until test -s "$1/status"; do sleep 5; done' _ "dispatch-$key"
if [[ $(cat "dispatch-$key/status") != 0 ]]; then
  tail -25 "dispatch-$key/log" >&2
  exit 1
fi
cd "runs/$rev/$key"
tar cf - remote.json trial.json pass.json b_123464/{training.json,spec.json,epochs.jsonl,steps.jsonl,init.json,replay.json,receipt.sha}
