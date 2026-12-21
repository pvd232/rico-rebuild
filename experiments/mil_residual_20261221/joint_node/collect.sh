#!/bin/bash
# Run from the Mac after secure.sh starts. A completed folder is independently checked.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
read -r host vm < <(bash secure.sh --identity)
worker() {
  ssh -o BatchMode=yes -o ConnectTimeout=12 -S /tmp/rtxJoint1221 gpu "test \"\$(hostname -s)\" = '$host' && test \"\$(curl -fsS -H Metadata-Flavor:Google http://metadata.google.internal/computeMetadata/v1/instance/id)\" = '$vm' && cd ~/joint && $1"
}
verify_local() (
  cd "$1"
  shasum -a 256 -c verified
  "$HOME/Developer/rico-rebuild/.venv/bin/python" -B - "$vm" "$2" <<'PY'
import hashlib,json,sys,tarfile
from pathlib import Path
obj=json.loads(Path("object.json").read_bytes())
assert obj["bucket"]=="vp-7abedf2190d7f262fa7880e6b27ab921"
assert obj["name"]==f"allocate/joint-node-1221/{sys.argv[1]}/{sys.argv[2]}/fit.tar.zst"
assert int(obj["generation"])>0 and int(obj["size"])>0
def checks(raw):
    pairs=[s.split(maxsplit=1) for s in raw.decode().splitlines()]
    result={k:v for v,k in pairs}
    assert len(result)==len(pairs)
    return result
complete=checks(Path("complete").read_bytes())
assert set(complete)=={"metrics.tar","fit.tar.zst","train.log","predict.log"}
for name in ("metrics.tar","train.log","predict.log"):
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==complete[name], name
with tarfile.open("metrics.tar") as t:
    ck=checks(t.extractfile("ck.sha").read())
    for name in ("config.json","spec.json","training.json"):
        assert hashlib.sha256(t.extractfile(name).read()).hexdigest()==ck[name],name
    tr=json.load(t.extractfile("training.json"))
    assert int(tr["seed"])==int(sys.argv[2].split("_")[-1])
    assert tr["HOLD_outcome_access"] is False
PY
)
mkdir -p results
for ((i=0;i<400;i++)); do
  found=$(worker 'if test -d results; then find results -name verified -print; fi') || { sleep 12; continue; }
  for file in $found; do
    [[ "$file" =~ ^results/(zero|response|joint)_12346[456]/verified$ ]] || exit 1
    test -s "$file" && continue
    folder=$(dirname "$file")
    test ! -e "$folder" || { echo "Conflicting $folder" >&2; exit 1; }
    work=$(mktemp -d "$PWD/results/.partial.XXXXXX")
    if worker "cd $folder && tar cf - verified metrics.tar object.json complete train.log predict.log" | tar xf - -C "$work"; then
      verify_local "$work" "${folder#results/}"
      mv "$work" "$folder"
      echo "COLLECTED $folder $(date -u)"
    else
      rm -rf -- "$work"
    fi
  done
  n=0
  for id in {zero,response,joint}_12346{4,5,6}; do
    if test -s "results/$id/verified"; then n=$((n+1)); fi
  done
  if [[ "$n" == 9 ]]; then
    for id in {zero,response,joint}_12346{4,5,6}; do verify_local "results/$id" "$id"; done
    worker 'tar cf - secure.log setup.log fits.log' | tar xf -
    echo RECEIVED
    exit 0
  fi
  sleep 12
done
exit 2
