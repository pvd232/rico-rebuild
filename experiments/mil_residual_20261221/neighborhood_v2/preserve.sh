#!/bin/bash
set -euo pipefail
umask 077
base=$PWD
source env.sh
vm=$(curl -fsS -H Metadata-Flavor:Google http://metadata.google.internal/computeMetadata/v1/instance/id)
test "$vm" = "$1"
url=gs://vp-7abedf2190d7f262fa7880e6b27ab921/allocate/neighborhood-v2-1221/$vm
gc(){ gcloud --project=jep-casanare-03 --account=vp-worker@jep-casanare-03.iam.gserviceaccount.com storage "$@"; }
save(){
  local key=$1
  test ! -s "$key/object.json" || return 0
  if test -f "$key/receipt.sha"; then (cd "$key"; sha256sum -c receipt.sha >/dev/null); fi
  local filename=${key//\//_}.tar.zst
  if ! test -f "$filename"; then
    tar cf - --exclude=object.json "$key" | zstd -q -T2 -2 -o "$filename.part"
    zstd -tq "$filename.part"; mv "$filename.part" "$filename"
  fi
  sha256sum "$filename" > "$filename.sha"
  gc cp --no-clobber -q "$filename" "$url/$filename"
  gc objects describe "$url/$filename" --format='json(name,bucket,generation,size,md5Hash,crc32c)' >"$key/object.new"
  python - "$key/object.new" "$filename" <<'PY'
import sys,json
from pathlib import Path
o=json.load(open(sys.argv[1])); p=Path(sys.argv[2])
assert int(o["size"])==p.stat().st_size and int(o["generation"])>0 and o["name"].endswith("/"+p.name)
print(o["generation"])
PY
  generation=$(python -c 'import sys,json;print(json.load(open(sys.argv[1]))["generation"])' "$key/object.new")
  gc cat "$url/$filename#$generation" | sha256sum | cut -d" " -f1 | cmp - <(cut -d" " -f1 "$filename.sha")
  mv "$key/object.new" "$key/object.json"
  echo VERIFIED "$filename" "$(date -u)"
}
for key in "${@:2}"; do save "$key"; done
