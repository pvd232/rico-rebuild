#!/bin/bash
# Run from the Mac. The worker receives only this script and the checked VM identity.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
bucket=vp-7abedf2190d7f262fa7880e6b27ab921
identity() {
  "$HOME/Developer/rico-rebuild/.venv/bin/python" -B - "$bucket" <<'PY'
import json, re, sys
from pathlib import Path
r=json.loads(Path("rtx.json").read_bytes())
if not (r["project"]=="jep-casanare-03" and r["bucket"]==sys.argv[1]
        and r["model"]=="SPOT" and r["machine"]=="g4-standard-48"
        and r["accelerators"]==[{"type":"nvidia-rtx-pro-6000","count":1}]
        and re.fullmatch(r"vp-gpu-[0-9]+-[0-9]+",r["name"])
        and re.fullmatch(r"[0-9]+",str(r["id"]))):
    raise ValueError("Unexpected worker receipt")
print(r["name"],r["id"])
PY
}
case ${1:-} in
  --identity) identity; exit ;;
  --worker) host=$2; vm=$3 ;;
  "")
    read -r host vm < <(identity)
    digest=$(shasum -a 256 secure.sh | cut -d' ' -f1)
    ssh -o BatchMode=yes -o ConnectTimeout=12 -S /tmp/rtxJoint1221 gpu "
      set -eu
      umask 077
      test \"\$(hostname -s)\" = '$host'
      test \"\$(curl -fsS -H Metadata-Flavor:Google http://metadata.google.internal/computeMetadata/v1/instance/id)\" = '$vm'
      cd ~/joint
      if test -s secure.pid && kill -0 \"\$(cat secure.pid)\" 2>/dev/null; then echo ALREADY_RUNNING; exit 0; fi
      cat >secure.sh.incoming
      echo '$digest  secure.sh.incoming' | sha256sum -c -
      mv secure.sh.incoming secure.sh
      nohup bash secure.sh --worker '$host' '$vm' >>secure.log 2>&1 </dev/null &
      echo \$! >secure.pid
      echo BACKUP_STARTED \$!
    " <secure.sh
    exit ;;
  *) exit 2 ;;
esac
meta() { curl -fsS -H Metadata-Flavor:Google "http://metadata.google.internal/computeMetadata/v1/$1"; }
test "$(hostname -s)" = "$host"
test "$(id -un)" = machina
test "$(meta instance/id)" = "$vm"
test "$(meta project/project-id)" = jep-casanare-03
test "$(meta instance/scheduling/preemptible)" = TRUE
test "$(meta instance/service-accounts/default/email)" = vp-worker@jep-casanare-03.iam.gserviceaccount.com
exec 8>secure.lock
flock -n 8 || exit 8
export CLOUDSDK_CONFIG="$PWD/gcloud" CLOUDSDK_STORAGE_PARALLEL_COMPOSITE_UPLOAD_ENABLED=False CLOUDSDK_CORE_DISABLE_PROMPTS=1
unset GOOGLE_APPLICATION_CREDENTIALS CLOUDSDK_AUTH_ACCESS_TOKEN CLOUDSDK_AUTH_CREDENTIAL_FILE_OVERRIDE CLOUDSDK_AUTH_IMPERSONATE_SERVICE_ACCOUNT
gc() { gcloud --project=jep-casanare-03 --account=vp-worker@jep-casanare-03.iam.gserviceaccount.com storage "$@"; }
dest="gs://$bucket/allocate/joint-node-1221/$vm"
secure_one() (
  id=$1
  cd "results/$id"
  sha256sum -c complete
  tmp=$(mktemp -d)
  trap 'rm -rf -- "$tmp"' EXIT
  zstd -dc fit.tar.zst | tar xf - -C "$tmp"
  tar xf metrics.tar -O ck.sha | cmp - "$tmp/ck.sha"
  (cd "$tmp"; sha256sum -c ck.sha)
  uri="$dest/$id/fit.tar.zst"
  gc cp --no-clobber -q fit.tar.zst "$uri"
  gc objects describe "$uri" --format='json(name,bucket,generation,size,md5Hash)' >object.json
  generation=$(python3 -c 'import json; g=int(json.load(open("object.json"))["generation"]); assert g>0; print(g)')
  gc cat "$uri#$generation" | sha256sum | cut -d' ' -f1 | cmp - <(sha256sum fit.tar.zst | cut -d' ' -f1)
  sha256sum complete object.json >verified.tmp
  mv verified.tmp verified
  echo SECURED "$id" "$generation" "$(date -u)"
)
for ((i=0;i<540;i++)); do
  n=0
  for id in {zero,response,joint}_12346{4,5,6}; do
    test -s "results/$id/complete" || continue
    if ! test -s "results/$id/verified"; then secure_one "$id"; fi
    n=$((n+1))
  done
  if [[ "$n" == 9 ]]; then echo FINISHED; exit 0; fi
  sleep 8
done
exit 2
