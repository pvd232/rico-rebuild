#!/bin/bash
set -euo pipefail
umask 077
exec 8>secure.lock
flock -n 8 || exit 8
base=$PWD
test "$(hostname -s)" = vp-gpu-1797894737-80620763413118
export CLOUDSDK_CONFIG="$PWD/gcloud" CLOUDSDK_STORAGE_PARALLEL_COMPOSITE_UPLOAD_ENABLED=False CLOUDSDK_CORE_DISABLE_PROMPTS=1
unset GOOGLE_APPLICATION_CREDENTIALS CLOUDSDK_AUTH_ACCESS_TOKEN CLOUDSDK_AUTH_CREDENTIAL_FILE_OVERRIDE CLOUDSDK_AUTH_IMPERSONATE_SERVICE_ACCOUNT
gc(){ gcloud --project=jep-casanare-03 --account=vp-worker@jep-casanare-03.iam.gserviceaccount.com storage "$@"; }
dest=gs://vp-7abedf2190d7f262fa7880e6b27ab921/allocate/rtx-fusion-1221/01MADE9J2F73Y2AN9PAJHZDVZR
tar cf drivers.tar gate/arm/{fusion,raw_fit,predict,step_layers}.py frozen/arm/{raw_fit,predict,step_layers}.py setup.log
for ((i=0;i<340;i++));do
 for dir in results/*;do
  test -s "$dir/complete" || continue
  if test -s "$dir/verified";then continue;fi
  (
   cd "$dir"
   id=${dir#results/}
   sha256sum -c complete
   tmp=$(mktemp -d); trap 'rm -rf -- "$tmp"' EXIT
   zstd -dc fit.tar.zst | tar xf - -C "$tmp"
   tar xf metrics.tar -O ck.sha | cmp - "$tmp/ck.sha"
   (cd "$tmp"; sha256sum -c ck.sha)
   uri="$dest/$id/fit.tar.zst"
   gc cp --no-clobber -q fit.tar.zst "$uri"
   gc cat "$uri" | sha256sum | cut -d' ' -f1 | cmp - <(sha256sum fit.tar.zst|cut -d' ' -f1)
   gc objects describe "$uri" --format='json(name,bucket,generation,size,md5Hash)' >object.json
   sha256sum complete object.json >verified
   echo SECURED "$id" "$(date -u)"
  )
 done
 n=$(find results -name verified|wc -l)
 if [[ "$n" = 6 ]]; then echo FINISHED; exit 0;fi
 sleep 8
done
exit 2
