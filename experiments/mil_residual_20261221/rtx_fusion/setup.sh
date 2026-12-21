#!/bin/bash
set -euo pipefail
umask 077
export CLOUDSDK_CONFIG="$PWD/gcloud" CLOUDSDK_STORAGE_PARALLEL_COMPOSITE_UPLOAD_ENABLED=False CLOUDSDK_CORE_DISABLE_PROMPTS=1
mkdir -p "$CLOUDSDK_CONFIG"
unset GOOGLE_APPLICATION_CREDENTIALS CLOUDSDK_AUTH_ACCESS_TOKEN CLOUDSDK_AUTH_CREDENTIAL_FILE_OVERRIDE CLOUDSDK_AUTH_IMPERSONATE_SERVICE_ACCOUNT
meta(){ curl -fsS -H Metadata-Flavor:Google "http://metadata.google.internal/computeMetadata/v1/$1"; }
test "$(meta project/project-id)" = jep-casanare-03
test "$(meta instance/service-accounts/default/email)" = vp-worker@jep-casanare-03.iam.gserviceaccount.com
test "$(meta instance/name)" = "$(hostname -s)"
test "$(meta instance/id)" = 3396944462709263546
test "$(id -un)" = machina
test "$(meta instance/scheduling/preemptible)" = TRUE
v=dual
base=$PWD
dest=gs://vp-7abedf2190d7f262fa7880e6b27ab921/allocate/stringmask-1221-2206
vb=gs://bami-viper-495543090294
gc(){ gcloud --project=jep-casanare-03 --account=vp-worker@jep-casanare-03.iam.gserviceaccount.com storage "$@"; }
download(){
 for n in 1 2 3; do
  if gc cp -q "$1" "$2" && echo "$3  $2"|sha256sum -c -;then return;fi
  sleep 4
 done;exit 1
}
mkdir -p py env frozen/{arm,work} common
runtime(){
 download "$vb/allocate/learn256-1221-0732/$1.zst" "$1.zst" "$2"
 zstd -dc "$1.zst"|tar xf - -C "$1"
}
runtime env 5b1517d453e687ae534d47c364f12df6177a901e99c2887a3fd2228c32657b73 & a=$!
runtime py 2fc8f9104be2dfdff69e3b384feedbb2eb873af58324f9e452bb6aed21aaeef7 & b=$!
download "$vb/viper/pvd232/bami_milfactor_1221_1633/blobs/d00e4b0805308b60c09405cc796f7cc7ce83531cb6422c595f7426772edc56be" materials.tar d00e4b0805308b60c09405cc796f7cc7ce83531cb6422c595f7426772edc56be & c=$!
case $v in
masked) h=539b03626997f82a5b2f6b628c919e7a9a398b7f475ce60d653552b1334362ce;; fallback) h=8b76a7a68a95766ff8add3f369703b78a260a0ad518242d743e63667af439ddf;; dual) h=a16231e0cd3b5dc33a1f5b4a23ffcb7020849a8473f2a9c132cdf8e1ad637352;; esac
download "$dest/input/$v.zst" "$v.zst" "$h"
zstd -dc "$v.zst" > "$v.pt"
wait "$c"
tar xf materials.tar -C frozen
(cd frozen; sha256sum -c sha.txt)
zstd -dc frozen/common.zst | tar xf - -C common
zstd -dc frozen/data.zst | tar xf - -C frozen/work
tar xzf frozen/program.tgz -C frozen/arm
wait "$a"; wait "$b"
mkdir -p env/bin; ln -sf "$PWD/py/bin/python3.13" env/bin/python
sed -i "s|^home = .*|home = $PWD/py/bin|" env/pyvenv.cfg
export VIRTUAL_ENV="$base/env" PATH="$base/env/bin:$PATH" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1
export P="$base/common" R="$base/common" D="$base/common" MPLCONFIGDIR="$base/common/mpl" J="$base/frozen"
export PYTHONPATH="$J:$P:$P/src"
python apply.py "$v"
echo READY
