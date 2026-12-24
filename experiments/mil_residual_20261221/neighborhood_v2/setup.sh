set -euo pipefail
umask 077
test "$(hostname -s)" = "$VM"
test "$(id -un)" = machina
export CLOUDSDK_CONFIG="$PWD/gcloud"
mkdir -p "$CLOUDSDK_CONFIG"
unset GOOGLE_APPLICATION_CREDENTIALS CLOUDSDK_AUTH_ACCESS_TOKEN CLOUDSDK_AUTH_CREDENTIAL_FILE_OVERRIDE CLOUDSDK_AUTH_IMPERSONATE_SERVICE_ACCOUNT
test ! -e "$CLOUDSDK_CONFIG/application_default_credentials.json"
base=http://metadata.google.internal/computeMetadata/v1
meta(){ curl -fsS -H Metadata-Flavor:Google "$base/$1"; }
test "$(meta instance/id)" = "$INSTANCE"
test "$(meta project/project-id)" = jep-casanare-03
test "$(meta instance/zone)" = projects/495543090294/zones/"$ZONE"
account=$(meta instance/service-accounts/default/email)
test "$account" = vp-worker@jep-casanare-03.iam.gserviceaccount.com
echo "$account"
meta instance/service-accounts/default/token | grep -oE '"expires_in" *: *[0-9]+'
gc(){ gcloud --account="$account" --project=jep-casanare-03 storage "$@"; }
vb=gs://bami-viper-495543090294
repo=gs://vp-7abedf2190d7f262fa7880e6b27ab921/viper/pvd232/rico_rebuild/blobs
gc objects describe "$repo/58def60f1bd821a2acb341e14ab7ef1e9b0698a8676718a89d98805d3301a8e6" --format="value(size)"
download(){
 local url=$1 target=$2 sha=$3
 if ! test -s "$target"; then gc cp --no-clobber -q "$url" "$target"; fi
 echo "$sha  $target" | sha256sum -c -
}
mkdir -p frozen/{work,arm} env py common
runtime(){
 download "$vb/allocate/learn256-1221-0732/$1.zst" "$1.zst" "$2"
 zstd -dc "$1.zst" | tar xf - -C "$1"
}
runtime env 5b1517d453e687ae534d47c364f12df6177a901e99c2887a3fd2228c32657b73 & a=$!
runtime py 2fc8f9104be2dfdff69e3b384feedbb2eb873af58324f9e452bb6aed21aaeef7 & b=$!
download "$repo/92a676b7cabe2982bc0fa5eb55914ab0144bbd274996e59a34cd81ecad52fc8d" string.pt 92a676b7cabe2982bc0fa5eb55914ab0144bbd274996e59a34cd81ecad52fc8d & c=$!
download "$repo/c079ab4ae779a0b4220e892a2b52bdc528d203c0d22835ea7f20d8a616477351" string112.pt c079ab4ae779a0b4220e892a2b52bdc528d203c0d22835ea7f20d8a616477351
download "$repo/58def60f1bd821a2acb341e14ab7ef1e9b0698a8676718a89d98805d3301a8e6" string-manifest.json 58def60f1bd821a2acb341e14ab7ef1e9b0698a8676718a89d98805d3301a8e6
download "$vb/viper/pvd232/bami_milfactor_1221_1633/blobs/d00e4b0805308b60c09405cc796f7cc7ce83531cb6422c595f7426772edc56be" materials.tar d00e4b0805308b60c09405cc796f7cc7ce83531cb6422c595f7426772edc56be
tar xf materials.tar -C frozen
(cd frozen; sha256sum -c sha.txt)
zstd -dc frozen/common.zst | tar xf - -C common
zstd -dc frozen/data.zst | tar xf - -C frozen/work
tar xzf frozen/program.tgz -C frozen/arm
wait "$a"; wait "$b"; wait "$c"
mkdir -p env/bin
if ! test -x env/bin/python; then ln -sf "$PWD/py/bin/python3.13" env/bin/python; fi
sed -i "s|^home = .*|home = $PWD/py/bin|" env/pyvenv.cfg
echo READY
