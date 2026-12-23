set -euo pipefail
umask 077
cd ~/p8
test "$(hostname -s)" = "$1"
test "$(id -un)" = machina
test "$(curl -fsS -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/email)" = vp-worker@jep-casanare-03.iam.gserviceaccount.com
shift
export P8_SEED=${P8_SEED:-123465}
[[ $P8_SEED =~ ^12346[456]$ ]]
exec 8>queue.lock
flock -n 8
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
test -f g/inputs.checked
export G_ROOT="$PWD/g" G_COMMIT=$(cat g/rtx/revision) G_TEACHERS="$PWD/cache"
base=$G_ROOT
root=$PWD
cd g
source env.sh
cd "$root"
(cd g/rtx && sha256sum -c bundle.sha --quiet)
sha256sum -c - <<'HASHES'
5ba6e9d9c40b9fe8c6ce7eeb7845cdc7df70fd952b35dce4926684e03bc6725c  src/g/rtx/seven.py
14028f23578705c9058b37381c24b96993e2df25902d628ce467946dec7de3d3  src/P74.npz
b85024bed0ce1392933c6d1c2d5fe1a7d412ae4957b7a7fb7e930d045fa80964  src/seven.sh
69e53bf4a2ce69dbc2ccffcc16ed5c9afd0a0dfe27b5e33dcfd5675c9e50d632  bundle.sh
HASHES
cp p8_router.py g/rtx/
python - <<'PY'
from pathlib import Path
source=Path("src/g/rtx/seven.py").read_text()
anchor='        for file in lib.rglob("*.py"):'
assert source.count(anchor)==1
source=source.replace(anchor,'''        from .p8_router import patch
        patch(mil)
        hashes["p8_router"]=sha(Path(__file__).with_name("p8_router.py"))
'''+anchor)
compile(source,"seven.py","exec")
Path("g/rtx/seven.py").write_text(source)
PY
sed -e 's/gcloud --quiet storage/gcloud --quiet --account=vp-worker@jep-casanare-03.iam.gserviceaccount.com --project=jep-casanare-03 storage/g' -e 's/files=(receipt.sha /files=(spec.json init.json receipt.sha /' bundle.sh >export.sh
for arm in "$@"; do
  export P8_ARM="$arm"
  job=trial_$arm
  if [[ $P8_SEED != 123465 ]]; then job=replica_${P8_SEED}_$arm; fi
  if ! mkdir "$job"; then
    test -s "$job/b_$P8_SEED/receipt.sha" || exit 12
  else
    python - "$job" <<'PY'
import sys,json,os,hashlib
from pathlib import Path
cfg=json.loads(Path('scores/P75/trial.json').read_text())
assert cfg['seed']==123465 and cfg['stop']==16 and cfg['commit']==os.environ['G_COMMIT']
cfg['seed']=int(os.environ['P8_SEED'])
cfg.update(router=os.environ["P8_ARM"],parent_driver=cfg["driver"],driver=hashlib.sha256(Path("g/rtx/seven.py").read_bytes()).hexdigest())
Path(sys.argv[1],"trial.json").write_text(json.dumps(cfg))
PY
    echo "START $arm $(date -u)"
    (cd "$job" && ln -s ../g/env env && ln -s ../src/P74.npz process.npz && bash ../src/seven.sh "$P8_SEED") >"$job/fit.log" 2>&1 || { tail -22 "$job/fit.log"; exit 1; }
    echo "FINISHED $arm $(date -u)"
  fi
  if ! test -f "$job/packet.tar"; then
    (bash export.sh "$job" "$P8_SEED" vp-7abedf2190d7f262fa7880e6b27ab921 >"$job/packet.tmp" &&
     mv "$job/packet.tmp" "$job/packet.tar" &&
     gcloud --account=vp-worker@jep-casanare-03.iam.gserviceaccount.com --project=jep-casanare-03 storage cp --no-clobber "$job/packet.tar" "$job/trial.json" "gs://vp-7abedf2190d7f262fa7880e6b27ab921/rico-rebuild/p8/$P8_KEY/$arm/" &&
     echo "EXPORTED $arm") 8>&- >"$job/archive.log" 2>&1 &
  fi
done
echo TRAINING_COMPLETE
