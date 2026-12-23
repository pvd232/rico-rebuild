#!/usr/bin/env bash
# Recover a recorded peak or run a frozen fresh-seed comparison on the same schedule.
set -euo pipefail
umask 077
name=$1
expected=$2
if [[ $expected == replicate ]]; then
  seed=$3
  [[ $seed =~ ^12346[789]$ ]]
  case $name in
    d2-r1000) stop=12;;
    x2-r6000) stop=8;;
    x1-r6000) stop=10;;
    *) exit 2;;
  esac
  folder=replicate-$seed-$name
else
  [[ $name =~ ^x[1-4]-r[0-9]+$ && $expected =~ ^[a-f0-9]{64}$ ]]
  seed=123464
  stop=10
  folder=peak-$name
fi
if mkdir "$folder" 2>/dev/null; then
  cat >"$folder/run" <<'JOB'
set -euo pipefail
root=$PWD
export NAME=$1
expected=$2
export seed=$3 stop=$4 folder=$5
trap 'echo $? > "$root/$folder/status"' EXIT
test "$(id -un)" = machina
test -f inputs.checked
(cd rtx && sha256sum --quiet -c bundle.sha)
export G_ROOT=$root G_COMMIT=$(cat rtx/revision) G_TEACHERS=$root/cache-$seed
test "$G_COMMIT" = 54a37d99241558c3beb19869721750679e2e3921
base=$root
source env.sh
export PYTHONPATH=$base
python - <<'PY'
import json, os
from pathlib import Path
from rtx.phase1 import trial
from rtx.render import sub
cfg=trial(os.environ["NAME"],os.environ["G_COMMIT"])
cfg.update(stop=int(os.environ["stop"]),seed=int(os.environ["seed"]),level=5)
Path(os.environ["folder"],"trial.json").write_text(json.dumps(cfg))
dst=Path("rtx/ten.py")
dst.write_bytes(Path("rtx/train_g.py").read_bytes())
sub(dst,"stop in (1, 4, 8, 12,", "stop in (1, 4, 8, 10, 12,")
PY
cd "$folder"
ln -s ../env env
export V2_ARM=G BAMI_FACTOR=b arm=b J=$PWD key=b_$seed
export V2_OUT="$J/$key" PYTHONPATH="$J:$base/rtx:$P:$P/src:$base"
cp -a "$base/string/arm" "$base/placement" .
ln -s "$base/corrected/work" work
python -P -m rtx.ten
cd "$key"
if [[ $expected != replicate ]]; then echo "$expected  epoch10.npz" | sha256sum -c -; fi
cmp "model-$stop.pt" model.pt
hash=$(sha256sum "model-$stop.pt" | cut -d' ' -f1)
uri="gs://vp-7abedf2190d7f262fa7880e6b27ab921/rico-rebuild/rtx_peak/$hash.pt"
gc(){ gcloud --quiet --account=vp-worker@jep-casanare-03.iam.gserviceaccount.com --project=jep-casanare-03 storage "$@"; }
gc cp --no-clobber "model-$stop.pt" "$uri"
test "$(gc cat "$uri" | sha256sum | cut -d' ' -f1)" = "$hash"
echo "$uri" > checkpoint.uri
cd ..
export PYTHONPATH="$V2_OUT/lib:$PYTHONPATH"
sed -i '/^        if split == "tune":/i\        outputs[split+"_raw"]=out' arm/predict.py
python -P -m arm.predict "$key"
cd "$key"
sha256sum predictions.npz "epoch$stop.npz" "model-$stop.pt" training.json epochs.jsonl steps.jsonl spec.json > receipt.sha
tar cf packet.tar predictions.npz "epoch$stop.npz" training.json epochs.jsonl steps.jsonl receipt.sha checkpoint.uri spec.json
JOB
  nohup bash "$folder/run" "$name" "$expected" "$seed" "$stop" "$folder" >"$folder/log" 2>&1 </dev/null &
  echo $! >"$folder/pid"
fi
timeout 1200 bash -c 'until test -s "$1/status"; do sleep 4; done' _ "$folder"
if [[ $(cat "$folder/status") != 0 ]]; then
  tail -30 "$folder/log" >&2
  exit 1
fi
cat "$folder/b_$seed/packet.tar"
