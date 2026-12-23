#!/usr/bin/env bash
# Replay the TUNE-selected checkpoint without opening evaluation targets on the GPU.
set -euo pipefail
umask 077
name=$1
epoch=$2
[[ $name =~ ^[dx][0-9]+-r[0-9]+$ && $epoch =~ ^(8|12|16|20|24|28|32)$ ]]
root=$PWD
job=$root/held/$name
cd "$job"
if [[ -s packet.tar ]]; then cat packet.tar; exit; fi
exec 9>lock
flock -n 9
export G_ROOT=$root G_COMMIT=$(cat "$root/rtx/revision") G_TEACHERS=$root/cache
export V2_ARM=G BAMI_FACTOR=b seed=123464 arm=b J=$PWD key=b_123464
base=$root
ln -sfn "$root/env" env
source "$root/env.sh" >&2
export V2_OUT="$J/$key" PYTHONPATH="$J:$base/rtx:$P:$P/src:$base"
if [[ -s uri && ! -s "$key/model-$epoch.pt" ]]; then
  uri=$(cat uri)
  [[ $uri == gs://vp-7abedf2190d7f262fa7880e6b27ab921/rico-rebuild/rtx_phase* ]]
  gcloud --quiet --project=jep-casanare-03 --account=vp-worker@jep-casanare-03.iam.gserviceaccount.com storage cp "$uri" retained.tar >&2
  echo "$(basename "$uri" .tar)  retained.tar" | sha256sum -c - >&2
  tar xf retained.tar "$key/model-$epoch.pt" "$key/epoch$epoch.npz"
fi
cd "$key"
sha256sum -c selected.sha >&2
ln -sfn "model-$epoch.pt" model.pt
cd ..
if [[ ! -s ready ]]; then
  cp -a "$root/string/arm" "$root/placement" .
  ln -sfn "$root/corrected/work" work
  python -P - "$epoch" <<'PY' >&2
import sys, json, os
from pathlib import Path
from rtx.render import runtime, sha, sources, sub
folder=Path(os.environ["V2_OUT"])
epoch=int(sys.argv[1])
spec=json.loads((folder/"spec.json").read_text())
trial=spec["experiment"]
c,level=trial["recipe"],trial["level"]
sources(Path.cwd(),c,level,32)
from arm import raw_fit
from placement import integrate
hashes=raw_fit.prepare("mask256",folder,Path("work/sensitivity/lib"))
lib=folder/"lib"
integrate.install(lib/"rico/domain/mil",hashes)
runtime(lib,c,level,32)
for name,expected in spec["patches"].items():
    path=folder/name if name.startswith("lib/") else Path(name)
    if name.startswith(("lib/","arm/","placement/")):
        assert sha(path)==expected,name
pred=Path("arm/predict.py")
sub(pred,'record={"epoch":32,"tune":tr["selection"]["value"]}',
    'record={"epoch":%d,"tune":json.loads((folder/"epochs.jsonl").read_text().splitlines()[%d])["raw"]}'%(epoch,epoch-1))
sub(pred,'saved = np.load(folder / "tune_predictions.npz")',f'saved = np.load(folder / "epoch{epoch}.npz")')
sub(pred,'saved["prediction"]','saved["raw"]')
sub(pred,'        if split == "tune":','        outputs[split+"_raw"]=out\n        if split == "tune":')
sub(pred,'        assert np.isfinite(outputs[split]).all()', '''        assert np.isfinite(outputs[split]).all()
        if split=="tune":
            np.testing.assert_allclose(outputs[split],saved["adjusted"],atol=1e-6,rtol=1e-5)''')
PY
  touch ready
fi
export PYTHONPATH="$V2_OUT/lib:$PYTHONPATH"
python -P -m arm.predict "$key" >&2
cd "$key"
tar cf ../packet.tmp predictions.npz replay.json selected.sha
mv ../packet.tmp ../packet.tar
cat ../packet.tar
