#!/bin/bash
# Runs after the frozen, keyless runtime and inputs are hydrated on the L4.
set -euo pipefail
umask 077
root=$PWD
seed=123465
job=$root/tune
base=$root/g
test -e "$base/inputs.checked"
test "$(id -un)" = machina
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
mkdir "$job"
trap 'echo $? > "$job/status"' EXIT
cp "$root/selected_driver.py" "$base/rtx/selected_driver.py"
(cd "$base/rtx"; sha256sum -c bundle.sha --quiet)
cp "$root/trial.json" "$job/trial.json"
cd "$job"
ln -s "$base/env" env
source "$base/env.sh"
export G_ROOT="$base" G_COMMIT=$(cat "$base/rtx/revision") G_TEACHERS="$root/cache"
export V2_ARM=G BAMI_FACTOR=b seed="$seed" arm=b J="$PWD" key="b_$seed"
export V2_OUT="$J/$key" PYTHONPATH="$J:$base/rtx:$P:$P/src:$base"
cp -a "$base/string/arm" "$base/placement" .
ln -s "$base/corrected/work" work
ln -s "$root/src/P74.npz" process.npz
python -P -m rtx.selected_driver
# Freeze and hash selected checkpoint before creating and scoring HOLD predictions.
cd "$key"
python - <<'PY'
import json
from pathlib import Path
r = json.loads(Path("training.json").read_text())
values = [x["metrics"]["pearson_delta"] for x in r["history"]]
assert r["selection"]["rule"] == "best_adjusted_tune_min8_patience5_max32"
assert r["selected_epoch"] == 1 + max(range(len(values)), key=values.__getitem__)
assert not r["HOLD_outcome_access"]
assert r["completed_passes"] == len(values) <= 32
assert r["selection"]["value"] == max(values)
PY
sha256sum model.pt training.json > selection.sha
cd ..
export PYTHONPATH="$V2_OUT/lib:$PYTHONPATH"
sed -i 's/for split in ("tune",):/for split in ("tune","hold"):/' arm/predict.py
python -P -m arm.predict "$key"
cd "$key"
sha256sum -c selection.sha
hash=$(sha256sum model.pt | cut -d' ' -f1)
uri="gs://vp-7abedf2190d7f262fa7880e6b27ab921/rico-rebuild/process_readout/checkpoints/$hash.pt"
export CLOUDSDK_CONFIG="$base/gcloud"
gcloud --quiet storage cp --no-clobber model.pt "$uri"
actual=$(gcloud --quiet storage cat "$uri" | sha256sum | cut -d' ' -f1)
test "$actual" = "$hash"
printf '{"uri":"%s","sha256":"%s"}\n' "$uri" "$hash" > remote.json
files=(selection.sha remote.json training.json steps.jsonl epochs.jsonl predictions.npz replay.json gates.npz spec.json)
sha256sum "${files[@]}" >receipt.sha
tar -cf "$job/packet.tar.tmp" receipt.sha "${files[@]}"
mv "$job/packet.tar.tmp" "$job/packet.tar"
