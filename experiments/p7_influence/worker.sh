#!/usr/bin/env bash
# Run an isolated seed-dose cell once. Persist the checkpoint before returning evidence.
set -euo pipefail
umask 077
seed=$1
dose=$2
[[ $seed =~ ^12346[456]$ && $dose =~ ^(5|10|20)$ ]]
job=p7_$dose
if mkdir "$job" 2>/dev/null; then
  cat >"$job/run" <<'JOB'
set -euo pipefail
seed=$1
dose=$2
job=p7_$dose
root=$PWD
trap 'echo $? > "$root/$job/status"' EXIT
export G_ROOT="$root/g" G_COMMIT=$(cat g/rtx/revision) G_TEACHERS="$root/cache"
base=$G_ROOT
cd "$base"
source "$base/env.sh"
cd "$root"
python - "$seed" "$dose" "$job" <<'PY'
import json,sys,hashlib
from pathlib import Path
seed,dose,job=sys.argv[1:]
cfg=json.loads(Path("original.json").read_text())
assert cfg["seed"]==int(seed) and cfg["variant"]=="P7" and cfg["stop"]==16
driver=Path("src/g/rtx/seven.py").read_bytes()
assert hashlib.sha256(driver).hexdigest()==cfg['driver']
src=driver.decode()
anchor="        m=mil/'model.py'"
assert src.count(anchor)==1
src=src.replace(anchor,anchor+"""
        sub(m,'target: float = 0.05,','target: float = %s,')
        sub(mil/'decoder.py','0.25 * self.response_rms','1.0 * self.response_rms')
"""%(int(dose)/100))
start=src.index("for weights in (")
end=src.index(":\n",start)
src=src[:start]+"for weights in ([.12,.05,.01,.78,.02,.02],)"+src[end:]
compile(src,"seven.py","exec")
Path("g/rtx/seven.py").write_text(src)
cfg.update(parent_driver=cfg["driver"],driver=hashlib.sha256(src.encode()).hexdigest(),
           calibration_target=int(dose)/100,activity_rms_fraction=1.0)
Path(job,"trial.json").write_text(json.dumps(cfg))
PY
cd "$job"
ln -s ../g/env env
ln -s ../src/P74.npz process.npz
bash ../src/seven.sh "$seed"
cd ..
bash bundle.sh "$job" "$seed" vp-7abedf2190d7f262fa7880e6b27ab921 >"$job/packet.tmp"
mv "$job/packet.tmp" "$job/packet.tar"
JOB
  nohup bash "$job/run" "$seed" "$dose" >"$job/log" 2>&1 </dev/null &
  echo $! > "$job/pid"
fi
timeout 2400 bash -c 'until test -s "$1/status"; do sleep 5; done' _ "$job"
if [[ $(cat "$job/status") != 0 ]]; then
  tail -25 "$job/log" >&2
  exit 1
fi
tar cf - "$job/packet.tar" "$job/trial.json"
