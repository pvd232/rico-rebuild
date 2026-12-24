#!/bin/bash
# Stage a matched arm on the already admitted VP L4, then supervise with launchd.
set -euo pipefail
arm=$1
[[ "$arm" == centered || "$arm" == frozen ]]
root="$HOME/Developer/rico-rebuild"
cd "$root"
export PATH="$HOME/google-cloud-sdk/bin:$HOME/.local/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin"
repair="$root/.viper/repair/p7_gate_ablation/$arm"
vm=$(jq -er .name "$repair/worker.json")
zone=$(jq -er .zone "$repair/worker.json")
instance=$(jq -er .id "$repair/worker.json")
boot=$(jq -er .boot "$repair/worker.json")
lease=$(jq -er .deadline "$repair/worker.json")
deadline=$((boot + 2700))
((deadline <= lease && lease <= 1798111153))
[[ $vm =~ ^vp-gpu-[0-9]+-[0-9]+$ && $zone =~ ^[a-z0-9-]+$ && $instance =~ ^[0-9]+$ ]]
digest=$(jq -er .driver "$repair/trial.json")
[[ $digest =~ ^[a-f0-9]{64}$ ]]
test "$(shasum -a 256 "$repair/selected_driver.py" | cut -d' ' -f1)" = "$digest"
rico="$HOME/Library/Application Support/RICO"
base="$rico/phase1/c2cdf7cb808367a0159aa5887825f69e42d0c392"
src="$rico/activity-1223/gated-retry"
COPYFILE_DISABLE=1 tar cf - -C "$base" stage.tgz -C "$src" src/P74.npz -C "$repair" selected_driver.py trial.json -C "$root/experiments/p7_benchmark" worker.sh |
gcloud compute ssh "$vm" --configuration=work --project=jep-casanare-03 --zone="$zone" --tunnel-through-iap --quiet --ssh-flag=-T --command "
set -euo pipefail; umask 077
test \"\$(hostname -s)\" = $vm
test \"\$(curl -fsS -H Metadata-Flavor:Google http://metadata.google.internal/computeMetadata/v1/instance/id)\" = $instance
test \"\$(id -un)\" = machina
nvidia-smi -L | grep 'NVIDIA L4'
test -z \"\$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)\"
mkdir p7-benchmark; cd p7-benchmark; tar xf -
echo '$digest  selected_driver.py' | sha256sum -c -
echo '04cb643ecf77b0d1d9f1982144d9f9cc469377463d114bd9814021388add90aa  stage.tgz' | sha256sum -c -
mkdir g; tar xzf stage.tgz -C g
export VM=$vm INSTANCE=$instance ZONE=$zone
nohup bash -c 'set -e; if (cd g; bash hydrate.sh >hydrate.log 2>&1); then exec bash worker.sh; else mkdir -p tune; echo 1 >tune/status; exit 1; fi' >tune.log 2>&1 </dev/null &
echo \$! >tune.pid
echo QUEUED
cat tune.pid"
"$root/.venv/bin/python" - "$arm" "$vm" "$zone" "$instance" "$deadline" <<'PY2'
import pathlib, plistlib, sys
root=pathlib.Path.cwd()
arm, vm, zone, instance, deadline=sys.argv[1:]
folder=root/".viper/repair/p7_gate_ablation"/arm
label="com.rico.p7-gate."+arm+"."+vm.split("-")[2]
(folder/"label").write_text(label)
job=dict(Label=label,ProgramArguments=[str(root/".venv/bin/python"),"-m","experiments.p7_gate_ablation.controller",arm,vm,zone,instance,deadline],WorkingDirectory=str(root),RunAtLoad=True,KeepAlive=False,StandardOutPath=str(folder/"controller.log"),StandardErrorPath=str(folder/"controller.log"),EnvironmentVariables={"HOME":str(pathlib.Path.home()),"PATH":f"{pathlib.Path.home()}/google-cloud-sdk/bin:{pathlib.Path.home()}/.local/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin","CLOUDSDK_ACTIVE_CONFIG_NAME":"work","PYTHONUNBUFFERED":"1"})
with (folder/"controller.plist").open("wb") as stream: plistlib.dump(job,stream)
PY2
plutil -lint "$repair/controller.plist"
/bin/launchctl bootstrap gui/$(id -u) "$repair/controller.plist"
/bin/launchctl print gui/$(id -u)/"$(cat "$repair/label")" | grep -E 'state =|pid =|last exit'
printf '%s %s %s %s hard_deadline=%s lease=%s\n' "$arm" "$vm" "$zone" "$instance" "$deadline" "$lease"
