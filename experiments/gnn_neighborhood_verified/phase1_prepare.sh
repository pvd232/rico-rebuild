#!/usr/bin/env bash
# Provision one new worker per missing key. Keep its receipt for recovery.
set -euo pipefail
umask 077
key=$1
zone=$2
root="$HOME/Library/Application Support/RICO/phase1/c2cdf7cb808367a0159aa5887825f69e42d0c392"
expected=04cb643ecf77b0d1d9f1982144d9f9cc469377463d114bd9814021388add90aa
if [[ $key == x* ]]; then
  root="$HOME/Library/Application Support/RICO/phase2/$(git rev-parse HEAD)"
  expected=$(cat "$root/stage.sha")
fi
cd "$root"
jq -e --arg k "$key" 'has($k)' manifest.json >/dev/null
test ! -e "$key"
test ! -e "viper/$key.json"
test "$(shasum -a 256 stage.tgz | cut -d' ' -f1)" = "$expected"
mkdir -p viper
mkdir "viper/$key"
cd "viper/$key"
if [[ -n ${3:-} ]]; then
  cp "$3" worker.json
else
  vp gpu --bare --machine g4-standard-48 --spot --duration 1h --ssh --gcp jep-casanare-03 --json --zone "$zone" --nat "${VP_SWEEP_NAT:-ephemeral}" >worker.json
fi
vm=$(jq -er --arg z "$zone" 'select(.zone==$z and .machine=="g4-standard-48" and .project=="jep-casanare-03") | .name' worker.json)
id=$(jq -er .id worker.json)
[[ $vm =~ ^vp-gpu-[0-9]+-[0-9]+$ && $id =~ ^[0-9]+$ ]]
gcloud compute ssh "$vm" --configuration=work --project=jep-casanare-03 --zone="$zone" --tunnel-through-iap --quiet --ssh-flag=-T --command "
set -euo pipefail
umask 077
test \"\$(hostname -s)\" = $vm
test \"\$(id -un)\" = machina
free -h
df -h .
nvidia-smi -L | grep 'RTX PRO 6000'
test -z \"\$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)\"
if [[ -d gnn_retrieval && '$key' == x* ]]; then
  test -f gnn_retrieval/inputs.checked
  test \"\$(cat gnn_retrieval/rtx/revision)\" = c2cdf7cb808367a0159aa5887825f69e42d0c392
  cd gnn_retrieval
  mkdir upgrade
  tar xzf - -C upgrade
  cmp source.sha upgrade/source.sha
  mv rtx phase1-rtx
  mv upgrade/rtx rtx
  echo STAGED
  exit
fi
mkdir gnn_retrieval
cd gnn_retrieval
tar xzf -
export VM=$vm INSTANCE=$id ZONE=$zone
bash hydrate.sh" < "$root/stage.tgz" >hydrate.log 2>&1
grep -qx STAGED hydrate.log
echo "READY $vm $key"
