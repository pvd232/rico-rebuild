#!/usr/bin/env bash
# Hydrate the frozen G runtime plus the six-field graph and verified P7 trainer.
set -euo pipefail
umask 077
seed=$1
[[ $seed =~ ^12346[456]$ ]]
rico="$HOME/Library/Application Support/RICO"
src="$rico/activity-1223/gated-retry"
base="$rico/phase1/c2cdf7cb808367a0159aa5887825f69e42d0c392"
cd "$rico/p7-influence/$seed"
vm=$(jq -er 'select(.machine=="g2-standard-4" and .project=="jep-casanare-03")|.name' worker.json)
zone=$(jq -er .zone worker.json)
id=$(jq -er .id worker.json)
[[ $vm =~ ^vp-gpu-[0-9]+-[0-9]+$ && $id =~ ^[0-9]+$ && $zone =~ ^[a-z0-9-]+$ ]]
check(){ test "$(shasum -a 256 "$1" | cut -d' ' -f1)" = "$2"; }
check "$base/stage.tgz" 04cb643ecf77b0d1d9f1982144d9f9cc469377463d114bd9814021388add90aa
check "$src/src/g/rtx/seven.py" 5ba6e9d9c40b9fe8c6ce7eeb7845cdc7df70fd952b35dce4926684e03bc6725c
check "$src/src/P74.npz" 14028f23578705c9058b37381c24b96993e2df25902d628ce467946dec7de3d3
check "$src/src/seven.sh" b85024bed0ce1392933c6d1c2d5fe1a7d412ae4957b7a7fb7e930d045fa80964
check "$src/bundle.sh" 69e53bf4a2ce69dbc2ccffcc16ed5c9afd0a0dfe27b5e33dcfd5675c9e50d632
cp "$src/scores/P7${seed: -1}/trial.json" original.json
COPYFILE_DISABLE=1 tar cf - -C "$base" stage.tgz -C "$src" bundle.sh src/g/rtx/seven.py src/P74.npz src/seven.sh -C "$PWD" original.json |
gcloud compute ssh "$vm" --configuration=work --project=jep-casanare-03 --zone="$zone" --tunnel-through-iap --quiet --ssh-flag=-T --command "
set -euo pipefail
umask 077
test \"\$(hostname -s)\" = $vm
test \"\$(id -un)\" = machina
nvidia-smi -L | grep 'NVIDIA L4'
test -z \"\$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)\"
free -h
df -h .
mkdir influence
cd influence
tar xf -
mkdir g
cd g
tar xzf ../stage.tgz
export VM=$vm INSTANCE=$id ZONE=$zone
bash hydrate.sh
head -3 setup.log
cp ../src/g/rtx/seven.py rtx/seven.py
(cd rtx && sha256sum -c bundle.sha --quiet)
echo READY" >setup.log 2>&1
tail -6 setup.log
