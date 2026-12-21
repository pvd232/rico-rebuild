#!/bin/bash
set -euo pipefail
umask 077
worker() { ssh -o BatchMode=yes -o ConnectTimeout=12 -S /tmp/rtx3396944462 gpu "test \"\$(hostname -s)\" = vp-gpu-1797894737-80620763413118 && cd fusion && $1"; }
mkdir -p results
worker 'cat drivers.tar' >drivers.tar
tar tf drivers.tar
for ((i=0;i<180;i++));do
  found=$(worker 'find results -name verified -print' || true)
  for file in $found;do
    [[ "$file" =~ ^results/(dual|gate)_12346[456]/verified$ ]] || exit 1
    test -e "$file" && continue
    folder=$(dirname "$file")
    work=$(mktemp -d "$PWD/results/.partial.XXXXXX")
    if worker "cd $folder && tar cf - verified metrics.tar object.json complete train.log predict.log" | tar xf - -C "$work"; then
     (cd "$work"; shasum -a 256 -c verified; grep -v 'fit.tar.zst' complete | shasum -a 256 -c -)
     mv "$work" "$folder"
     echo "COLLECTED $folder $(date -u)"
    fi
  done
  if [[ $(find results -name verified|wc -l) -eq 6 ]];then
    worker 'tar cf - fits.log secure.log setup.log' | tar xf -
    echo RECEIVED
    exit 0
  fi
  sleep 13
done
exit 2
