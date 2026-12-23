#!/bin/bash
set -euo pipefail
ssh_cmd=(ssh -S /tmp/rtx3396944462 -o BatchMode=yes gpu)
files=(run.sh fusion.py setup.sh apply.py design.json)
COPYFILE_DISABLE=1 tar cf - run.sh fusion.py design.json | "${ssh_cmd[@]}" 'set -eu; test "$(hostname -s)" = vp-gpu-1797894737-80620763413118; cd fusion; test ! -e fits.pid; tar xf -'
shasum -a 256 "${files[@]}" | "${ssh_cmd[@]}" 'set -eu; cd fusion; sha256sum -c -; grep -qx READY setup.log; nohup bash run.sh >fits.log 2>&1 </dev/null & echo $! >fits.pid; cat fits.pid'
echo FUSION_SENT
