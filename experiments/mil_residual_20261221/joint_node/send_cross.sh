#!/bin/bash
set -euo pipefail
ssh_cmd=(ssh -S /tmp/rtxJoint1221 -o BatchMode=yes gpu)
files=(cross.sh crossover.py cross_score.py cross.json)
COPYFILE_DISABLE=1 tar cf - "${files[@]}" | "${ssh_cmd[@]}" 'set -eu; test "$(hostname -s)" = vp-gpu-1797897263-51301148701300; cd joint; test ! -e cross.pid; tar xf -'
shasum -a 256 "${files[@]}" | "${ssh_cmd[@]}" 'set -eu; cd joint; sha256sum -c -; grep -qx READY setup.log; nohup bash cross.sh >cross.log 2>&1 </dev/null & echo $! >cross.pid; cat cross.pid'
echo CROSS_SENT
