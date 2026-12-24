#!/bin/bash
set -euo pipefail
ssh_cmd=(ssh -S /tmp/rtxJoint1221 -o BatchMode=yes gpu)
files=(run.sh joint.py build.py setup.sh apply.py design.json)
COPYFILE_DISABLE=1 tar cf - run.sh joint.py build.py apply.py design.json | "${ssh_cmd[@]}" 'set -eu; test "$(hostname -s)" = vp-gpu-1797897263-51301148701300; cd joint; test ! -e fits.pid; tar xf -'
shasum -a 256 "${files[@]}" | "${ssh_cmd[@]}" 'set -eu; cd joint; sha256sum -c -; grep -qx READY setup.log; nohup bash run.sh >fits.log 2>&1 </dev/null & echo $! >fits.pid; cat fits.pid'
echo JOINT_SENT
