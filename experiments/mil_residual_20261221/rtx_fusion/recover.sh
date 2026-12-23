#!/bin/bash
set -euo pipefail
umask 077
worker(){ ssh -S /tmp/rtx3396944462 -o BatchMode=yes gpu "test \"\$(hostname -s)\" = vp-gpu-1797894737-80620763413118 && cd fusion/recovery && $1"; }
COPYFILE_DISABLE=1 tar cf - recover.py recovery-design.json | worker 'test ! -e job.pid && tar xf -'
shasum -a 256 recover.py recovery-design.json | worker 'set -eu; sha256sum -c -; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8; nohup ../env/bin/python -u recover.py >recover.log 2>&1 </dev/null & echo $! >job.pid; cat job.pid'
echo RECOVERY_SENT
