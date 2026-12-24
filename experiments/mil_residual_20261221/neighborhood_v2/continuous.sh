#!/bin/bash
set -euo pipefail
umask 077
exec 8>continuous.lock
flock -n 8
test -z "${PYTHONOPTIMIZE:-}"
test "$(curl -fsS -H Metadata-Flavor:Google http://metadata.google.internal/computeMetadata/v1/instance/id)" = "$1"
grep -qx READY_C bootstrap.log
sha256sum -c continuous.sha
env/bin/python -m placement.continuous
export V2_BUDGET=continuous
bash paired.sh C 123464
sha256sum -c continuous.sha
bash preserve.sh "$1" fit_C/b_123464
echo VERIFIED_C
