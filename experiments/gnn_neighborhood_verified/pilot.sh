#!/bin/bash
# Attach to the running U and A fit. Keep each conditional comparison on one worker.
set -euo pipefail
umask 077
[[ $1 =~ ^[0-9]+$ ]]
deadline=$1
seed=123464
exec 9>pilot.lock
flock -n 9
test -s R.done
test -s continued.pid
sha256sum -c arms.sha >pilot_source.log
until test -s U.done; do
    kill -0 "$(cat continued.pid)" || { tail -20 U_123464.log; exit 7; }
    sleep 5
done
(cd fit_U/b_$seed; sha256sum -c receipt.sha >/dev/null)
env/bin/python -m placement.monitor U "$seed" 16
# Leave time for the controller to retrieve checkpoint files before VM expiry.
for arm in B C D; do
  remaining=$((deadline-$(date +%s)))
  required=1110
  if [[ $arm == B ]]; then required=780; fi
  if (( remaining < required )); then
      echo "Lease margin reached before $arm"
      exit 9
  fi
  sha256sum -c arms.sha >/dev/null
  echo "Starting $arm $(date -u)"
  bash paired.sh "$arm" "$seed" || { rc=$?; echo "Paused at $arm with code $rc"; exit "$rc"; }
  (cd "fit_$arm/b_$seed"; sha256sum -c receipt.sha >/dev/null)
  echo "Completed $arm $(date -u)"
done
echo "Pilot training complete"
