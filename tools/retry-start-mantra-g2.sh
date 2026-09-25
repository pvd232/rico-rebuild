#!/usr/bin/env bash

# Retry starting mantra-g2 when Compute Engine capacity in us-west4-a is
# temporarily exhausted. The script exits as soon as the VM is RUNNING.

set -uo pipefail

PROJECT="${PROJECT:-mantra-477901}"
ZONE="${ZONE:-us-west4-a}"
INSTANCE="${INSTANCE:-mantra-g2}"

DURATION_MINUTES="${1:-60}"
BASE_INTERVAL_SECONDS="${2:-45}"

if ! [[ "$DURATION_MINUTES" =~ ^[1-9][0-9]*$ ]]; then
  printf 'Duration must be a positive whole number of minutes.\n' >&2
  exit 2
fi

if ! [[ "$BASE_INTERVAL_SECONDS" =~ ^[1-9][0-9]*$ ]]; then
  printf 'Interval must be a positive whole number of seconds.\n' >&2
  exit 2
fi

if ! command -v gcloud >/dev/null 2>&1; then
  printf 'gcloud is not installed or is not on PATH.\n' >&2
  exit 127
fi

deadline=$(( $(date +%s) + DURATION_MINUTES * 60 ))
attempt=0

log() {
  printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S %Z')" "$*"
}

seconds_remaining() {
  local remaining=$(( deadline - $(date +%s) ))
  if (( remaining < 0 )); then
    remaining=0
  fi
  printf '%s' "$remaining"
}

sleep_before_retry() {
  local remaining jitter delay
  remaining="$(seconds_remaining)"

  if (( remaining <= 0 )); then
    return
  fi

  # Avoid joining a fixed-frequency wave of clients retrying the same zone.
  jitter=$(( RANDOM % 21 - 10 ))
  delay=$(( BASE_INTERVAL_SECONDS + jitter ))
  if (( delay < 5 )); then
    delay=5
  fi
  if (( delay > remaining )); then
    delay="$remaining"
  fi

  log "Retrying in ${delay}s (${remaining}s remain)."
  sleep "$delay"
}

log "Watching ${PROJECT}/${ZONE}/${INSTANCE} for up to ${DURATION_MINUTES} minute(s)."

while (( $(date +%s) < deadline )); do
  describe_output="$(
    gcloud compute instances describe "$INSTANCE" \
      --project="$PROJECT" \
      --zone="$ZONE" \
      --format='value(status)' 2>&1
  )"
  describe_rc=$?

  if (( describe_rc != 0 )); then
    log "Could not read the VM state; stopping instead of retrying blindly."
    printf '%s\n' "$describe_output" >&2
    exit "$describe_rc"
  fi

  status="${describe_output//$'\r'/}"

  case "$status" in
    RUNNING)
      log "Success: ${INSTANCE} is RUNNING."
      exit 0
      ;;

    TERMINATED)
      attempt=$(( attempt + 1 ))
      log "Start attempt ${attempt}."

      start_output="$(
        gcloud compute instances start "$INSTANCE" \
          --project="$PROJECT" \
          --zone="$ZONE" \
          --quiet 2>&1
      )"
      start_rc=$?

      if (( start_rc == 0 )); then
        log "Start operation completed successfully."
        log "Success: ${INSTANCE} is RUNNING."
        exit 0
      fi

      if printf '%s' "$start_output" | grep -Eiq \
        'ZONE_RESOURCE_POOL_EXHAUSTED|RESOURCE_EXHAUSTED|does not have enough resources|resource[^[:space:]]* unavailable|STOCKOUT'; then
        log "The zone is still out of capacity."
      elif printf '%s' "$start_output" | grep -Eiq \
        'operation.*in progress|already.*being used|only a stopped virtual machine'; then
        log "The VM state changed while the start request was sent; checking it again."
      else
        log "Start failed for a reason other than temporary capacity; stopping."
        printf '%s\n' "$start_output" >&2
        exit "$start_rc"
      fi
      ;;

    PROVISIONING|STAGING|STOPPING|REPAIRING)
      log "VM state is ${status}; waiting for the current operation instead of sending another start request."
      ;;

    SUSPENDED|SUSPENDING)
      log "VM state is ${status}. A suspended VM must be resumed, not started; stopping."
      exit 3
      ;;

    *)
      log "Unexpected VM state '${status}'; stopping."
      exit 4
      ;;
  esac

  sleep_before_retry
done

log "No capacity became available within ${DURATION_MINUTES} minute(s); giving up."
exit 1
