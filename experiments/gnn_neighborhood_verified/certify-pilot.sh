#!/bin/bash
# Consume only the independent controller's validated copies.
# Run from the isolated experiment worktree. Never push tensor data.
set -euo pipefail
umask 077
d=experiments/gnn_neighborhood_verified
job=inputs/gnn_fresh
seed=123464
branch=experiment/neighborhood-v2-verified
module=experiments.gnn_neighborhood_verified
ev=$d/evidence
check_branch(){
    test "$(git branch --show-current)" = "$branch"
    git diff --quiet HEAD -- '*.py' '*.lean'
    test "$(git remote get-url origin | sed 's/\.git$//')" = "https://github.com/pvd232/rico-rebuild"
}
publish(){
    check_branch
    local arm=$1
    shift
    git add -- "$@"
    if ! git diff --cached --quiet -- "$@"; then
        git commit -m "Record independent $arm evidence at seed $seed" -- "$@"
        git push origin "$branch"
    fi
}
# Match each observation to its successful run before committing.
receipt(){
    .venv/bin/python - "$1" "$2" "$3" "$seed" <<'PY'
import json,sys,yaml
from pathlib import Path
record,exp,arm,seed=sys.argv[1:]
r=json.loads(Path(record).read_text())
if r["arm"]!=arm or r["seed"]!=int(seed):raise ValueError("identity")
run,=Path(exp).glob("runs/*/"+r["run"])
if yaml.safe_load((run/"resolved.yaml").read_text())["status"]!="succeeded":raise ValueError("attempt")
refs=set()
for path in run.glob("attempts/1/measurements/*.jsonl"):
    for line in path.read_text().splitlines():
        p=json.loads(line)["producer"]
        obs=json.loads(p["evidence"])
        if p["run_id"]!=r["run"] or obs["observation"]["status"]!="certified":raise ValueError("producer")
        refs.add(obs["ref"]["digest"])
if refs!=({r["result"]} if "result" in r else set(r["results"].values())):raise ValueError("metric")
PY
}
check_branch
for arm in U A B C D; do
    echo "Waiting for $arm $(date -u)"
    if [[ "$arm" == U || "$arm" == A ]]; then
        while ! test -s "$ev/$arm.json"; do
            kill -0 "$1" || exit 6
            sleep 10
        done
    else
        while ! grep -Eq "^$arm collection status (0|8) " "$3"; do
            if ! kill -0 "$2" 2>/dev/null; then
                test -f "$job/pilot.log" && cat "$job/pilot.log"
                exit 9
            fi
            sleep 10
        done
        prefix=$job/fit_$arm/b_$seed
        base=$job/fit_U/b_$seed
        (cd "$d/lean"; lake env lean --run Trace.lean "$arm" "$OLDPWD/$base/steps.jsonl" "$OLDPWD/$prefix/steps.jsonl") >"$ev/$arm-trace.json"
        rc=0
        .venv/bin/python -Bu -m "$module.gate" "$arm" "$seed" >"$job/$arm.gate" || rc=$?
        [[ "$rc" == 0 || "$rc" == 8 ]] || exit 6
        tail -1 "$job/$arm.gate" >"$ev/$arm-gate.json"
        .venv/bin/python - "$ev/$arm-trace.json" "$ev/$arm-gate.json" <<'PY'
import json,sys
a,b=[json.load(open(f)) for f in sys.argv[1:]]
if a["arm"]!=b["arm"] or a["counts"]!=list(b["counts"].values()) or a["pause"]!=b["pause"]:raise ValueError("independent gate")
PY
        exp=experiments/gnn_gate_$(printf '%s' "$arm"|tr '[:upper:]' '[:lower:]')_$seed
        receipt "$ev/$arm-gate.json" "$exp" "$arm"
        publish "$arm gate" "$ev/$arm-trace.json" "$ev/$arm-gate.json" "$exp"
        if [[ $rc == 8 ]] || ! test -s "$prefix/receipt.sha"; then echo "Paused at $arm"; exit 8; fi
        cp "$prefix/receipt.sha" "$ev/$arm.sha"
        .venv/bin/python -Bu -m "$module.score" "$arm" "$seed" >"$job/$arm.score"
        tail -1 "$job/$arm.score" >"$ev/$arm.json"
    fi
    exp=experiments/gnn_verified_$(printf '%s' "$arm"|tr '[:upper:]' '[:lower:]')_$seed
    receipt "$ev/$arm.json" "$exp" "$arm"
    if test -f "$ev/$arm.sha"; then
        publish "$arm" "$ev/$arm.json" "$exp" "$ev/$arm.sha"
    else
        publish "$arm" "$ev/$arm.json" "$exp"
    fi
done
