#!/bin/bash
# Run after check-reuse.sh. All D rows here are test fixtures.
set -euo pipefail
j=inputs/gnn_observe
.venv/bin/python -B - <<'PY'
from pathlib import Path
import json
from experiments.gnn_neighborhood_verified.gate import replay
from experiments.gnn_neighborhood_verified.placement.neighbors import budget
folder=Path('inputs/gnn_observe')
rows=[json.loads(l) for l in (folder/'checkB.jsonl').read_text().splitlines()]
for row in rows[44:]:
    blocks={'W':dict(ref=1.,pre=1.,post=1.,ref_pre=-1.,ref_post=1.)}
    row['blocks']=blocks
    row['branches']={k:budget(blocks,k,.5,row["step"]) for k in ("pre","post")}
    w={k:h["weight"] for k,h in row["branches"].items()}
    assert w['pre']==w['post'] and w['pre']>0
    row['dose']={'W':dict(net=0.,reference=1.,gross=sum(w.values()))}
def store(name):
    (folder/name).write_text(''.join(json.dumps(r)+'\n' for r in rows))
r=replay(json.dumps(dict(arm="D",steps=rows)).encode())
assert r['counts']=={'pre':180,'post':0}
print('Synthetic D accepted 180 flagged pre steps with equal positive weights')
store('fixtureD.jsonl')
rows[56]['branches']['pre']['weight']=0
store('badD.jsonl')
PY
cd experiments/gnn_neighborhood_verified/lean
g="$OLDPWD/$j"
lake env lean --run Trace.lean D "$g/fit_U/b_123464/steps.jsonl" "$g/fixtureD.jsonl"
if lake env lean --run Trace.lean D "$g/fit_U/b_123464/steps.jsonl" "$g/badD.jsonl" >"$g/rejection.log" 2>&1;then
  exit 1
fi
grep -F 'coefficient changed at 57' "$g/rejection.log"
