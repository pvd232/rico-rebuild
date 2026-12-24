#!/bin/bash
set -euo pipefail
j=inputs/gnn_observe
.venv/bin/python -B - <<'PY'
import hashlib,json
from pathlib import Path
from experiments.gnn_neighborhood_verified.placement.neighbors import budget
from experiments.gnn_neighborhood_verified.gate import replay
old=Path("inputs/gnn_fresh") if Path("inputs/gnn_fresh").exists() else Path("../rico-neighborhood-verified/inputs/gnn_fresh")
folder=Path("experiments/gnn_neighborhood_verified")
def rows(arm,receipt):
 path=old/f"fit_{arm}/b_123464/steps.jsonl"
 digest=hashlib.sha256(path.read_bytes()).hexdigest()
 assert digest==receipt
 return [json.loads(v) for v in path.read_text().splitlines()]
b=rows("B",next(v.split()[0] for v in (folder/"evidence/B.sha").read_text().splitlines() if v.endswith(" steps.jsonl")))
c=rows("C",json.loads((folder/"evidence/C-pilot.json").read_text())["source"])
for r in b[44:]:
 h=r['branches']['pre']
 new=budget(r['blocks'],'pre',1.0,r['step'])
 assert not h['veto'] and h['weight']==new['weight']==h['before']
 h['conflicts']=new['conflicts']
assert replay(json.dumps(dict(arm="B",steps=b)).encode())["counts"]=={"pre":0}
for row in c[56:70]:
 h=budget(row["blocks"],"post",1.,row["step"])
 assert h["weight"]==row["branches"]["post"]["before"]>0
assert sum(bool(budget(r["blocks"],"post",1.,r["step"])["conflicts"]) for r in c[56:70])==12
Path("inputs/gnn_observe/checkB.jsonl").write_text("".join(json.dumps(r)+"\n" for r in b))
b[57]['branches']['pre']['weight']=0
try:replay(json.dumps(dict(arm="B",steps=b)).encode())
except ValueError:pass
else:raise RuntimeError("accepted coefficient intervention")
print('PASS B scheduled weights 180/180, historic C conflicts reported 12/14 and weights unchanged 14/14, injected veto rejected')
PY
(cd experiments/gnn_neighborhood_verified/lean; lake env lean --run Trace.lean B "$OLDPWD/$j/fit_U/b_123464/steps.jsonl" "$OLDPWD/$j/checkB.jsonl")
