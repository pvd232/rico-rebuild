"""Inspect exact basis dependencies and reusable source assets on the L4."""
import json, zipfile, os
from pathlib import Path
import numpy as np
ROOT=Path('/home/machina/rico-controlstate-stopping-experiment')
folders=['direct_mil_external_splits/36560927982-1/expanded','direct_mil_cell_augmentation/36624919769-1/expanded','direct_mil_cell_augmentation/36628150383-1/teacher_cell_farthest192','response_objective/36277943726/data','direct_mil_crossfit/work_v1/raw','direct_mil_final_ablations/20261001-v1/s123460','direct_mil_identity/sources_v1']
result={}
for rel in folders:
 p=ROOT/rel
 result[rel]=[dict(name=f.name,bytes=f.stat().st_size) for f in sorted(p.iterdir()) if f.is_file()] if p.exists() else None
npzs=['direct_mil_external_splits/36560927982-1/expanded/inputs.npz','direct_mil_cell_augmentation/36624919769-1/expanded/all_cells.npz','response_objective/36277943726/data/control_state.npz']
headers={}
for rel in npzs:
 p=ROOT/rel
 if not p.exists():continue
 row={}
 with zipfile.ZipFile(p) as z:
  for n in z.namelist():
   with z.open(n) as f:
    v=np.lib.format.read_magic(f)
    reader=np.lib.format.read_array_header_1_0 if v==(1,0) else np.lib.format.read_array_header_2_0
    shape,fortran,dtype=reader(f)
    row[n]=dict(shape=shape,dtype=str(dtype))
 headers[rel]=row
out=ROOT/'full_basis_dependency_sweep/20261001-v1';out.mkdir(parents=True,exist_ok=True)
receipt=dict(inventory=result,headers=headers,source_revision=os.environ['GITHUB_SHA'])
(out/'inventory.json').write_text(json.dumps(receipt,indent=2)+'\n')
print('FULL_BASIS_INVENTORY',json.dumps(receipt),flush=True)
