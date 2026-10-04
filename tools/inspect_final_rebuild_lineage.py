"""Inventory raw rebuild inputs and recipes without loading response outcomes."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path('/home/machina/rico-controlstate-stopping-experiment')


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4<<20),b''):h.update(block)
    return h.hexdigest()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    folders=[ROOT/'direct_mil_crossfit/work_v1/raw',Path('/home/machina/rico-paper-direct-svd/inputs/programs'),
        Path('/home/machina/rico-paper-direct-svd/inputs/panels'),ROOT/'response_objective/36277943726/data',
        ROOT/'direct_mil_external_splits/36560927982-1/expanded',
        ROOT/'direct_mil_cell_augmentation/36628150383-1/teacher_cell_farthest192',
        ROOT/'direct_mil_cell_augmentation/36624919769-1/expanded',ROOT/'direct_mil_ag_relations/36642732215-1/assets',
        ROOT/'direct_mil_identity/sources_v1',ROOT/'regulatory_activity_pilot/20260930_process',
        ROOT/'direct_mil_regulatory_graph/36673106677-1/regulatory_assets']
    inventory={str(p):[dict(name=v.name,bytes=v.stat().st_size,directory=v.is_dir()) for v in sorted(p.iterdir())] if p.exists() else None for p in folders}
    recipes={}
    paths=[Path('/home/machina/rico-paper-direct-svd/inputs/programs')/n for n in ('control_program_bank.json','control_residuals.json')]
    paths += [ROOT/'response_objective/36277943726/data'/n for n in ('control_state.json','ctrl19.json','transport.json','splits.json','membership_contract.json')]
    paths += [ROOT/'direct_mil_cell_augmentation/36628150383-1/teacher_cell_farthest192/cell_contract.json',
              ROOT/'direct_mil_external_splits/36560927982-1/expanded/protocol.json',
              ROOT/'direct_mil_identity/sources_v1/source_receipts.json']
    # Metadata only. Score-bearing model results and all HOLD truth are excluded.
    excluded=('selected_tune_kl','mean_reconstruction_rmse','maximum_reconstruction_rmse')
    for p in paths:
        if not p.exists():recipes[str(p)]={'exists':False};continue
        data=json.loads(p.read_text())
        if isinstance(data,dict):data={k:v for k,v in data.items() if k not in excluded}
        recipes[str(p)]=dict(sha256=sha(p),metadata=data)
    raw={}
    import h5py
    for name in ('historical_atlas.h5ad','current_atlas.h5ad'):
        p=folders[0]/name
        if not p.exists():continue
        with h5py.File(p,'r') as h:
            x=h['X'];raw[name]=dict(bytes=p.stat().st_size,X_type=type(x).__name__,
                X_shape=list(x.shape) if hasattr(x,'shape') else list(x.attrs.get('shape',[])),
                layers=list(h.get('layers',{})),obs_columns=list(h['obs']),var_columns=list(h['var']),
                uns_keys=list(h.get('uns',{})))
    shapes={}
    for p in (ROOT/'direct_mil_identity/sources_v1/features.npz',ROOT/'direct_mil_external_splits/36560927982-1/expanded/inputs.npz'):
        with np.load(p,allow_pickle=True) as z:
            shapes[str(p)]={k:dict(shape=list(z[k].shape),dtype=str(z[k].dtype)) for k in z.files if k not in ('matched','memory')}
    result=dict(inventory=inventory,recipes=recipes,raw_atlas_schema=raw,input_shapes=shapes,response_outcomes_loaded=False)
    (a.out/'rebuild_lineage.json').write_text(json.dumps(result,indent=2,default=str)+'\n')
    print('FINAL_REBUILD_LINEAGE',json.dumps(dict(folders=len(folders),recipes=len(recipes),raw_atlas_schema=raw)),flush=True)


if __name__=='__main__':main()
