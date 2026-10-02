"""One-time, offline migration of the trusted prepared-input package to tensors.

This is NOT a VIPER stage or a training dependency. It is the sole compatibility
boundary allowed to unpickle the prior prepared objects. Run only on the existing
hash-verified package; all new runtime loads use weights_only=True.
"""
import argparse
import json
from pathlib import Path
import shutil
import numpy as np
import torch
from rico.domain.shared_program.inputs import EPISODE_FIELDS
from rico.domain.shared_program.serialization import file_sha256, save_tensor_file


def migrate(source, destination):
    manifest = json.loads((source/'manifest.json').read_text())
    for name in ('runtime','dependency','cell_pool','tune_truth'):
        path = source/manifest['files'][name].get('filename',{'runtime':'runtime.pt','dependency':'dependency.pt','cell_pool':'cell_pool.pt','tune_truth':'tune_truth.npz'}[name])
        if file_sha256(path) != manifest['files'][name]['sha256']:
            raise ValueError('Source hash mismatch: '+name)
    runtime = torch.load(source/'runtime.pt',map_location='cpu',weights_only=False)
    state = torch.load(source/'dependency.pt',map_location='cpu',weights_only=False)
    pool = torch.load(source/'cell_pool.pt',map_location='cpu',weights_only=False)
    env,z = runtime['environment'],runtime['z']
    if 'keys' in state or env[5] is not None or 'hold' in env[7]:
        raise ValueError('Source must contain untrained dependencies and no HOLD outcomes')
    destination.mkdir(parents=True,exist_ok=True)
    payload = dict(schema_version=2,data=dict(response_deltas=runtime['y'],fit_truth=env[7]['fit'],fit_loss_targets=env[3]['global_truth'],
        identity=z['identity'],split_rows={s:z['rows_'+s] for s in env[2]['perts']},
        perturbations={s:np.asarray(v).astype(str).tolist() for s,v in env[2]['perts'].items()},
        gene_ids=np.asarray(runtime['gene_ids']).astype(str).tolist(),
        episodes={name:getattr(env[4],name) for name in EPISODE_FIELDS},templates=runtime['all_templates'],
        mechanism_graph={k:(v.astype(str) if isinstance(v,np.ndarray) and v.dtype.kind=='O' else v) for k,v in env[1].items()},
        normalized_responses=runtime['normalized'],gene_mse_scale=runtime['mse_scale'],
        interaction_scalar=float(runtime['initializer_metadata']['interaction_scalar']),offsets=env[8]))
    save_tensor_file(destination/'response_data.pt',payload)
    save_tensor_file(destination/'dependency.pt',state)
    save_tensor_file(destination/'cell_pool.pt',dict(values=pool.values,offsets=pool.offsets,farthest=pool.farthest))
    for name in ('tune_truth.npz','hold_truth.npz'):
        shutil.copyfile(source/name,destination/name)
    files = {}
    for name,filename in [('response_data','response_data.pt'),('dependency','dependency.pt'),('cell_pool','cell_pool.pt'),('tune_truth','tune_truth.npz')]:
        files[name] = dict(filename=filename,sha256=file_sha256(destination/filename),bytes=(destination/filename).stat().st_size)
    result = dict(schema_version=2,scope=manifest['scope'],files=files,
        source_manifest_sha256=file_sha256(source/'manifest.json'),source_files=manifest['files'],
        trained_predictor_input=False,trained_teacher_input=False,HOLD_outcomes_in_training_inputs=False)
    (destination/'manifest.json').write_text(json.dumps(result,indent=2)+'\n')
    # Reject any custom objects that slipped through before this package is used.
    for name in ('response_data.pt','dependency.pt','cell_pool.pt'):
        torch.load(destination/name,map_location='cpu',weights_only=True)
    print(json.dumps(result,indent=2))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--destination',type=Path,required=True)
    a=p.parse_args()
    migrate(a.source,a.destination)

if __name__=='__main__':main()
