"""Exact incumbent replay using its recorded producer, not a new precision policy.

The first campaign halted before training because it loaded the old adapter with
highest-precision inference instead of the recorded fast-CUDA loader. This module
reuses the complete historical tensor/model loaders; equality remains mandatory.
"""
import json
from pathlib import Path
import numpy as np
import torch
from rico.experiments import asymmetric_family64_oof as base
from rico.experiments import asymmetric_ppi_soft_bias as prior
from rico.experiments import graph_augmented_grouped_ridge as recorded
from rico.experiments import regulatory_upgrade_data as data_module


def replay(out:Path,seed:int):
    folder=out/f'baseline_{seed}';folder.mkdir(parents=True,exist_ok=True)
    data=base.load_inputs();hold=prior.load_hold_inputs(data)
    parent=data_module.PARENT/str(seed)
    r=json.loads((parent/'historical.json').read_text())
    d=recorded.make_tensors(data,hold,data_module.PARENT/'historical_family64.npz')
    model=recorded.load_model(r)
    with torch.no_grad():
        tp=prior.predict(model,d,'tune',r['policy'],0.,False).cpu().numpy()
        hp=prior.predict(model,d,'hold',r['policy'],0.,False).cpu().numpy()
    with np.load(parent/'historical_prediction.npz') as z:
        np.testing.assert_array_equal(hp,z['prediction'])
    truth=prior.truth_hold(data,hold)
    tune=prior.corr64(tp,data['truth']);scores=prior.corr64(hp,truth)
    with np.load(parent/'historical_tune.npz') as z:
        np.testing.assert_allclose(tune,z['scores'],rtol=0,atol=5e-7)
    result={'name':'historical','seed':seed,
        'tune':{'pearson_delta':float(tune.mean())},'hold':{'pearson_delta':float(scores.mean())},
        'exact_parent_prediction_replay':True,'parent_checkpoint_sha256':base.sha(Path(r['checkpoint_path'])),
        'parent_prediction_sha256':base.sha(parent/'historical_prediction.npz'),
        'loader':'graph_augmented_grouped_ridge.make_tensors + recorded load_model(fast_cuda=True)',
        'tf32_actual':torch.backends.cuda.matmul.allow_tf32,'matmul_precision':torch.get_float32_matmul_precision(),
        'replay_code_sha256':base.sha(Path(__file__)),'accepted_model_modified':False}
    base.save_json(folder/'result.json',result);base.log('UPGRADE_BASELINE',result)
    del model,d;torch.cuda.empty_cache()
    return result
