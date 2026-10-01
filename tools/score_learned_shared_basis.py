"""Authorized development scoring after the matched K64 pair and TUNE gate seal."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
import torch
import run_final_ablations as f
from evaluate_final_pass8_hold import TRUTH_HASH


def main(a):
    assert a.authorized_hold_diagnostic
    torch.set_num_threads(1)
    root=a.out/'rank64_basis_tests/learned_k64'
    seal=json.loads((root/'prediction_seal.json').read_text())
    gate=json.loads((root/'TUNE_gate.json').read_text())
    assert seal['status']=='complete' and len(seal['rows'])==2 and seal['TUNE_gate']==gate
    assert not gate['HOLD_outcome_access']
    truth_path=f.j.r.SOURCE/'truth/hold.npz'
    assert f.sha(truth_path)==TRUTH_HASH
    truth=f.j.c.load(truth_path);target=torch.as_tensor(truth['historical'])
    tune_truth=f.j.c.load(f.j.r.SOURCE/'truth/tune.npz')
    rows=[];arrays={}
    for row in seal['rows']:
        folder=root/f's{row["seed"]}'/row['arm']
        assert f.sha(folder/'latest.pt')==row['checkpoint_sha256']
        assert f.sha(folder/'hold_predictions.npz')==row['prediction_sha256']
        with np.load(folder/'hold_predictions.npz') as p:
            np.testing.assert_array_equal(p['perts'],np.asarray(truth['perts']).astype(str))
            pd=f.j.r.row_pd(torch.as_tensor(p['prediction']),target).numpy()
        with np.load(folder/'epoch8.npz') as p:
            check=f.j.r.row_pd(torch.as_tensor(p['tune_prediction']),torch.as_tensor(tune_truth['historical'])).numpy()
            np.testing.assert_allclose(check,p['tune_pd'],rtol=0,atol=3e-7)
            arrays[row['arm']+'_tune']=p['tune_pd'].copy()
        arrays[row['arm']+'_hold']=pd
        rows.append(dict(**row,hold_PD=float(pd.mean())))
    delta=arrays['K64_learned_hold']-arrays['K64_fixed_hold']
    sample=np.random.default_rng(20261001).integers(0,len(delta),size=(5000,len(delta)))
    np.savez_compressed(root/'per_identity_scores.npz',**arrays,hold_perts=np.asarray(truth['perts']).astype(str))
    result=dict(status='complete',rows=rows,TUNE_gate=gate,
        learned_minus_fixed_hold=float(delta.mean()),
        hold_paired_identity_95CI=np.quantile(delta[sample].mean(1),[.025,.975]).tolist(),
        interval_scope='Single-seed paired identity bootstrap;5000 draws;seed20261001;development HOLD.',
        new_training_updates=224,worker_seconds=seal['worker_seconds'],environment_loads=1,
        method_hash=seal['method_hash'],source_revision=seal['source_revision'],run_id=os.environ.get('GITHUB_RUN_ID'),
        per_identity_sha256=f.sha(root/'per_identity_scores.npz'),HOLD_outcome_access=True)
    f.fresh.write(root/'results.json',result)
    print('LEARNED_BASIS_RESULTS',json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    p.add_argument('--authorized-hold-diagnostic',action='store_true');main(p.parse_args())
