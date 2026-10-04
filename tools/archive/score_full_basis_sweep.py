"""Score only after all predeclared models have sealed predictions."""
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
    method=json.loads((a.out/'method_receipt.json').read_text());plan=method['config']
    expected=[f'B{k}_S{r}' for k,r in plan['pairs']]
    seals={name:json.loads((a.out/name/'seal.json').read_text()) for name in expected}
    for name,seal in seals.items():
        assert seal['method_hash']==method['method_hash'] and not seal['HOLD_outcome_access']
        assert f.sha(a.out/name/'sealed_predictions.npz')==seal['prediction_sha256']
        assert f.sha(a.out/name/'best.pt')==seal['checkpoint_sha256']
        assert seal['status'] in ('complete','pruned','plateau')
    assert seals['B210_S64']['trained_epochs']==32
    truth_path=f.j.r.SOURCE/'truth/hold.npz';assert f.sha(truth_path)==TRUTH_HASH
    truth=f.j.c.load(truth_path);target=torch.as_tensor(truth['historical'])
    tune_truth=f.j.c.load(f.j.r.SOURCE/'truth/tune.npz');tune_target=torch.as_tensor(tune_truth['historical'])
    scores={};rows=[]
    for name in expected:
        seal=seals[name];folder=a.out/name
        with np.load(folder/'sealed_predictions.npz') as z:
            np.testing.assert_array_equal(z['hold_perts'],np.asarray(truth['perts']).astype(str))
            h=f.j.r.row_pd(torch.as_tensor(z['hold']),target).numpy()
            t=f.j.r.row_pd(torch.as_tensor(z['tune']),tune_target).numpy()
        assert abs(float(t.mean())-seal['selected_TUNE'])<3e-7
        history=json.loads((folder/'training.json').read_text())
        scores[name+'_hold']=h;scores[name+'_tune']=t
        row=dict(**seal,HOLD_PD=float(h.mean()),TUNE_PD=float(t.mean()),
            basis_learning_in_selected_checkpoint=seal['K']!=210 and seal['selected_epoch']>plan['basis_warmup_passes'],
            TUNE_pass8=next(v['scores']['tune_PD'] for v in history['history'] if v['epoch']==8),
            TUNE_pass16=next((v['scores']['tune_PD'] for v in history['history'] if v['epoch']==16),None),
            last_TUNE=history['history'][-1]['scores']['tune_PD'],
            predictor_training_seconds=sum(v['training_seconds'] for v in history['history']),
            pass_total_seconds=sum(v['pass_seconds'] for v in history['history']),
            stopping_gate=history['gates'][-2:],
            old_report_HOLD_comparison='Development comparison only; new objective/upstream rebuild/budget.')
        if name!='B210_S64':
            delta=h-scores['B210_S64_hold'];sample=np.random.default_rng(20261001).integers(0,len(delta),(5000,len(delta)))
            row.update(HOLD_minus_baseline=float(delta.mean()),HOLD_paired95=np.quantile(delta[sample].mean(1),[.025,.975]).tolist(),
                HOLD_win_fraction=float((delta>0).mean()),TUNE_minus_baseline=float((t-scores['B210_S64_tune']).mean()))
        rows.append(row)
    np.savez_compressed(a.out/'per_identity_scores.npz',**scores,hold_perts=np.asarray(truth['perts']).astype(str))
    result=dict(status='complete',method_hash=method['method_hash'],rows=rows,
        selected_by='TUNE only',HOLD_is_development_evidence=True,one_seed_screen=True,
        rank_pairs_interpretation='Half and quarter of K_full; 32:(16,8),64:(32,16),128:(64,32),256:(128,64).',
        run_id=os.environ.get('GITHUB_RUN_ID'),source_revision=os.environ.get('GITHUB_SHA'))
    f.fresh.write(a.out/'results.json',result)
    lines=['# Full-basis dependency sweep','',
        'All basis-dependent inputs were rederived from full-gene FIT residuals. This is alternating training: the learned basis and predictor update within a pass; SVD/ridge features, control prediction and teacher inputs are refreshed between passes.','',
        'The baseline is freshly rebuilt fixed B210 with a free rank64 activity map, under the same gene-space objective. It is not a replay of the earlier eight-pass baseline. HOLD is development evidence; all selection and pruning used TUNE.','',
        '| Full / activity rank | Status | Trained / selected pass | TUNE | HOLD | HOLD Δ baseline |',
        '|---|---|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['K']} / {r['rank']} | {r['status']} | {r['trained_epochs']} / {r['selected_epoch']} | {r['TUNE_PD']:.6f} | {r['HOLD_PD']:.6f} | {r.get('HOLD_minus_baseline',0.):+.6f} |")
    lines+=['','Matched training budgets on TUNE:','',
        '| Full / activity rank | Pass8 | Pass16 |','|---|---:|---:|']
    for r in rows:
        p16='pruned earlier' if r['TUNE_pass16'] is None else f"{r['TUNE_pass16']:.6f}"
        lines.append(f"| {r['K']} / {r['rank']} | {r['TUNE_pass8']:.6f} | {p16} |")
    warmup=[r['arm'] for r in rows if r['K']!=210 and not r['basis_learning_in_selected_checkpoint']]
    if warmup:
        lines+=['','The best TUNE checkpoint preceded basis learning for: '+', '.join(warmup)+'. Their selected endpoint therefore supports the compressed initialization, not a benefit from learning the basis.']
    lines+=['','One canonical seed. Confidence intervals are paired identity bootstrap intervals and do not represent seed variability or multiple-comparison correction. Pruned arms received fewer passes; do not describe this table as a uniform-budget final benchmark.','',
        'The old response basis was used only for the reference model, replay validation, and one common scalar loss-weight calibration. New rank-specific expression coordinates came from full 5,000-gene residuals.','',
        'Rebuilt dependencies: main Family64; control Family64 and control-distribution predictor; response64 cell projection, normalization and farthest-cell selection; reliability; teacher coefficient head, targets, anchors and keys; graph observation values and Family64 fallback neighbors; dynamic donor coefficients.','',
        'Preserved response-independent inputs: raw biological priors, GenePT/PPI embeddings, typed edge topology, intervention-membership process grouping, control-state representation/clusters and matched-control transport policy. The control branch retains its existing primitive recipe, including its legacy GRN/PPI input; this experiment does not redesign that branch.','']
    (a.out/'RESULTS.md').write_text('\n'.join(lines))
    print('FULL_BASIS_RESULTS',json.dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--authorized-hold-diagnostic',action='store_true');main(p.parse_args())
