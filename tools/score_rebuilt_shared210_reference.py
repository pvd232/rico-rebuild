"""Seal-check all ten models, then score and compare both fixed210 references."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
import torch
import run_final_ablations as f
import score_full_basis_sweep as base

def interval(delta):
    sample=np.random.default_rng(20261001).integers(0,len(delta),(5000,len(delta)))
    return np.quantile(delta[sample].mean(1),[.025,.975]).tolist()

def gate(delta,epoch,protocol):
    sample=np.random.default_rng(782191+epoch).integers(0,len(delta),(protocol['bootstrap_replicates'],len(delta)))
    lo,hi=np.quantile(delta[sample].mean(1),[.025,.975]);mean=float(delta.mean())
    return dict(pass_number=epoch,mean_delta=mean,paired95=[float(lo),float(hi)],
        significantly_behind=bool(mean<protocol['mean_paired_TUNE_deficit'] and hi<protocol['paired_bootstrap_upper95_below']))

def main(a):
    folder=a.out/'shared210_reference/B210_S64'
    method=json.loads((a.out/'method_receipt.json').read_text());plan=method['config']
    extra_method=json.loads((a.out/'shared210_reference/method_receipt.json').read_text())
    seal=json.loads((folder/'seal.json').read_text())
    assert extra_method['parent_method_hash']==method['method_hash']
    assert seal['method_hash']==extra_method['method_hash'] and not seal['HOLD_outcome_access']
    assert seal['trained_epochs']==32 and seal['status']=='complete'
    assert f.sha(folder/'sealed_predictions.npz')==seal['prediction_sha256']
    assert f.sha(folder/'best.pt')==seal['checkpoint_sha256']
    # The legacy scorer checks the original nine seals before opening any HOLD truth.
    base.main(a)
    result=json.loads((a.out/'results.json').read_text())
    with np.load(a.out/'per_identity_scores.npz') as z:scores={n:z[n].copy() for n in z.files}
    ht=torch.as_tensor(f.j.c.load(f.j.r.SOURCE/'truth/hold.npz')['historical'])
    tt=torch.as_tensor(f.j.c.load(f.j.r.SOURCE/'truth/tune.npz')['historical'])
    with np.load(folder/'sealed_predictions.npz') as z:
        np.testing.assert_array_equal(z['hold_perts'],scores['hold_perts'])
        h=f.j.r.row_pd(torch.as_tensor(z['hold']),ht).numpy();t=f.j.r.row_pd(torch.as_tensor(z['tune']),tt).numpy()
    assert abs(float(t.mean())-seal['selected_TUNE'])<3e-7
    hist=json.loads((folder/'training.json').read_text())
    row=dict(**seal,HOLD_PD=float(h.mean()),TUNE_PD=float(t.mean()),arm_label='fixed210/shared64',
        basis_learning_in_selected_checkpoint=False,
        TUNE_pass8=hist['history'][7]['scores']['tune_PD'],TUNE_pass16=hist['history'][15]['scores']['tune_PD'],
        last_TUNE=hist['history'][-1]['scores']['tune_PD'],
        predictor_training_seconds=sum(v['training_seconds'] for v in hist['history']),
        pass_total_seconds=sum(v['pass_seconds'] for v in hist['history']),stopping_gate=[])
    row['arm']='S210_S64';result['rows'].append(row);scores['S210_S64_hold']=h;scores['S210_S64_tune']=t
    reference_hist=json.loads((a.out/'B210_S64/training.json').read_text())
    for row in result['rows']:
        name=row['arm'];hp=scores[name+'_hold'];tp=scores[name+'_tune']
        for ref,label in [('B210_S64','free210'),('S210_S64','shared210')]:
            delta=hp-scores[ref+'_hold']
            row[label+'_HOLD_delta']=float(delta.mean());row[label+'_HOLD_paired95']=interval(delta)
            row[label+'_TUNE_delta']=float((tp-scores[ref+'_tune']).mean())
        hp_folder=folder if name=='S210_S64' else a.out/name
        history=json.loads((hp_folder/'training.json').read_text())['history']
        assert all(v['stream_sha256']==reference_hist['history'][i]['stream_sha256'] for i,v in enumerate(history))
        if row['K']!=210:
            checks=[]
            for epoch in range(4,row['trained_epochs']+1,4):
                current=np.load(hp_folder/f'epoch{epoch}.npz')['tune_pd'];reference=np.load(folder/f'epoch{epoch}.npz')['tune_pd']
                checks.append(gate(current-reference,epoch,plan['kill_rule']))
            row['retrospective_shared210_gates']=checks
            n=row['trained_epochs'];plateau=0
            for epoch in range(12,n+1,4):
                previous=max(v['scores']['tune_PD'] for v in history[:epoch-4]);recent=max(v['scores']['tune_PD'] for v in history[epoch-4:epoch])
                plateau=plateau+1 if recent-previous<.0005 else 0
            row['stop_valid_against_shared210']=bool(row['status']=='complete' or
                (n>=8 and len(checks)>=2 and all(v['significantly_behind'] for v in checks[-2:])) or (n>=16 and plateau>=2))
            assert row['stop_valid_against_shared210'],name
    result.update(shared210_method_hash=extra_method['method_hash'],all_ten_sealed_before_HOLD=True,
        original_pruning_reference='fixed210/free64',requested_reference='fixed210/shared64',
        batch_and_hiding_streams_match=True,run_id=os.environ.get('GITHUB_RUN_ID'),source_revision=os.environ.get('GITHUB_SHA'))
    np.savez_compressed(a.out/'per_identity_scores.npz',**scores);f.fresh.write(a.out/'results.json',result)
    lines=['# Full-basis dependency sweep: final ten-model comparison','',
        'All basis-dependent inputs were rebuilt from full-gene FIT residuals. Model selection and stopping used TUNE only; HOLD was opened after all ten prediction files were sealed. One seed: 123460.','',
        'The requested fixed210/shared64 reference uses V=Q C=B A, with B=Q R and A=R^-1 C. B and retrieval coefficients stay fixed; the activity coefficients C learn. The free-map reference retains its independently learned V.','',
        '| Model | Trained / selected pass | TUNE | HOLD | HOLD delta vs shared210 | Paired 95% interval | Stop |',
        '|---|---:|---:|---:|---:|---|---|']
    for r in result['rows']:
        label='fixed210/free64' if r['arm']=='B210_S64' else 'fixed210/shared64' if r['arm']=='S210_S64' else f"learned{r['K']}/shared{r['rank']}"
        r['arm_label']=label;ci=r['shared210_HOLD_paired95']
        lines.append(f"| {label} | {r['trained_epochs']} / {r['selected_epoch']} | {r['TUNE_PD']:.6f} | {r['HOLD_PD']:.6f} | {r['shared210_HOLD_delta']:+.6f} | [{ci[0]:+.6f}, {ci[1]:+.6f}] | {r['status']} |")
    lines+=['','## Matched training checkpoints','','| Model | TUNE at pass8 | TUNE at pass16 |','|---|---:|---:|']
    for r in result['rows']:
        p16='pruned earlier' if r['TUNE_pass16'] is None else f"{r['TUNE_pass16']:.6f}"
        lines.append(f"| {r['arm_label']} | {r['TUNE_pass8']:.6f} | {p16} |")
    warmup=[r['arm_label'] for r in result['rows'] if r['K']!=210 and not r['basis_learning_in_selected_checkpoint']]
    lines+=['','## Interpretation boundaries','',
        'This is alternating optimization: basis gradients update the predictor and donor coefficients within each pass; Family64, SVD frames, control predictors and teacher inputs are refit between passes. It is not differentiation through every upstream fitting operation.','',
        'Best checkpoints before basis learning: '+', '.join(warmup)+'. These support their compressed initialization, not an improvement caused by basis learning.','',
        'Original early-pruning comparisons used fixed210/free64. The exact composed fixed210/shared64 reference was added before HOLD access; retrospective checks confirm each stopped arm also satisfies the original plateau rule or the same deficit rule against this requested reference. The retrospective check does not alter selected checkpoints.','',
        'Confidence intervals bootstrap identities, not training seeds; they are not adjusted for multiple comparisons. HOLD is development evidence, not an untouched final test. This adaptive screen is not a uniform-budget final benchmark.','',
        'Rebuilt: both main and control Family64; control-distribution predictor; response64 cell projection, normalization, cell selection and reliability; teacher coefficient targets, anchors and keys; graph response seeds and fallback neighbors; donor coefficients. Preserved response-independent primitive evidence, process groups, control clusters and transport policy. Full details and hashes are in PROTOCOL.md, source_recipe.json and method receipts.','']
    f.fresh.write(a.out/'results.json',result);(a.out/'RESULTS.md').write_text('\n'.join(lines))
    print('SHARED210_FINAL_RESULTS',json.dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--authorized-hold-diagnostic',action='store_true');main(p.parse_args())
