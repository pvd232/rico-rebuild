"""Score all sealed continuation endpoints after training; no HOLD selection."""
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
    out=a.out/'anneal_continuation_v1';method=json.loads((out/'method_receipt.json').read_text());p=method['protocol']
    seals={}
    for k,rank in p['pairs']:
        base=f'B{k}_S{rank}';start=json.loads((out/(base+'_start16_seal.json')).read_text())
        assert not start['HOLD_outcome_access'] and start['method_hash']==method['method_hash']
        assert f.sha(out/(base+'_start16_predictions.npz'))==start['prediction_sha256']
        assert f.sha(a.out/base/'latest.pt')==start['source_checkpoint_sha256']
        for mode in p['modes']:
            name=base+'_'+mode;s=json.loads((out/name/'seal.json').read_text());seals[name]=s
            assert s['status']=='complete' and s['trained_through']==32 and not s['HOLD_outcome_access']
            assert s['method_hash']==method['method_hash'] and s['source_checkpoint_sha256']==start['source_checkpoint_sha256']
            assert f.sha(out/name/'sealed_predictions.npz')==s['prediction_sha256']
            for endpoint,checkpoint in [('late_selected','best_late.pt'),('final32','latest.pt')]:
                assert f.sha(out/name/checkpoint)==s['endpoints'][endpoint]['checkpoint_sha256']
        h=[json.loads((out/(base+'_'+m)/'training.json').read_text())['history'] for m in p['modes']]
        assert all(x['stream_sha256']==y['stream_sha256'] for x,y in zip(*h))
        assert len(h[0])==len(h[1])==32
        for row in h[1][16:]:
            assert row['basis_movement']['coordinate_relative_step']==0 and row['family_relative_change']==0 and row['control_family_relative_change']==0
    # All four mode/checkpoint sets were checked before this process opens outcomes.
    truth_path=f.j.r.SOURCE/'truth/hold.npz';assert f.sha(truth_path)==TRUTH_HASH
    truth=f.j.c.load(truth_path);hold_target=torch.as_tensor(truth['historical'])
    tune_target=torch.as_tensor(f.j.c.load(f.j.r.SOURCE/'truth/tune.npz')['historical'])
    scores={};start_rows=[];rows=[]
    sample=np.random.default_rng(20261001).integers(0,len(hold_target),(5000,len(hold_target)))
    def evaluate(path,prefix='',score_key=None):
        with np.load(path) as z:
            np.testing.assert_array_equal(z['hold_perts'],np.asarray(truth['perts']).astype(str))
            h=f.j.r.row_pd(torch.as_tensor(z[prefix+'hold']),hold_target).numpy()
            t=f.j.r.row_pd(torch.as_tensor(z[prefix+'tune']),tune_target).numpy()
        scores[score_key+'_hold']=h;scores[score_key+'_tune']=t
        return dict(HOLD=float(h.mean()),TUNE=float(t.mean()))
    def comparison(left,right):
        delta=scores[left+'_hold']-scores[right+'_hold']
        return dict(HOLD_delta=float(delta.mean()),HOLD_paired95=np.quantile(delta[sample].mean(1),[.025,.975]).tolist(),
            TUNE_delta=float((scores[left+'_tune']-scores[right+'_tune']).mean()))
    reference=evaluate(a.out/'shared210_reference/B210_S64/sealed_predictions.npz',score_key='shared210')
    for k,rank in p['pairs']:
        base=f'B{k}_S{rank}'
        parent=evaluate(a.out/base/'sealed_predictions.npz',score_key=base+'_parent_best')
        start=evaluate(out/(base+'_start16_predictions.npz'),score_key=base+'_start16')
        start_rows.append(dict(arm=base,parent_best_epoch=json.loads((a.out/base/'seal.json').read_text())['selected_epoch'],parent_best=parent,start16=start))
        for mode in p['modes']:
            name=base+'_'+mode;s=seals[name]
            history=json.loads((out/name/'training.json').read_text())['history'];tail=history[16:]
            result=dict(arm=name,K=k,rank=rank,mode=mode,source_checkpoint_sha256=s['source_checkpoint_sha256'],endpoints={},
                predictor_training_seconds=sum(v['training_seconds'] for v in tail),
                pass_seconds=sum(v['pass_seconds'] for v in tail),final_diagnostics=tail[-1],
                last4_mean_subspace_step=float(np.mean([v['basis_movement']['subspace_rms_sine'] for v in tail[-4:]])),
                last4_mean_TUNE=float(np.mean([v['scores']['tune_PD'] for v in tail[-4:]])))
            for endpoint,seal in s['endpoints'].items():
                key=name+'_'+endpoint;metrics=evaluate(out/name/'sealed_predictions.npz',endpoint+'_',key)
                assert abs(metrics['TUNE']-seal['TUNE'])<3e-7
                result['endpoints'][endpoint]=dict(seal,**metrics,vs_start16=comparison(key,base+'_start16'),
                    vs_parent_best=comparison(key,base+'_parent_best'),vs_shared210=comparison(key,'shared210'))
            rows.append(result)
    contrasts=[]
    for k,rank in p['pairs']:
        base=f'B{k}_S{rank}'
        for endpoint in ('final32','late_selected'):
            contrasts.append(dict(pair=base,endpoint=endpoint,**comparison(base+'_annealed_'+endpoint,base+'_frozen_'+endpoint)))
    result=dict(status='complete',method_hash=method['method_hash'],protocol=p,rows=rows,start_rows=start_rows,
        shared210_reference=reference,annealed_minus_frozen=contrasts,all_predictions_sealed_before_scoring=True,
        matching_batch_and_hiding_streams=True,frozen_basis_and_families_unchanged=True,
        additional_predictor_passes=64,HOLD_is_development_evidence=True,
        source_revision=os.environ.get('GITHUB_SHA'),run_id=os.environ.get('GITHUB_RUN_ID'))
    np.savez_compressed(out/'per_identity_scores.npz',**scores,hold_perts=np.asarray(truth['perts']).astype(str))
    f.fresh.write(out/'results.json',result)
    lines=['# Basis annealing and frozen-basis continuations','',
        'Four matched forks from the original pass16 checkpoints. Each ran16 additional full-FIT passes. Annealed basis LR decreased from1e-5 to1e-6; frozen controls retained the identical starting basis. Both used the original phase3 predictor schedule and teacher adaptation.','',
        '| Configuration | Pass16 TUNE | Best late pass | Best late TUNE | Best late HOLD | Pass32 TUNE | Pass32 HOLD | Overall selected pass |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    starts={r['arm']:r['start16'] for r in start_rows}
    for r in rows:
        late=r['endpoints']['late_selected'];end=r['endpoints']['final32'];overall=r['endpoints']['overall_selected']
        initial_tune=starts['B'+str(r['K'])+'_S'+str(r['rank'])]['TUNE']
        lines.append(f"| {r['K']}/{r['rank']} {r['mode']} | {initial_tune:.6f} | {late['epoch']} | {late['TUNE']:.6f} | {late['HOLD']:.6f} | {end['TUNE']:.6f} | {end['HOLD']:.6f} | {overall['epoch']} |")
    lines+=['','| Matched comparison: annealed minus frozen | Endpoint | TUNE delta | HOLD delta | HOLD paired95% |','|---|---|---:|---:|---|']
    for r in contrasts:
        ci=r['HOLD_paired95'];lines.append(f"| {r['pair']} | {r['endpoint']} | {r['TUNE_delta']:+.6f} | {r['HOLD_delta']:+.6f} | [{ci[0]:+.6f}, {ci[1]:+.6f}] |")
    lines+=['','| Configuration | Final basis LR | Pass32 subspace step (RMS sine) | Pass16-to32 max principal angle | Projected gradient RMS at32 |','|---|---:|---:|---:|---:|']
    for r in rows:
        d=r['final_diagnostics'];gradient='frozen' if d['projected_gradient_rms'] is None else f"{d['projected_gradient_rms']:.6g}"
        lines.append(f"| {r['K']}/{r['rank']} {r['mode']} | {d['basis_lr']:.2g} | {d['basis_movement']['subspace_rms_sine']:.6g} | {d['movement_from_pass16']['max_principal_angle_deg']:.6g} degrees | {gradient} |")
    lines+=['','Select checkpoints by TUNE only. Best late includes the common pass16 start; overall selection also retains the earlier best checkpoint when continuation fails to exceed it. HOLD is a previously used development set; all current endpoints were sealed before scoring. Paired intervals bootstrap identities5000 times and do not measure seed variability or correct for multiple comparisons.','',
        'The frozen control isolates further basis changes after pass16. Both forks already contain12 passes of earlier basis learning. This does not isolate learning versus SVD initialization during the earlier prefix. Feature/teacher fitting remains alternating; there is no gradient through every upstream refit. Smaller steps under a reduced learning rate alone do not prove convergence; projected gradients, training loss and validation trajectories must be considered together.','']
    (out/'RESULTS.md').write_text('\n'.join(lines));print('ANNEAL_RESULTS',json.dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--authorized-hold-diagnostic',action='store_true');main(p.parse_args())
