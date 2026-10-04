"""Directional learned-versus-frozen initial basis comparison, after sealing."""
import argparse,json,os
from pathlib import Path
import numpy as np
import torch
import run_final_ablations as f
from evaluate_final_pass8_hold import TRUTH_HASH

def main(a):
    torch.set_num_threads(1);out=a.out/'frozen_initial_basis_probe_v1';ref=a.out/'B128_S32'
    seal=json.loads((out/'seal.json').read_text());old=json.loads((ref/'seal.json').read_text())
    assert not seal['HOLD_outcome_access'] and not old['HOLD_outcome_access']
    assert f.sha(out/'predictions.npz')==seal['prediction_sha256'] and f.sha(ref/'sealed_predictions.npz')==old['prediction_sha256']
    for label,path in [('selected','best.pt'),('pass5','pass5.pt'),('pass8','pass8.pt')]:assert f.sha(out/path)==seal['endpoints'][label]['checkpoint_sha256']
    hist=json.loads((out/'training.json').read_text())['history'];rh=json.loads((ref/'training.json').read_text())['history'][:8]
    assert len(hist)==8 and max(range(8),key=lambda i:rh[i]['scores']['tune_PD'])+1==old['selected_epoch']==5
    path=f.j.r.SOURCE/'truth/hold.npz';assert f.sha(path)==TRUTH_HASH
    truth=f.j.c.load(path);ht=torch.as_tensor(truth['historical']);tt=torch.as_tensor(f.j.c.load(f.j.r.SOURCE/'truth/tune.npz')['historical'])
    scores={};rows=[]
    def evaluate(path,prefix,label,epoch):
        with np.load(path) as z:
            np.testing.assert_array_equal(z['hold_perts'],np.asarray(truth['perts']).astype(str))
            h=f.j.r.row_pd(torch.as_tensor(z[prefix+'hold']),ht).numpy();t=f.j.r.row_pd(torch.as_tensor(z[prefix+'tune']),tt).numpy()
        scores[label+'_hold']=h;scores[label+'_tune']=t
        row=dict(arm=label,epoch=epoch,TUNE=float(t.mean()),HOLD=float(h.mean()));rows.append(row);return row
    evaluate(ref/'sealed_predictions.npz','','learned_selected',5)
    for label,ep in seal['endpoints'].items():
        row=evaluate(out/'predictions.npz',label+'_','frozen_'+label,ep['epoch']);assert abs(row['TUNE']-ep['TUNE'])<3e-7
    def comparison(left,right,split):
        delta=scores[left+'_'+split]-scores[right+'_'+split];rng=np.random.default_rng(20261002)
        ci=np.quantile(delta[rng.integers(0,len(delta),(2000,len(delta)))].mean(1),[.025,.975])
        return dict(mean=float(delta.mean()),paired95=ci.tolist())
    contrasts={name:{s:comparison('learned_selected','frozen_'+name,s) for s in ['tune','hold']} for name in ['selected','pass5']}
    trajectory=[]
    for epoch in range(1,9):
        l=np.load(ref/f'epoch{epoch}.npz')['tune_pd'];r=np.load(out/f'epoch{epoch}.npz')['tune_pd']
        trajectory.append(dict(epoch=epoch,learned_TUNE=float(l.mean()),frozen_TUNE=float(r.mean()),learned_minus_frozen=float((l-r).mean())))
    result=dict(rows=rows,learned_minus_frozen=contrasts,TUNE_trajectory=trajectory,seed=123460,additional_passes=8,
        all_predictions_sealed_before_HOLD=True,first_four_passes_matched=True,method_hash=seal['method_hash'],
        pass_seconds=sum(x['pass_seconds'] for x in hist),run_id=os.environ['GITHUB_RUN_ID'],source_revision=os.environ['GITHUB_SHA'],
        interpretation_scope='One-seed directional eight-pass comparison. Learning includes required dependency refreshes. HOLD is development evidence.')
    f.fresh.write(out/'results.json',result);np.savez_compressed(out/'per_identity_scores.npz',**scores)
    lines=['# Frozen-initial-basis probe: 128/32','', '| Model / endpoint | Pass | TUNE | HOLD |','|---|---:|---:|---:|']
    for r in rows:lines.append(f"| {r['arm']} | {r['epoch']} | {r['TUNE']:.6f} | {r['HOLD']:.6f} |")
    lines+=['','Learned minus frozen:','',json.dumps(contrasts,indent=2),'','TUNE trajectory:','',json.dumps(trajectory,indent=2),'',result['interpretation_scope']]
    (out/'RESULTS.md').write_text('\n'.join(lines));print('FROZEN_INITIAL_RESULTS',json.dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);main(p.parse_args())
