"""All five seeds are sealed before HOLD scoring; no seed selection or ensemble."""
import argparse,json,os
from pathlib import Path
import numpy as np
import torch
import run_final_ablations as f
from evaluate_final_pass8_hold import TRUTH_HASH

def main(a):
    torch.set_num_threads(1);root=a.out/'frozen_basis_five_seed_v1';method=json.loads((root/'method_receipt.json').read_text())
    protocol=method['protocol'];items=[];teacher_hashes=[];predictor_hashes=[]
    for seed in protocol['seeds']:
        canonical=seed==protocol['canonical_seed'];folder=a.out/'frozen_initial_basis_probe_v1' if canonical else root/f's{seed}'
        seal=json.loads((folder/'seal.json').read_text());assert not seal['HOLD_outcome_access']
        expected=protocol['canonical_probe_method'] if canonical else method['method_hash'];assert seal['method_hash']==expected
        assert f.sha(folder/'predictions.npz')==seal['prediction_sha256']
        selected=seal['endpoints']['selected'] if canonical else seal
        assert f.sha(folder/'best.pt')==selected['checkpoint_sha256']
        history=json.loads((folder/'training.json').read_text());assert len(history['history'])==8
        chosen=selected['epoch'] if canonical else selected['selected_epoch']
        assert chosen==max(range(1,9),key=lambda ep:history['history'][ep-1]['scores']['tune_PD'])
        assert len(set(h['basis_sha256'] for h in history['history']))==1
        if not canonical:
            teacher_hashes.append(history['initial_teacher_hash']);predictor_hashes.append(history['initial']['initialization']['common_core_sha256'])
        items.append((seed,folder,seal,chosen,history,'selected_' if canonical else ''))
    canonical_teacher=torch.load(a.out/'upstream/128/latest.pt',map_location='cpu',weights_only=False)['teacher']
    teacher_hashes.append(f.j.state_hash(canonical_teacher.items()))
    canonical_initial=json.loads((a.out/'B128_S32/training.json').read_text())['initial']['initialization']['common_core_sha256']
    predictor_hashes.append(canonical_initial)
    assert len(set(teacher_hashes))==5 and len(set(predictor_hashes))==5
    for field in ['basis_sha256','family_sha256','control_family_sha256']:
        assert len(set(row[field] for _,_,_,_,h,_ in items for row in h['history']))==1
    truthpath=f.j.r.SOURCE/'truth/hold.npz';assert f.sha(truthpath)==TRUTH_HASH
    truth=f.j.c.load(truthpath);ht=torch.as_tensor(truth['historical']);tt=torch.as_tensor(f.j.c.load(f.j.r.SOURCE/'truth/tune.npz')['historical'])
    rows=[];vectors={}
    for seed,folder,seal,chosen,history,prefix in items:
        with np.load(folder/'predictions.npz') as z:
            np.testing.assert_array_equal(z['hold_perts'],np.asarray(truth['perts']).astype(str))
            hold=f.j.r.row_pd(torch.as_tensor(z[prefix+'hold']),ht).numpy();tune=f.j.r.row_pd(torch.as_tensor(z[prefix+'tune']),tt).numpy()
        assert abs(float(tune.mean())-history['history'][chosen-1]['scores']['tune_PD'])<3e-7
        rows.append(dict(seed=seed,selected_epoch=chosen,TUNE=float(tune.mean()),HOLD=float(hold.mean()),
                         reused=seed==protocol['canonical_seed'],checkpoint_sha256=(seal['endpoints']['selected'] if prefix else seal)['checkpoint_sha256']))
        vectors[f's{seed}_hold']=hold;vectors[f's{seed}_tune']=tune
    summary={}
    for split in ['TUNE','HOLD']:
        v=np.array([r[split] for r in rows]);sd=float(v.std(ddof=1));mean=float(v.mean())
        summary[split]=dict(mean=mean,sample_sd=sd,min=float(v.min()),max=float(v.max()),
                           mean_t95_across_seeds=[mean-2.7764451052*sd/np.sqrt(5),mean+2.7764451052*sd/np.sqrt(5)])
    result=dict(status='complete',rows=rows,summary=summary,method_hash=method['method_hash'],protocol=protocol,
                all_five_sealed_before_HOLD=True,distinct_new_teacher_and_predictor_initializations=True,
                identical_fixed_basis_all_seeds=True,additional_predictor_passes=32,run_id=os.environ['GITHUB_RUN_ID'],
                source_revision=os.environ['GITHUB_SHA'],interpretation='Five-seed robustness of a development-selected eight-pass recipe; shared deterministic preprocessing. No ensemble. HOLD has already been used for development.')
    f.fresh.write(root/'results.json',result);np.savez_compressed(root/'per_identity_scores.npz',**vectors)
    lines=['# Frozen 128/32: five-seed confirmation','','| Seed | TUNE-selected pass | TUNE | HOLD |','|---|---:|---:|---:|']
    for r in rows:lines.append(f"| {r['seed']} | {r['selected_epoch']} | {r['TUNE']:.6f} | {r['HOLD']:.6f} |")
    lines+=['','Summary:','',json.dumps(summary,indent=2),'',result['interpretation'],'','Canonical seed reused; four new teachers and predictors trained. Eight predictor passes per seed. All five predictions sealed before current HOLD scoring; no best-seed selection.']
    (root/'RESULTS.md').write_text('\n'.join(lines));print('FIVE_SEED_RESULTS',json.dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);main(p.parse_args())
