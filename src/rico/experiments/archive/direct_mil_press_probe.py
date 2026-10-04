"""Matched student experiment changing only FIT query Family64 to fixed-design PRESS."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from rico.domain.archive.direct_mil import DirectMILStudent
from rico.eval.metrics import pearson_delta, pearson_rows
from rico.experiments.archive import direct_mil_1500_clean_recovery as base
from rico.experiments.archive.clean_mil_behavior_distill import _ridge_predict
from rico.experiments.archive.direct_mil_text_probe import paired_bootstrap, require_close
from rico.experiments.archive.direct_mil_family_press import build_press

CACHE = base.EXP / 'targeted_architecture_audit/36146908076-1'
SOURCE = base.EXP / 'direct_mil_1500_clean_recovery'
SPLITS = ('fit', 'tune', 'hold')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(); out=a.out; out.mkdir(parents=True,exist_ok=False)
    device=torch.device('cuda'); base.seed_all(base.SEED)
    stack=SOURCE/'stack'
    frozen=json.loads(Path('configs/frozen_direct_mil_1500_clean_2026-09-25.json').read_text())
    for filename,key in [('response_target_bundle.npz','response_bundle_sha256'),('ctrl19_holdout.npz','ctrl19_sha256'),('family64.npz','family64_sha256')]:
        if base.sha(stack/filename)!=frozen['stack'][key]: raise RuntimeError('Frozen hash changed: '+filename)
    with np.load(CACHE/'features.npz',allow_pickle=False) as z:
        features={s:np.asarray(z['input_'+s],np.float32) for s in SPLITS}
        perts={s:z['perts_'+s].astype(str) for s in SPLITS}
    with np.load(stack/'response_target_bundle.npz',allow_pickle=False) as z:
        coeff=np.asarray(z['coefficient_targets_fit'],np.float32)
        decoder=np.asarray(z['response_decoder'],np.float32)
        shift_fit=np.asarray(z['gene_shift_fit'],np.float32)
        for s in SPLITS: np.testing.assert_array_equal(z['perts_'+s].astype(str),perts[s])
    loader=json.loads((CACHE/'loader_diagnostics.json').read_text())
    penalty=float(loader['shift_selection']['selected']['penalty'])
    shifts={}
    with np.load(stack/'ctrl19_holdout.npz',allow_pickle=False) as z:
        cf=np.asarray(z['ctrl19_fit'],np.float32); cd=np.asarray(z['cluster_decoder'],np.float32)
        for s in ('tune','hold'):
            shifts[s]=_ridge_predict(cf,shift_fit,np.asarray(z['cluster_probability_'+s],np.float32)@cd,penalty)
    scoring=base.BASE_ROOT/'global_control_scoring_truth.npz'
    with np.load(scoring,allow_pickle=False) as z:
        truth_tune=np.asarray(z['global_delta_tune'],np.float32)
        np.testing.assert_array_equal(z['perts_tune'].astype(str),perts['tune'])
    press_fit, diagnostic = build_press(out/'press', cache=CACHE, source=SOURCE)
    np.testing.assert_equal(press_fit.shape,features['fit'][:,:64].shape)
    family={s:torch.as_tensor(features[s][:,:64],device=device) for s in SPLITS}
    keys=F.normalize(torch.as_tensor(np.load(CACHE/'teacher_keys.npy',allow_pickle=False),device=device),dim=1)
    memory=torch.as_tensor(coeff,device=device)
    kfam=F.normalize(family['fit'],dim=1)
    results={}; predictions={}
    for arm in ('baseline','press_query'):
        feat={s:features[s].copy() for s in SPLITS}
        if arm=='press_query': feat['fit'][:,:64]=press_fit
        x={s:torch.as_tensor(feat[s],device=device) for s in SPLITS}
        base.seed_all(base.SEED+23); model=DirectMILStudent(176).to(device)
        opt=torch.optim.AdamW(model.parameters(),lr=base.LR,weight_decay=base.WD,fused=True)
        gen=torch.Generator(device=device).manual_seed(base.SEED+29)
        for epoch in range(1,9):
            order=torch.randperm(len(x['fit']),generator=gen,device=device)
            losses=[]
            for start in range(0,len(order),base.BATCH):
                idx=order[start:start+base.BATCH]; ident=model(x['fit'][idx])
                logits=base.logits(ident,keys,family['fit'][idx],family['fit'],temperature=.06,family_weight=0.,self_idx=idx)
                pred=base.readout(logits,memory)
                loss=F.mse_loss(pred,memory[idx])+.20*(1-base.rowcorr_t(pred,memory[idx]).mean())+(1-F.cosine_similarity(ident,keys[idx],dim=1).mean())
                if not torch.isfinite(loss): raise RuntimeError('Nonfinite student loss')
                opt.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),base.GRAD_CLIP);opt.step()
                losses.append(float(loss.detach().cpu()))
            print('PRESS_EPOCH',json.dumps({'arm':arm,'epoch':epoch,'loss':float(np.mean(losses))}),flush=True)
        model.eval();predictions[arm]={}
        torch.save({'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},'epochs':8,'arm':arm},out/(arm+'.pt'))
        with torch.no_grad():
            for s in ('tune','hold'):
                q=F.normalize(model(x[s]),dim=1)
                logits=q@keys.T/.20+4*(F.normalize(family[s],dim=1)@kfam.T)
                cp=(torch.softmax(logits,1)@memory).cpu().numpy().astype(np.float32)
                gp=np.asarray(cp@decoder.T+shifts[s],np.float32)
                predictions[arm][s]=gp
                np.savez_compressed(out/(arm+'_'+s+'.npz'),coefficients=cp,gene_delta=gp,perts=perts[s])
        results[arm]={'tune_PearsonDelta':float(pearson_delta(predictions[arm]['tune'],truth_tune))}
        if arm=='baseline': require_close(results[arm]['tune_PearsonDelta'],frozen['metrics']['step02_tune_PearsonDelta'],'TUNE baseline')
        print('PRESS_TUNE',json.dumps({'arm':arm,**results[arm]}),flush=True)
    ranking=sorted(results,key=lambda k:results[k]['tune_PearsonDelta'],reverse=True)
    base.write_json(out/'tune_freeze.json',{'selected':ranking[0],'results':results,'hold_truth_opened':False})
    with np.load(scoring,allow_pickle=False) as z:
        truth=np.asarray(z['global_delta_hold'],np.float32)
        np.testing.assert_array_equal(z['perts_hold'].astype(str),perts['hold'])
    rows={k:pearson_rows(v['hold'],truth) for k,v in predictions.items()}
    for arm in results:
        results[arm]['hold_PearsonDelta']=float(pearson_delta(predictions[arm]['hold'],truth))
        results[arm]['paired_vs_baseline']=paired_bootstrap(rows[arm],rows['baseline'])
    summary={'results':results,'selected_before_hold':ranking[0],'family_diagnostics':diagnostic,
             'scope':'FIT query PRESS at fixed upstream basis/preprocessing; teacher and donor keys unchanged; not full pipeline OOF',
             'github_sha':os.environ.get('GITHUB_SHA'),'out':str(out)}
    np.savez_compressed(out/'hold_rows.npz',perts=perts['hold'],**rows)
    base.write_json(out/'summary.json',summary)
    print('PRESS_FINAL',json.dumps({k:v for k,v in summary.items() if k!='family_diagnostics'},sort_keys=True),flush=True)
    require_close(results['baseline']['hold_PearsonDelta'],frozen['metrics']['step02_hold_PearsonDelta'],'HOLD baseline')

if __name__=='__main__': main()
