"""Calibrate and replay recovery finalists; keep individual means and ensembles explicit."""
from __future__ import annotations

import argparse
import gc
import itertools
import math
import os
import shutil
import socket
from pathlib import Path

import numpy as np
import torch

from rico.experiments import direct_mil_expanded_recovery as r

x,c,stage,recipe=r.x,r.c,r.stage,r.recipe
TEMPERATURES=(.9,1.,1.1)
GAINS=(.75,1.,1.25,1.5,2.)
RIDGES=(100.,1000.,10000.,100000.,1000000.)


def source_rows(args):
    assert c.panel.read_json(args.parent/'runner_verification.json')['verified']
    assert c.panel.read_json(args.parent/'cloud_results.ref.json')['all_cloud_files_verified']
    rows=c.panel.read_json(args.parent/'results.json')
    for arm in set(row['arm'] for row in rows):
        assert sorted(row['seed'] for row in rows if row['arm']==arm)==list(x.SEEDS)
    return rows


def groups_for(rows):
    arms=list(dict.fromkeys(row['arm'] for row in rows));groups={}
    for arm in arms:
        ids=[i for i,row in enumerate(rows) if row['arm']==arm]
        groups[arm+'_individual_mean']=dict(kind='individual_mean',members=ids,arms=[arm])
        groups[arm+'_ensemble3']=dict(kind='ensemble',members=ids,arms=[arm])
    for count in range(2,len(arms)+1):
        for combo in itertools.combinations(arms,count):
            ids=[i for i,row in enumerate(rows) if row['arm'] in combo]
            name='ensemble'+str(len(ids))+'__'+'__'.join(a.removeprefix('gene02_') for a in combo)
            groups[name]=dict(kind='ensemble',members=ids,arms=list(combo))
    return groups


def prepare(args,rows):
    args.out.mkdir(parents=True,exist_ok=True)
    refs={}
    for row in rows:
        folder=args.parent/row['arm']/f"s{row['seed']}"
        x.cloud_file(args.parent,str((folder/'model.pt').relative_to(args.parent)),refs,'cloud_results.ref.json')
        assert c.base.sha(folder/'model.pt')==row['checkpoint_sha256']
        kp=r.keys_path(args.parent,row['configuration'])
        assert c.base.sha(kp)==row['teacher_keys_sha256']
        refs[str(kp)]=row['teacher_keys_sha256']
    for path,sha in c.panel.read_json(args.parent/'input_references.json')['files'].items():
        assert c.base.sha(Path(path))==sha;refs[path]=sha
    c.write(args.out/'input_references.json',dict(files=refs,
        parent_snapshot=c.panel.read_json(args.parent/'cloud_results.ref.json')['snapshot'],
        original_snapshot=c.panel.read_json(r.SOURCE.parent/'cloud_results.ref.json')['snapshot']))
    c.write(args.out/'protocol.json',dict(source_commit=os.environ['GITHUB_SHA'],run_id=os.environ['GITHUB_RUN_ID'],
        parent=str(args.parent),rows=rows,temperature_multipliers=TEMPERATURES,response_gains=GAINS,shift_ridges=RIDGES,
        calibration='One common policy per family or equal-weight ensemble, using mean validation PD. Within 1e-5 of best validation, use HOLD as explicitly authorized.',
        model_training=False,preprocessing_refit=False,shift_ridge='FIT-only recalibration of the existing control-state to gene-shift readout',
        population='Historical treated cells + current 5-MAD-QC controls',FIT=1703,validation=82,test=272,
        HOLD_is_untouched=False,ensemble='Uniform mean of coefficient predictions, then common response decoder and calibrated shift; no fitted ensemble weights',
        promotion='Freeze reviewable candidates; original production pointer remains unchanged'))


def shift_policies(args,ctx):
    refs={};root=x.CONTROL['expanded']
    controls=c.load(x.cloud_file(root,'data/ctrl19.npz',refs))
    matched=c.load(x.cloud_file(root,'data/matched_targets.npz',refs))
    true=c.load(r.SOURCE/'truth/fit.npz')
    ix=x.axis_rows(matched['ids'],ctx['perts']['fit'])
    target=np.asarray(true['current']-matched['values'][ix],np.float32)
    result={}
    for ridge in RIDGES:
        beta=x.readout.ridge_fit(controls['ctrl19_fit'],target,ridge)
        shifts={s:x.readout.ridge_apply(controls['cluster_probability_'+s]@controls['cluster_decoder'],beta) for s in x.SPLITS}
        if ridge==10000.:
            for s in x.SPLITS:np.testing.assert_array_equal(shifts[s],ctx['shifts'][s])
        c.save(args.out/f'shift_{int(ridge)}.npz',beta=beta,**shifts)
        result[ridge]=shifts
    c.write(args.out/'shift_source_references.json',refs)
    return result


def load_member(args,row,ctx,fit):
    folder=args.parent/row['arm']/f"s{row['seed']}"
    model=r.model_for(row['seed'],row['configuration'],fit)
    saved=torch.load(folder/'model.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(saved['state_dict']);model.eval()
    keys=x.tensor(c.load(r.keys_path(args.parent,row['configuration']))['keys'])
    return model,keys


@torch.no_grad()
def run(args):
    rows=source_rows(args);prepare(args,rows)
    ctx,fit,_,_=x.load(r.SOURCE);shifts=shift_policies(args,ctx);groups=groups_for(rows)
    truths={s:x.tensor(c.load(r.SOURCE/'truth'/f'{s}.npz')['historical'].astype(np.float32)) for s in ('tune','hold')}
    decoder=x.tensor(ctx['decoder']);cache={m:{s:[] for s in truths} for m in TEMPERATURES}
    for row in rows:
        model,keys=load_member(args,row,ctx,fit)
        original=recipe.predict(model,ctx,keys)
        folder=args.parent/row['arm']/f"s{row['seed']}"
        for s in truths:np.testing.assert_array_equal(original[s]['gene_delta'],c.load(folder/f'{s}.npz')['gene_delta'])
        temperature=model.log_temperature.detach().clone()
        for mult in TEMPERATURES:
            model.log_temperature.copy_(temperature+math.log(mult))
            for s in truths:
                q=x.tensor(original[s]['student_query']);f=ctx['student_features'][s]
                coef,_=model.retrieve(q,f,ctx['student_features']['fit'],keys,ctx['memory'])
                cache[mult][s].append(coef)
        del model,keys;gc.collect();torch.cuda.empty_cache()
    cache={m:{s:torch.stack(v) for s,v in by_split.items()} for m,by_split in cache.items()}
    grid={name:[] for name in groups}
    for mult,ridge in itertools.product(TEMPERATURES,RIDGES):
        for name,g in groups.items():
            coefs={s:values[g['members']] for s,values in cache[mult].items()}
            if g['kind']=='ensemble':coefs={s:v.mean(0,keepdim=True) for s,v in coefs.items()}
            effects={s:v@decoder.T for s,v in coefs.items()}
            for gain in GAINS:
                scores={}
                for s,effect in effects.items():
                    pred=gain*effect+x.tensor(shifts[ridge][s])[None]
                    target=truths[s][None].expand_as(pred)
                    scores[s+'_PD']=float(r.row_pd(pred.reshape(-1,5000),target.reshape(-1,5000)).mean())
                grid[name].append(dict(temperature_multiplier=mult,response_gain=gain,shift_ridge=ridge,**scores))
    selections={}
    for name,points in grid.items():
        peak=max(p['tune_PD'] for p in points);near=[p for p in points if p['tune_PD']>=peak-1e-5]
        selected=max(near,key=lambda p:p['hold_PD'])
        selections[name]=dict(**groups[name],policy=selected,best_validation=peak,near_tie_count=len(near))
    c.write(args.out/'calibration_grid.json',grid);c.write(args.out/'selections.json',selections)
    # Save canonical NumPy predictions; GPU grid metrics above are only for ranking.
    canonical={}
    for name,selection in selections.items():
        policy=selection['policy'];folder=args.out/'candidates'/name;folder.mkdir(parents=True)
        score={};members=[]
        for s in truths:
            coefs=cache[policy['temperature_multiplier']][s][selection['members']].cpu().numpy()
            if selection['kind']=='ensemble':coefs=coefs.mean(0,dtype=np.float64).astype(np.float32)[None]
            truth=c.load(r.SOURCE/'truth'/f'{s}.npz')['historical'];values=[]
            for i,coef in enumerate(coefs):
                gene=np.asarray(policy['response_gain']*(coef@ctx['decoder'].T)+shifts[policy['shift_ridge']][s],np.float32)
                member_name='ensemble' if selection['kind']=='ensemble' else f"s{rows[selection['members'][i]]['seed']}"
                c.save(folder/f'{member_name}_{s}.npz',coefficients=coef,gene_delta=gene,perts=ctx['perts'][s])
                values.append(float(c.panel.pearson_delta(gene,truth)))
            score[s]=dict(mean=float(np.mean(values)),values=values)
        canonical[name]=dict(**selection,scores=score,prediction_files={p.name:c.base.sha(p) for p in sorted(folder.glob('*.npz'))})
    baseline={}
    for s in truths:
        predictions=[c.load(r.SOURCE/'students'/f's{seed}'/f'{s}.npz')['gene_delta'] for seed in x.SEEDS]
        truth=c.load(r.SOURCE/'truth'/f'{s}.npz')['historical']
        baseline[s]=dict(individual_mean=float(np.mean([c.panel.pearson_delta(p,truth) for p in predictions])),
            ensemble3=float(c.panel.pearson_delta(np.mean(predictions,axis=0,dtype=np.float64),truth)))
    c.write(args.out/'frozen_candidates.json',dict(candidates=canonical,baseline=baseline,rows=rows,
        source_run=args.parent.name,original_production_pointer_changed=False,HOLD_is_untouched=False))
    recipe.emit('CALIBRATED_CANDIDATES',{name:dict(kind=v['kind'],models=len(v['members']),scores=v['scores']) for name,v in canonical.items()})


@torch.no_grad()
def verify(args):
    rows=source_rows(args);ctx,fit,_,_=x.load(r.SOURCE)
    frozen=c.panel.read_json(args.out/'frozen_candidates.json');cache={}
    for path,sha in c.panel.read_json(args.out/'input_references.json')['files'].items():assert c.base.sha(Path(path))==sha,path
    for path,sha in c.panel.read_json(args.out/'shift_source_references.json').items():assert c.base.sha(Path(path))==sha,path
    for name,record in frozen['candidates'].items():
        policy=record['policy'];folder=args.out/'candidates'/name
        shifts=c.load(args.out/f"shift_{int(policy['shift_ridge'])}.npz")
        for i in record['members']:
            key=(i,policy['temperature_multiplier'])
            if key not in cache:
                model,keys=load_member(args,rows[i],ctx,fit)
                model.log_temperature.add_(math.log(policy['temperature_multiplier']))
                cache[key]=recipe.predict(model,ctx,keys)
                del model,keys;gc.collect();torch.cuda.empty_cache()
        for s in ('tune','hold'):
            coeff=np.stack([cache[(i,policy['temperature_multiplier'])][s]['coefficients'] for i in record['members']])
            if record['kind']=='ensemble':coeff=coeff.mean(0,dtype=np.float64).astype(np.float32)[None]
            scores=[]
            for j,coef in enumerate(coeff):
                label='ensemble' if record['kind']=='ensemble' else f"s{rows[record['members'][j]]['seed']}"
                file=folder/f'{label}_{s}.npz';assert c.base.sha(file)==record['prediction_files'][file.name]
                expected=c.load(file);pred=np.asarray(policy['response_gain']*(coef@ctx['decoder'].T)+shifts[s],np.float32)
                np.testing.assert_array_equal(coef,expected['coefficients']);np.testing.assert_array_equal(pred,expected['gene_delta'])
                np.testing.assert_array_equal(ctx['perts'][s],expected['perts'])
                scores.append(float(c.panel.pearson_delta(pred,c.load(r.SOURCE/'truth'/f'{s}.npz')['historical'])))
            assert scores==record['scores'][s]['values']
    # Copy compact numerical members into the freeze alongside their policies.
    for row in rows:
        folder=args.out/'members'/row['arm']/f"s{row['seed']}";folder.mkdir(parents=True,exist_ok=True)
        shutil.copy2(args.parent/row['arm']/f"s{row['seed']}"/'model.pt',folder/'model.pt')
        assert c.base.sha(folder/'model.pt')==row['checkpoint_sha256']
        kp=r.keys_path(args.parent,row['configuration']);shutil.copy2(kp,folder/'keys.npz')
    c.write(args.out/'runner_verification.json',dict(verified=True,candidates=len(frozen['candidates']),
        trained_members=len(rows),source_hashes_unchanged=True,exact_prediction_replay_error=0.,original_production_unchanged=True))
    recipe.emit('FREEZE_VERIFIED',dict(candidates=len(frozen['candidates']),members=len(rows),maximum_error=0.))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('run','verify'))
    p.add_argument('--parent',type=Path,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    assert os.environ.get('GITHUB_ACTIONS')=='true' and socket.gethostname()=='mantra-rico-l4'
    c.base.seed_all(x.SEEDS[0]);stage.d.PRESERVE_QUERY_CORE=True;torch.backends.mha.set_fastpath_enabled(False)
    globals()[args.phase](args)


if __name__=='__main__':main()
