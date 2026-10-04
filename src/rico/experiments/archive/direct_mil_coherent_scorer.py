"""Bounded scorer adjustment for the coherent identity, then aligned training.

Select only on TUNE: nine cheap score configurations for the best checkpoint
of each of three identity designs. Retrain one student with the selected scorer
and confirm the selected epoch on two extra seeds before opening HOLD.
"""
from __future__ import annotations
import argparse
import gc
import itertools
import os
import shutil
from pathlib import Path
import numpy as np
import torch
from rico.experiments.archive import direct_mil_coherent_branches as b

p,c,t,d,s,R=b.p,b.c,b.t,b.d,b.s,b.R
ROOT=p.a.EXP/'direct_mil_coherent'
PARENTS=(ROOT/'36360348028-1',ROOT/'36360601436-1')
GRID=tuple(itertools.product((.1,.2,.4),(4.,8.,12.)))
ORIGINAL_TERMS=c.a.learning.terms


def data_for(out,mode):
    data=p.make_data(out,mode)
    pp=out/'identities'/mode/'graph_pca.npz'
    if pp.exists():data['hashes']['graph_pca']=c.base.sha(pp)
    return data


def initialize(mode,seed,data):
    return b.initialize(seed,data) if data['student_features']['fit'].shape[1]==176 else p.old.initialize_student(seed,data)


def set_scorer(temp,weight):
    def predict(model,data):
        pred,stats=c.a.frozen.predict(model,data,temp,weight,data['memory'])
        for sp in d.SPLITS:
            for suffix in ('','_q_only'):
                pred[sp]['gene_delta'+suffix]=np.asarray(pred[sp]['coefficients'+suffix]@data['decoder'].T+data['shifts'][sp],np.float32)
        return pred,stats
    c.pop.predict=predict
    c.a.learning.terms=lambda model,data,split,spec,idx=None:ORIGINAL_TERMS(model,data,split,{**spec,'temperature':temp,'family_weight':weight},idx)


def prepare(args):
    d.b.guard();args.out.mkdir(parents=True,exist_ok=False)
    sources=[];candidates=[]
    for parent in PARENTS:
        assert c.panel.read_json(parent/'runner_verification.json')['maximum_absolute_error']==0.
        cloud=c.panel.read_json(parent/'cloud_results.ref.json');assert cloud['all_cloud_files_verified']
        rows=c.panel.read_json(parent/'tune_records.json')
        modes=sorted({r['identity_mode'] for r in rows}) if parent==PARENTS[1] else [max(rows,key=lambda r:r['tune_PD'])['identity_mode']]
        for mode in modes:
            row=max([r for r in rows if r['identity_mode']==mode],key=lambda r:r['tune_PD'])
            for name in ('identities','teachers'):
                shutil.copytree(parent/name/mode,args.out/name/mode,copy_function=os.link)
            src=parent/'arms'/row['arm']/'model.pt';assert c.base.sha(src)==row['checkpoint_sha256']
            p.link(src,args.out/'reference_models'/mode/'model.pt')
            candidates.append({'mode':mode,'selected_epoch':row['student_epoch'],'checkpoint_sha256':row['checkpoint_sha256'],'parent_arm':row['arm'],'parent':str(parent),'parent_TUNE':row['tune_PD']})
        sources.append({'parent':str(parent),'snapshot':cloud['snapshot']})
    for name in ('fixed','inputs'):shutil.copytree(PARENTS[0]/name,args.out/name,copy_function=os.link)
    shutil.copyfile(PARENTS[0]/'source_registry.json',args.out/'source_registry.json');(args.out/'code').mkdir()
    c.write(args.out/'protocol.json',{'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],
        'parents':sources,'candidates':candidates,'frozen_scorer_grid':GRID,
        'selection':'Best frozen deployment TUNE, then aligned student8/16 selected on TUNE, then two additional seeds at selected epoch. All frozen HOLD predictions evaluated afterward.',
        'identity_contract':'Exactly the same versioned identity for teacher, student and biological cosine; no old teacher or duplicate input.',
        'fixed':'All source records, identity transforms, FIT teacher, response basis/values/decoder and control path.',
        'FIT_used_for_fitting':True,'TUNE_used_for_selection_only':True,'FIT_plus_TUNE_refit':False,'HOLD_response_truth_access_before_prediction_freeze':False})


def record(args,model,data,mode,seed,epoch,temp,weight,name,truth,history,reused):
    s.SPECS[name]={};row=s.record(args,model,data,name,seed,truth,history,epoch=epoch,name=name,reused=reused)
    row.update(identity_mode=mode,temperature=temp,family_weight=weight,consistent_identity_consumers=True,
        legacy_biological_embedding_consumed=False,duplicate_PPI_path=False,fixed_control_branch=True,
        changed_components=['retrieval.scorer']+([] if reused else ['student.aligned_training']),
        teacher_checkpoint_sha256=data['hashes']['teacher'],teacher_keys_sha256=data['hashes']['teacher_keys'],
        training_scoring_matches_inference=not reused or (temp==.2 and weight==4.),
        training_loss_terms_scoring='Counterfactual terms under new scorer; reused student originally trained with T=.2/family4.' if reused else 'Aligned training and inference scorer.')
    return row


def run(args):
    d.b.guard();rows=[];truth={sp:c.load(R/'labels'/(sp+'.npz'))['gene_delta'] for sp in ('fit','tune')}
    for candidate in c.panel.read_json(args.out/'protocol.json')['candidates']:
        mode=candidate['mode'];data=data_for(args.out,mode);model=initialize(mode,123460,data)
        model.load_state_dict(torch.load(args.out/'reference_models'/mode/'model.pt',map_location='cuda',weights_only=False)['state_dict']);model.eval()
        for temp,weight in GRID:
            set_scorer(temp,weight);name=f'frozen_{mode}_t{temp}_f{int(weight)}'
            rows.append(record(args,model,data,mode,123460,candidate['selected_epoch'],temp,weight,name,truth,[],True))
        c.write(args.out/'tune_records.json',rows)
        del data,model;gc.collect();torch.cuda.empty_cache()
    winner=max(rows,key=lambda r:r['tune_PD']);mode=winner['identity_mode'];temp,weight=winner['temperature'],winner['family_weight']
    c.write(args.out/'frozen_scorer_selection.json',{'selected':winner['arm'],'TUNE_PD':winner['tune_PD'],'identity_mode':mode,'temperature':temp,'family_weight':weight,'HOLD_truth_opened':False})
    set_scorer(temp,weight);data=data_for(args.out,mode);selected_epoch=None
    for seed in (123460,123461,123462):
        model=initialize(mode,seed,data);optimizer=torch.optim.AdamW(model.parameters(),lr=c.base.LR,weight_decay=c.base.WD,fused=True)
        rng=torch.Generator(device='cuda').manual_seed(seed+29);history=[];canonical=[]
        epochs=16 if selected_epoch is None else selected_epoch
        for epoch in range(1,epochs+1):
            model.train();order=torch.randperm(p.NF,generator=rng,device='cuda')
            for start in range(0,p.NF,c.base.BATCH):
                v=c.a.learning.terms(model,data,'fit',{},order[start:start+c.base.BATCH]);assert torch.isfinite(v[0])
                optimizer.zero_grad(set_to_none=True);v[0].backward();torch.nn.utils.clip_grad_norm_(model.parameters(),c.base.GRAD_CLIP,error_if_nonfinite=True);optimizer.step()
            model.eval()
            with torch.no_grad():history.append({'epoch':epoch,**{sp:c.pop.numeric_terms(c.a.learning.terms(model,data,sp,{})) for sp in ('fit','tune')}})
            if (selected_epoch is None and epoch in (8,16)) or (selected_epoch is not None and epoch==selected_epoch):
                name=f'aligned_{mode}_e{epoch}_s{seed}';row=record(args,model,data,mode,seed,epoch,temp,weight,name,truth,history,False)
                rows.append(row);canonical.append(row);c.write(args.out/'tune_records.json',rows)
        if selected_epoch is None:
            selected=max(canonical,key=lambda r:r['tune_PD']);selected_epoch=selected['student_epoch']
            c.write(args.out/'aligned_epoch_selection.json',{'selected_epoch':selected_epoch,'canonical_TUNE':selected['tune_PD'],'identity_mode':mode,'temperature':temp,'family_weight':weight,'HOLD_truth_opened':False})
        del model,optimizer;gc.collect();torch.cuda.empty_cache()
    selected_rows=[r for r in rows if r['arm'].startswith('aligned_') and r['student_epoch']==selected_epoch]
    c.write(args.out/'tune_freeze.json',{'selected':f'aligned_{mode}_e{selected_epoch}',
        'selected_arms':[r['arm'] for r in selected_rows],'selected_epoch':selected_epoch,
        'mean_TUNE':float(np.mean([r['tune_PD'] for r in selected_rows])),
        'TUNE':{r['arm']:r['tune_PD'] for r in rows},'all_predictions_frozen':True,'HOLD_truth_opened_for_new_arms':False,
        'prediction_hashes':{r['arm']:r['hold_prediction_sha256'] for r in rows}})


def evaluate(args):p.evaluate(args)


def verify(args):
    d.b.guard()
    for row in c.panel.read_json(args.out/'results.json'):
        mode=row['identity_mode'];data=data_for(args.out,mode);model=initialize(mode,row['seed'],data);folder=args.out/'arms'/row['arm']
        assert c.base.sha(folder/'model.pt')==row['checkpoint_sha256']
        model.load_state_dict(torch.load(folder/'model.pt',map_location='cuda',weights_only=False)['state_dict']);model.eval();set_scorer(row['temperature'],row['family_weight'])
        pred,_=c.pop.predict(model,data)
        for sp in d.SPLITS:
            for key,value in c.load(folder/(sp+'.npz')).items():np.testing.assert_array_equal(value,pred[sp][key])
        del data,model;gc.collect();torch.cuda.empty_cache()
    c.write(args.out/'runner_verification.json',{'verified':True,'maximum_absolute_error':0.,
        'scope':'Fresh-process common identity/teacher inputs and all31 frozen/aligned model predictions, FIT/TUNE/HOLD.',
        'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID']})


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('phase',choices=('prepare','run','evaluate','verify'));parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();globals()[args.phase](args)

if __name__=='__main__':main()
