"""Matched student/similarity decomposition of the rebuilt modern family."""
from __future__ import annotations
import argparse,os,shutil
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from rico.experiments.archive import direct_mil_teacher_closure as c
BUILDER=c.gap.ROOT/'36305782968-1'
SEEDS=(123460,123461,123462)
SPECS={
 'current':{},
 'family_student':{'descriptor':'family'},
 'interaction_student':{'descriptor':'interaction'},
 'family_similarity':{'similarity':True,'frozen_student':True},
 'family_both':{'descriptor':'family','similarity':True},
 'descriptor_student':{'descriptor':'full'},
 'descriptor_both':{'descriptor':'full','similarity':True},
}


def prepare(args):
    c.a.readout.guard();args.out.mkdir(parents=True,exist_ok=False)
    assert c.panel.read_json(BUILDER/'runner_verification.json')['max_absolute_error']==0.
    cloud=c.panel.read_json(BUILDER/'cloud_results.ref.json');assert cloud['all_cloud_files_verified']
    report=c.panel.read_json(BUILDER/'family_build.json');assert c.base.sha(BUILDER/'descriptor.npz')==report['descriptor_sha256']
    for n in ('family.npz','response_targets.npz','response64_bags.npz','descriptor.npz','family_build.json'):os.link(BUILDER/n,args.out/n)
    shutil.copytree(BUILDER/'labels',args.out/'labels',copy_function=os.link)
    c.write(args.out/'protocol.json',{'variants':SPECS,'student_seeds':SEEDS,'student_epoch':16,'selection':'mean TUNE across paired seeds, frozen before HOLD',
       'reference':'response-aligned rebuilt current Family64 with original modern teacher; canonical HOLD0.588776314907619',
       'descriptor_build_run':'36305782968','descriptor_sha256':report['descriptor_sha256'],'descriptor_viper':cloud['snapshot'],
       'fixed':'teacher keys, response basis/decoder/donors/targets, controls/ctrl19/gene shift, scoring, loss, training duration',
       'width_policy':'historical matched initialization: family-only uses256 input, copies first64/oldPPI weights with added80 family columns initially zero; interaction-only uses96 input; full176 retains canonical initial state',
       'FIT_used_for_fitting':True,'TUNE_used_for_selection_only':True,'FIT_plus_TUNE_refit':False,'HOLD_response_truth_access_before_freeze':False,
       'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID']})


def data_for(args,data,variant):
    spec=SPECS[variant];out={**data};z=c.load(args.out/'descriptor.npz');family={s:torch.as_tensor(z['family_'+s],device='cuda') for s in c.a.SPLITS};inter={s:torch.as_tensor(z['interaction_'+s],device='cuda') for s in c.a.SPLITS}
    for s in c.a.SPLITS:np.testing.assert_array_equal(z['perts_'+s],data['perts'][s])
    mode=spec.get('descriptor')
    if mode:
        out['student_features']={s:torch.cat([family[s] if mode in ('family','full') else data['legacy'][s][:,:64],inter[s] if mode in ('interaction','full') else data['legacy'][s][:,64:]],1) for s in c.a.SPLITS}
    if spec.get('similarity'):out['similarity']=family
    out['hashes']={**data['hashes'],'modern_descriptor':c.base.sha(args.out/'descriptor.npz'),'restored_response_targets':c.base.sha(args.out/'response_targets.npz')}
    return out


def initialize(data,variant,seed):return c.a.learning.initialize({**SPECS[variant],'seed':seed},data)


def train(data,variant,seed,epochs=16,callback=None):
    model=initialize(data,variant,seed);opt=torch.optim.AdamW(model.parameters(),lr=c.base.LR,weight_decay=c.base.WD,fused=True);rng=torch.Generator(device='cuda').manual_seed(seed+29);history=[]
    for epoch in range(1,epochs+1):
        model.train();order=torch.randperm(len(data['memory']),generator=rng,device='cuda')
        for st in range(0,len(order),c.base.BATCH):
            values=c.a.learning.terms(model,data,'fit',{},order[st:st+c.base.BATCH]);assert torch.isfinite(values[0]);opt.zero_grad(set_to_none=True);values[0].backward();torch.nn.utils.clip_grad_norm_(model.parameters(),c.base.GRAD_CLIP,error_if_nonfinite=True);opt.step()
        model.eval()
        with torch.no_grad():row={'epoch':epoch,**{s:c.pop.numeric_terms(c.a.learning.terms(model,data,s,{})) for s in ('fit','tune')}}
        history.append(row)
        if callback:callback(model,epoch,history)
    return model,history


def record(args,model,data,variant,seed,truth,history,epoch=16,name=None,reused=False):
    model.eval();pred,diag=c.pop.predict(model,data);name=name or f'{variant}_s{seed}';folder=args.out/'arms'/name;folder.mkdir(parents=True)
    for s in c.a.SPLITS:c.save(folder/(s+'.npz'),**{k:v for k,v in pred[s].items() if s!='fit' or not k.startswith('gene_delta')})
    torch.save({'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},'seed':seed,'epoch':epoch,'variant':variant},folder/'model.pt')
    if variant=='current' and epoch==16:
        reference=c.ARCHIVE/'arms'/f'old_teacher_s{seed}'
        for s in c.a.SPLITS:
            original=c.load(reference/(s+'.npz'))
            for k,v in original.items():np.testing.assert_array_equal(pred[s][k],v)
    with torch.no_grad():losses={s:c.pop.numeric_terms(c.a.learning.terms(model,data,s,{})) for s in ('fit','tune')}
    row={'arm':name,'variant':variant,'seed':seed,'student_epoch':epoch,'student_retrained':not reused,
       'tune_PD':float(c.panel.pearson_delta(pred['tune']['gene_delta'],truth['tune'])),
       'coefficient_row_correlation':{s:float(c.panel.pearson_rows(pred[s]['coefficients'],data['targets'][s].cpu().numpy()).mean()) for s in ('fit','tune')},
       'teacher_alignment_fit':float(F.cosine_similarity(torch.as_tensor(pred['fit']['student_query'],device='cuda'),data['keys'],dim=1).mean()),'teacher_alignment_tune':None,
       'collapse':c.a.frozen.collapse_statistics(model,data),'retrieval':diag,'loss_terms':losses,'history':list(history),
       'input_width':data.get('student_features',data['legacy'])['fit'].shape[1],'similarity_width':pred['fit']['identity_z'].shape[1],
       'checkpoint_sha256':c.base.sha(folder/'model.pt'),'hold_prediction_sha256':c.base.sha(folder/'hold.npz'),'input_artifact_hashes':data['hashes'],
       'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],'changed_components':SPECS[variant],
       'legality':{'FIT_used_for_fitting':True,'TUNE_used_for_selection_only':True,'FIT_plus_TUNE_refit':False,'HOLD_response_truth_access_before_freeze':False}}
    c.write(folder/'tune_result.json',row);print('MODERN_FAMILY_TUNE',name,row['tune_PD'],flush=True);return row


def students(args):
    c.a.readout.guard();_,truth,_,data=c.t.context(args);rows=[]
    for variant,spec in SPECS.items():
        d=data_for(args,data,variant)
        for seed in SEEDS:
            reused=variant=='current' or spec.get('frozen_student',False)
            if reused:
                model=initialize(d,variant,seed);folder=c.ARCHIVE/'arms'/f'old_teacher_s{seed}';model.load_state_dict(torch.load(folder/'model.pt',map_location='cuda',weights_only=False)['state_dict']);history=c.panel.read_json(folder/'tune_result.json')['history']
            else:model,history=train(d,variant,seed)
            rows.append(record(args,model,d,variant,seed,truth,history,reused=reused))
    means={v:float(np.mean([r['tune_PD'] for r in rows if r['variant']==v])) for v in SPECS};selected=max(means,key=means.get)
    c.write(args.out/'tune_records.json',rows);c.write(args.out/'tune_freeze.json',{'mean_TUNE':means,'selected':selected,'all_predictions_frozen':True,'HOLD_truth_opened_for_new_arms':False,'prediction_hashes':{r['arm']:r['hold_prediction_sha256'] for r in rows}})
    print('MODERN_FAMILY_FREEZE',means,selected,flush=True)


def evaluate(args):c.SPECS=SPECS;c.evaluate(args)


def verify(args):
    c.a.readout.guard();_,_,_,data=c.t.context(args);rows=c.panel.read_json(args.out/'results.json');errors={}
    for r in rows:
        d=data_for(args,data,r['variant']);model=initialize(d,r['variant'],r['seed']);folder=args.out/'arms'/r['arm'];assert c.base.sha(folder/'model.pt')==r['checkpoint_sha256'];model.load_state_dict(torch.load(folder/'model.pt',map_location='cuda',weights_only=False)['state_dict']);model.eval();pred,_=c.pop.predict(model,d)
        for s in c.a.SPLITS:
            z=c.load(folder/(s+'.npz'))
            for k in z:
                np.testing.assert_array_equal(z[k],pred[s][k])
                if z[k].dtype.kind in 'fc':errors[r['arm']+'/'+s+'/'+k]=float(abs(z[k]-pred[s][k]).max())
    c.write(args.out/'runner_verification.json',{'verified':True,'max_absolute_error':max(errors.values()),'errors':errors,'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID']})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','students','evaluate','verify'));p.add_argument('--out',type=Path,required=True);args=p.parse_args();globals()[args.phase](args)
if __name__=='__main__':main()
