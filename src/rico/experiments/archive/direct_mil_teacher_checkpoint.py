"""Bounded audit of the teacher-duration confound. Actions/L4 only.

Use the original teacher training function, observe predeclared checkpoints,
then retrain identical epoch16 students. Rank five variants by three-seed TUNE.
"""
from __future__ import annotations
import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from rico.experiments.archive import direct_mil_aligned_population as a

pop, gap, base, panel = a.pop, a.gap, a.base, a.panel
load, save, write = a.load, a.save, a.write
PARENT=gap.ROOT/'36296604190-1'
TEACHER_EPOCHS=(10,15,25,40)
VARIANTS=('old_teacher',*(f'teacher{e}' for e in TEACHER_EPOCHS))
SEEDS=(123460,123461,123462)
SOURCE_HASHES={'teacher_metadata.json':'1eb8941c7e6837c7b2a8c8999ffc4e86d68c7043d41321a190dc97a6606e7c7d',
               'teacher.pt':'9ad424046162b584e5d961df1c8812d724dbd122f07631919b273fd88bc9768e'}


def context(args):
    _,current,truth=pop.load_current(args)
    arrays=load(args.out/'response_targets.npz')
    data=a.data_for(args,current,arrays,'family')
    return current,truth,arrays,data


def prepare(args):
    a.readout.guard(); args.out.mkdir(parents=True,exist_ok=False)
    assert panel.read_json(PARENT/'runner_verification.json')['max_absolute_error']==0.
    manifest=panel.read_json(PARENT/'build_complete.json')
    for name in ('family.npz','response_targets.npz','response64_bags.npz'):
        assert base.sha(PARENT/name)==manifest['files_sha256'][name]
        shutil.copyfile(PARENT/name,args.out/name)
    shutil.copytree(PARENT/'labels',args.out/'labels')
    for name in ('teacher_build.json','cloud_results.ref.json','resume_provenance.json'):
        shutil.copyfile(PARENT/name,args.out/('parent_'+name))
    source=args.out/'archived_teacher';source.mkdir()
    subprocess.run(['gcloud','storage','cp',*[f'gs://mantra-mlfg-prod-uscentral1-8e7a/rico_gap_inputs/20260927/teacher_tuning/{n}' for n in SOURCE_HASHES],str(source)],check=True)
    for n,h in SOURCE_HASHES.items(): assert base.sha(source/n)==h
    old=panel.read_json(source/'teacher_metadata.json');assert old['best_epoch']==25
    saved=torch.load(source/'teacher.pt',map_location='cpu',weights_only=False)
    assert saved['metadata']['best_epoch']==25
    write(args.out/'protocol.json',{'variants':list(VARIANTS),'teacher_epochs':list(TEACHER_EPOCHS),'student_epoch':16,'student_seeds':list(SEEDS),
        'root_reference':'Family64-rebuilt arm, canonical HOLD0.588776314907619',
        'confound':'Frozen original teacher epoch25 versus forced rebuilt epoch40; prior sweep changed student duration only',
        'teacher_training':'original base.teacher_bank with nonmutating checkpoint observation; its FIT-selected return is diagnostic only',
        'selection':'mean TUNE PD across three student seeds; report overall and fully rebuilt teacher winners separately',
        'frozen':'response basis/targets, Family64, response64 bags, PPI112, control branch, scorer, student objective and epoch16',
        'FIT_used_for_fitting':True,'TUNE_used_for_selection_only':True,'FIT_plus_TUNE_refit':False,'HOLD_response_truth_access_before_freeze':False,
        'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],
        'parent_viper':panel.read_json(PARENT/'cloud_results.ref.json')['snapshot'],'archived_teacher_hashes':SOURCE_HASHES,
        'feature_hashes':{n:base.sha(args.out/n) for n in ('family.npz','response_targets.npz','response64_bags.npz')}})


def train_teacher(args):
    """Execute the original function rather than another port of its loop."""
    current,_,arrays,data=context(args); b=load(args.out/'response64_bags.npz'); fam=load(args.out/'family.npz')
    f=arrays['rebuilt_fit']; mean=f.mean(0,keepdims=True); std=np.maximum(f.std(0,keepdims=True),1e-6)
    bundle=SimpleNamespace(identity={'fit':fam['family_fit']},bags_fit=b['bags'],masks_fit=b['masks'],coeff={'fit':f},
        coefficient_mean=mean,coefficient_std=std,decoder=arrays['decoder_rebuilt'],matched_fit=arrays['matched_restored_fit'])
    identity=torch.as_tensor(fam['family_fit'],device='cuda'); bag=torch.as_tensor(b['bags'],device='cuda'); mask=torch.as_tensor(b['masks'],device='cuda')
    coeff=torch.as_tensor(f,device='cuda'); mt=torch.as_tensor(mean,device='cuda'); st=torch.as_tensor(std,device='cuda')
    decoder=torch.as_tensor(bundle.decoder,device='cuda'); matched=torch.as_tensor(bundle.matched_fit,device='cuda')
    captured={}
    original_class=base.PrivilegedTeacher
    def capture(model,epoch):
        if epoch not in TEACHER_EPOCHS:return
        folder=args.out/'teachers'/str(epoch);folder.mkdir(parents=True)
        with torch.no_grad():
            keys=[]; predictions=[]
            for start in range(0,len(coeff),256):
                k,p=model(identity[start:start+256],bag[start:start+256],mask[start:start+256]); keys.append(k);predictions.append(p)
            keys=torch.cat(keys);pz=torch.cat(predictions)
            logits=keys@keys.T/.1;logits.fill_diagonal_(-1e9); retrieved=torch.softmax(logits,1)@coeff
            terms={'coefficient_MSE_standardized':float(F.mse_loss(pz,(coeff-mt)/st)),
                'decoded_gene_MSE':float(F.mse_loss((pz*st+mt)@decoder.T,matched)),
                'retrieval_MSE_standardized':float(F.mse_loss((retrieved-mt)/st,(coeff-mt)/st)),
                'retrieval_corr_loss':float(1-base.rowcorr_t(retrieved,coeff).mean())}
        state={k:v.detach().cpu() for k,v in model.state_dict().items()}
        torch.save({'state_dict':state,'epoch':epoch},folder/'teacher.pt')
        save(folder/'keys.npz',keys=keys.cpu().numpy())
        captured[epoch]={'epoch':epoch,'FIT_evaluation_terms':terms,'checkpoint_sha256':base.sha(folder/'teacher.pt'),'keys_sha256':base.sha(folder/'keys.npz')}
        write(folder/'metadata.json',captured[epoch]); print('TEACHER_CAPTURED',json.dumps(captured[epoch]),flush=True)
    class ObservedTeacher(original_class):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs);self.observed_epoch=0;self.capture_pending=False
        def train(self,mode=True):
            result=super().train(mode)
            if mode:
                self.observed_epoch+=1;self.capture_pending=True
            elif getattr(self,'capture_pending',False):
                self.capture_pending=False;capture(self,self.observed_epoch)
            return result
    # Only training-mode transitions are observed. Model math, parameters,
    # initialization, optimizer, batch order and original loop are unchanged.
    base.PrivilegedTeacher=ObservedTeacher
    try: _,_,metadata=base.teacher_bank(bundle,torch.device('cuda'))
    finally: base.PrivilegedTeacher=original_class
    assert set(captured)==set(TEACHER_EPOCHS)
    oldstate=torch.load(PARENT/'teacher.pt',map_location='cpu',weights_only=False)['state_dict']
    newstate=torch.load(args.out/'teachers/40/teacher.pt',map_location='cpu',weights_only=False)['state_dict']
    param_error=max(float((newstate[k]-v).abs().max()) for k,v in oldstate.items())
    oldkeys=load(PARENT/'teacher_keys.npz')['keys'];newkeys=load(args.out/'teachers/40/keys.npz')['keys']
    key_error=float(abs(oldkeys-newkeys).max())
    history={r['epoch']:r['FIT_loo_coefficient_rowcorr'] for r in panel.read_json(PARENT/'teacher_build.json')['history'] if 'FIT_loo_coefficient_rowcorr' in r}
    history_errors={r['epoch']:abs(r['fit_loo_coeff_rowcorr']-history[r['epoch']]) for r in metadata['history']}
    audit={'original_function':str(Path(base.__file__)), 'original_function_file_sha256':base.sha(Path(base.__file__)),
           'epoch40_parameter_max_error':param_error,'epoch40_keys_max_error':key_error,'FIT_history_errors':history_errors,
           'original_function_FIT_selected_epoch_on_new_data':metadata['best_epoch'],'FIT_selection_used_for_panel':False,
           'archived_reference_teacher_epoch':25,'previous_rebuild_teacher_epoch':40,'history':metadata['history']}
    write(args.out/'teacher_implementation_audit.json',audit)
    assert param_error==0. and key_error==0. and max(history_errors.values())==0.,audit
    print('TEACHER_IMPLEMENTATION_PARITY',json.dumps(audit),flush=True)


def variant_data(args,data,variant):
    if variant=='old_teacher': return data
    epoch=int(variant.removeprefix('teacher'))
    return {**data,'keys':F.normalize(torch.as_tensor(load(args.out/'teachers'/str(epoch)/'keys.npz')['keys'],device='cuda'),dim=1)}


def record(args,model,data,variant,seed,truth,history,reused):
    name=f'{variant}_s{seed}';folder=args.out/'arms'/name;folder.mkdir(parents=True)
    model.eval();pred,diag=pop.predict(model,data)
    # Save the prediction fields required for replay/metrics, avoiding redundant
    # FIT gene-space matrices already reconstructible from saved coefficients.
    for s in a.SPLITS:
        fields={k:v for k,v in pred[s].items() if s!='fit' or not k.startswith('gene_delta')}
        save(folder/(s+'.npz'),**fields)
    torch.save({'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},'epoch':16,'seed':seed},folder/'model.pt')
    with torch.no_grad():losses={s:pop.numeric_terms(a.learning.terms(model,data,s,{})) for s in ('fit','tune')}
    row={'arm':name,'variant':variant,'seed':seed,'student_epoch':16,'teacher_epoch':25 if variant=='old_teacher' else int(variant.removeprefix('teacher')),
        'teacher_population':'original' if variant=='old_teacher' else 'restored','student_retrained':True,'reused_student_checkpoint':reused,
        'tune_PD':float(panel.pearson_delta(pred['tune']['gene_delta'],truth['tune'])),
        'fit_PD':float(panel.pearson_delta(pred['fit']['gene_delta'],truth['fit'])),
        'coefficient_row_correlation':{s:float(panel.pearson_rows(pred[s]['coefficients'],data['targets'][s].cpu().numpy()).mean()) for s in ('fit','tune')},
        'teacher_alignment_fit':float(F.cosine_similarity(torch.as_tensor(pred['fit']['student_query'],device='cuda'),data['keys'],dim=1).mean()),
        'teacher_alignment_tune':None,'unavailable_diagnostics':{'TUNE_teacher_alignment':'No privileged TUNE embedding; identity and total loss unavailable'},
        'collapse':a.frozen.collapse_statistics(model,data),'retrieval':diag,'loss_terms':losses,'history':history,
        'checkpoint_sha256':base.sha(folder/'model.pt'),'hold_prediction_sha256':base.sha(folder/'hold.npz'),
        'teacher_checkpoint_sha256':SOURCE_HASHES['teacher.pt'] if variant=='old_teacher' else base.sha(args.out/'teachers'/variant.removeprefix('teacher')/'teacher.pt'),
        'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],'input_manifest_sha256':base.sha(args.out/'input_manifest.json'),
        'changed_components':['teacher checkpoint duration'] if variant!='old_teacher' else [],
        'comparison':'all input arrays and student settings identical across rebuilt-teacher variants; old_teacher is the Family64 reference',
        'legality':{'FIT_used_for_fitting':True,'TUNE_used_for_selection_only':True,'FIT_plus_TUNE_refit':False,'HOLD_response_truth_access_before_freeze':False}}
    write(folder/'tune_result.json',row); print('TEACHER_PANEL_TUNE',json.dumps({k:row[k] for k in ('arm','tune_PD')}),flush=True)
    return row


def students(args):
    a.readout.guard();current,truth,arrays,data=context(args)
    features={str(args.out/n):base.sha(args.out/n) for n in ('family.npz','response_targets.npz','response64_bags.npz')}
    write(args.out/'input_manifest.json',{'files_sha256':{**current['hashes'],**features},'protocol':panel.read_json(args.out/'protocol.json'),
         'teacher_checkpoints':{str(e):panel.read_json(args.out/'teachers'/str(e)/'metadata.json') for e in TEACHER_EPOCHS},
         'frozen_control_config':panel.read_json(pop.CONFIG)})
    parent={r['arm']:r for r in panel.read_json(PARENT/'tune_records.json')};rows=[]
    for variant in VARIANTS:
        d=variant_data(args,data,variant)
        for seed in SEEDS:
            reused=None
            if variant=='teacher40': reused=f'full_s{seed}_e16'
            if variant=='old_teacher' and seed==123460:reused='family_s123460_e16'
            if reused:
                path=PARENT/'arms'/reused/'model.pt';assert base.sha(path)==parent[reused]['checkpoint_sha256']
                model=gap.pinned.initialize('baseline',seed,d['device']); model.load_state_dict(torch.load(path,map_location='cuda',weights_only=False)['state_dict']);model.eval()
                history=parent[reused]['history']
            else:
                model=gap.pinned.initialize('baseline',seed,d['device']); opt=torch.optim.AdamW(model.parameters(),lr=base.LR,weight_decay=base.WD,fused=True)
                rng=torch.Generator(device='cuda').manual_seed(seed+29);history=[]
                for epoch in range(1,17):
                    model.train();order=torch.randperm(len(d['memory']),generator=rng,device='cuda')
                    for start in range(0,len(order),base.BATCH):
                        values=a.learning.terms(model,d,'fit',{},order[start:start+base.BATCH]);assert torch.isfinite(values[0])
                        opt.zero_grad(set_to_none=True);values[0].backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);opt.step()
                    model.eval()
                    with torch.no_grad(): history.append({'epoch':epoch,**{s:pop.numeric_terms(a.learning.terms(model,d,s,{})) for s in ('fit','tune')}})
            r=record(args,model,d,variant,seed,truth,history,reused);rows.append(r)
            if reused:
                for s in a.SPLITS:
                    expected=load(PARENT/'arms'/reused/(s+'.npz')); observed=load(args.out/'arms'/r['arm']/(s+'.npz'))
                    for k in observed:np.testing.assert_array_equal(expected[k],observed[k])
                assert abs(r['tune_PD']-parent[reused]['tune_PD'])<1e-12
    means={v:float(np.mean([r['tune_PD'] for r in rows if r['variant']==v])) for v in VARIANTS}
    selected=max(VARIANTS,key=lambda v:means[v]);aligned=max(VARIANTS[1:],key=lambda v:means[v])
    write(args.out/'tune_freeze.json',{'selected_overall':selected,'selected_fully_rebuilt':aligned,'mean_TUNE':means,
          'ranking':sorted(VARIANTS,key=lambda v:means[v],reverse=True),'selection':'mean TUNE PD over three seeds; student epoch16 fixed',
          'all_predictions_frozen':True,'HOLD_truth_opened_for_new_arms':False,
          'prediction_hashes':{r['arm']:r['hold_prediction_sha256'] for r in rows}})
    write(args.out/'tune_records.json',rows);print('TEACHER_PANEL_FREEZE',json.dumps({'means':means,'selected':selected,'selected_aligned':aligned}),flush=True)


def evaluate(args):
    a.readout.guard();freeze=panel.read_json(args.out/'tune_freeze.json');rows=panel.read_json(args.out/'tune_records.json')
    truth=load(args.out/'labels/hold.npz')
    for r in rows:
        path=args.out/'arms'/r['arm']/'hold.npz';assert base.sha(path)==freeze['prediction_hashes'][r['arm']]
        pred=load(path);np.testing.assert_array_equal(pred['perts'],truth['perts'])
        pd=float(panel.pearson_delta(pred['gene_delta'],truth['gene_delta'])); old=float(panel.pearson_delta(pred['gene_delta'],truth['current_gene_delta']))
        r.update(step02_hold_PD=pd,step03_hold_PD=pd,step03_mode='no extra calibration',original_current_truth_hold_PD=old,
             query_only_hold_PD=float(panel.pearson_delta(pred['gene_delta_q_only'],truth['gene_delta'])),
             delta_hold_vs_original=old-gap.CURRENT,original_gap_recovered_fraction=(old-gap.CURRENT)/(gap.HISTORICAL-gap.CURRENT),
             selected_by_TUNE=r['variant']==freeze['selected_overall'],selected_fully_rebuilt=r['variant']==freeze['selected_fully_rebuilt'])
    controls={r['seed']:r['step03_hold_PD'] for r in rows if r['variant']=='old_teacher'}
    for r in rows:
        r['delta_hold_vs_paired_Family64_reference']=r['step03_hold_PD']-controls[r['seed']]
        print('TEACHER_PANEL_HOLD',json.dumps({k:r[k] for k in ('arm','tune_PD','step03_hold_PD','delta_hold_vs_paired_Family64_reference','selected_by_TUNE')}),flush=True)
    write(args.out/'results.json',rows)
    summary={v:{'mean_TUNE':float(np.mean([r['tune_PD'] for r in rows if r['variant']==v])),
                'mean_HOLD':float(np.mean([r['step03_hold_PD'] for r in rows if r['variant']==v]))} for v in VARIANTS}
    write(args.out/'summary.json',{'variants':summary,'selected_overall':freeze['selected_overall'],'selected_fully_rebuilt':freeze['selected_fully_rebuilt']})
    lines=['| Arm | TUNE PD | Step02 HOLD PD | Step03 HOLD PD | Δ vs paired Family64 | Original-truth HOLD |', '|---|---:|---:|---:|---:|---:|']
    for r in rows:lines.append(f"| {r['arm']} | {r['tune_PD']:.9f} | {r['step02_hold_PD']:.9f} | {r['step03_hold_PD']:.9f} | {r['delta_hold_vs_paired_Family64_reference']:+.9f} | {r['original_current_truth_hold_PD']:.9f} |")
    (args.out/'results.md').write_text('\n'.join(lines)+'\n')


def verify(args):
    a.readout.guard();_,_,_,data=context(args);rows=panel.read_json(args.out/'results.json');errors={}
    for r in rows:
        d=variant_data(args,data,r['variant']);folder=args.out/'arms'/r['arm']
        assert base.sha(folder/'model.pt')==r['checkpoint_sha256'];assert base.sha(folder/'hold.npz')==r['hold_prediction_sha256']
        model=gap.pinned.initialize('baseline',r['seed'],d['device']);model.load_state_dict(torch.load(folder/'model.pt',map_location='cuda',weights_only=False)['state_dict']);model.eval()
        pred,_=pop.predict(model,d)
        for s in a.SPLITS:
            z=load(folder/(s+'.npz'))
            for k in z:
                np.testing.assert_array_equal(pred[s][k],z[k])
                if z[k].dtype.kind in 'fc':errors[f"{r['arm']}/{s}/{k}"]=float(abs(pred[s][k]-z[k]).max())
    f=load(args.out/'family.npz');b=load(args.out/'response64_bags.npz')
    for epoch in TEACHER_EPOCHS:
        folder=args.out/'teachers'/str(epoch);model=base.PrivilegedTeacher(64,128).to('cuda');model.load_state_dict(torch.load(folder/'teacher.pt',map_location='cuda',weights_only=False)['state_dict']);model.eval();keys=[]
        with torch.no_grad():
            for start in range(0,1427,256):
                k,_=model(torch.as_tensor(f['family_fit'][start:start+256],device='cuda'),torch.as_tensor(b['bags'][start:start+256],device='cuda'),torch.as_tensor(b['masks'][start:start+256],device='cuda'));keys.append(k)
        keys=torch.cat(keys).cpu().numpy();saved=load(folder/'keys.npz')['keys'];np.testing.assert_array_equal(keys,saved)
        errors[f'teacher{epoch}']=float(abs(keys-saved).max())
    write(args.out/'runner_verification.json',{'verified':True,'max_absolute_error':max(errors.values()),'errors':errors,
          'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID']})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','train_teacher','students','evaluate','verify'));p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    a.readout.guard();globals()[args.phase](args)

if __name__=='__main__':main()
