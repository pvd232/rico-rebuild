"""Close the remaining teacher dependency gap with matched FIT-only swaps."""
from __future__ import annotations
import argparse
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F
from rico.experiments.archive import direct_mil_teacher_population as tp

a,pop,gap,base,panel=tp.a,tp.pop,tp.gap,tp.base,tp.panel
t=tp.t
load,save,write=tp.load,tp.save,tp.write
PARENT=gap.ROOT/'36303089979-1'
ARCHIVE=gap.ROOT/'36301383781-1'
SPECS={
 'original_replay':(0,0,0),
 'rebuilt_archived_residuals':(1,1,1),
 'old_identity':(0,1,1),
 'old_projection':(1,0,1),
 'old_targets':(1,1,0),
 'rebuilt_recomputed_residuals':None,
}
SEEDS=(123460,123461,123462)
RAW=gap.ROOT/'materialized/teacher1500/matched_control_residual_cells.npy'
SUMMARY=gap.ROOT/'materialized/teacher1500/matched_control_residuals.npz'


def prepare(args):
    a.readout.guard();args.out.mkdir(parents=True,exist_ok=False)
    assert panel.read_json(PARENT/'runner_verification.json')['max_absolute_error']==0.
    manifest=panel.read_json(PARENT/'input_manifest.json')['files_sha256']
    for name in ('family.npz','response_targets.npz','response64_bags.npz','old_response64_bags.npz'):
        assert base.sha(PARENT/name)==manifest[name];shutil.copyfile(PARENT/name,args.out/name)
    shutil.copytree(PARENT/'labels',args.out/'labels')
    shutil.copytree(PARENT/'teachers/old_cells',args.out/'teachers/rebuilt_recomputed_residuals')
    for name,h in t.SOURCE_HASHES.items():assert base.sha(ARCHIVE/'archived_teacher'/name)==h
    diag=panel.read_json(panel.CACHE/'loader_diagnostics.json')['source_sha256']
    assert base.sha(RAW)==diag['teacher_cells'] and base.sha(SUMMARY)==diag['teacher_summary']
    write(args.out/'protocol.json',{'phase':'single-factor screen plus exact reconstruction gates','spec_fields':['teacher_identity','teacher_response_projection_and_normalization','teacher_coefficients_decoder_and_gene_targets'],
        'specs':SPECS,'zero':'original modern frozen teacher input','one':'rebuilt restored-response input',
        'fixed':'old FIT cell population; rebuilt student descriptor, donor values, targets, scorer, control branch; teacher seed123460 epoch25; student epoch16',
        'student_seeds':SEEDS,'selection':'mean TUNE PD; all HOLD evaluated after global prediction freeze',
        'FIT_used_for_fitting':True,'TUNE_used_for_selection_only':True,'FIT_plus_TUNE_refit':False,'HOLD_response_truth_access_before_freeze':False,
        'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],'parent_viper':panel.read_json(PARENT/'cloud_results.ref.json')['snapshot'],
        'original_teacher':t.SOURCE_HASHES,'raw_residual_sha256':diag['teacher_cells'],'raw_summary_sha256':diag['teacher_summary'],
        'inputs':{n:base.sha(args.out/n) for n in ('family.npz','response_targets.npz','response64_bags.npz','old_response64_bags.npz')}})


def build(args):
    a.readout.guard();current,_,arrays,data=t.context(args)
    source=load(SUMMARY);f=load(args.out/'family.npz');new=load(args.out/'response64_bags.npz');rebuilt=load(args.out/'old_response64_bags.npz')
    coeff=arrays['current_fit'];decoder=arrays['decoder_current']
    _,singular,vh=np.linalg.svd(coeff.astype(np.float64),full_matrices=False)
    basis=vh[:64].T.astype(np.float32);response=coeff@basis
    gram=(decoder.T@decoder).astype(np.float64)
    encoder=(decoder.astype(np.float64)@np.linalg.inv(gram+.001*np.eye(210))).astype(np.float32)
    maps={'old':(encoder@basis).astype(np.float32),'new':new['gene_to_response64']}
    means={'old':response.mean(0,keepdims=True),'new':new['response_mean']};stds={'old':np.maximum(response.std(0,keepdims=True),1e-6),'new':new['response_std']}
    fitmask=source['residual_cell_split_labels'].astype(str)=='fit';ix=np.flatnonzero(fitmask);assert len(ix)==197151
    labels=source['residual_cell_perturbation_labels'].astype(str);cellids=source['residual_cell_ids'].astype(str)
    raw=np.load(RAW,mmap_mode='r');assert raw.shape==(len(fitmask),5000)
    projected={k:np.zeros((len(raw),64),np.float32) for k in maps};pt={k:torch.as_tensor(v,device='cuda') for k,v in maps.items()}
    # Original loader used 4096-row matmuls. Preserve that shape while replacing
    # all non-FIT rows with zeros before reading or projecting their expression.
    for start in range(0,len(raw),4096):
        end=min(start+4096,len(raw));local=np.flatnonzero(fitmask[start:end])
        if not len(local):continue
        block=np.zeros((end-start,5000),np.float32);block[local]=raw[start+local]
        x=torch.as_tensor(block,device='cuda')
        for k in maps:projected[k][start:end]=(x@pt[k]).cpu().numpy()
    del raw
    out={'identity_old':current['legacy']['fit'][:,:64].cpu().numpy(),'identity_new':f['family_fit'],
        'old_basis':basis,'old_singular_values':singular,'old_encoder':encoder,
        **{k+'_projection':v for k,v in maps.items()},**{k+'_mean':v for k,v in means.items()},**{k+'_std':v for k,v in stds.items()}}
    ids=np.full_like(rebuilt['cell_ids'],'');masks=np.zeros_like(rebuilt['masks']);bags={k:np.zeros_like(rebuilt['bags']) for k in maps}
    for j,p in enumerate(current['perts']['fit']):
        chosen=a._select_even_rows(np.flatnonzero(fitmask&(labels==p)),192)
        ids[j,:len(chosen)]=cellids[chosen];masks[j,:len(chosen)]=True
        for k in maps:bags[k][j,:len(chosen)]=((projected[k][chosen]-means[k])/stds[k]).astype(np.float32)
    np.testing.assert_array_equal(masks,rebuilt['masks']);same_bag_order=bool(np.array_equal(ids,rebuilt['cell_ids']))
    out.update({k+'_bags':v for k,v in bags.items()},masks=masks,cell_ids=ids)
    save(args.out/'teacher_inputs.npz',**out)
    errors=abs(bags['new']-rebuilt['bags'])
    write(args.out/'input_build.json',{'raw_FIT_cells':len(ix),'bag_cells':int(masks.sum()),'bag_order_matches_recomputed':same_bag_order,'bag_id_position_mismatches':int(np.sum(ids!=rebuilt['cell_ids'])),
        'archived_vs_recomputed_new_projection_bag_max_error':float(errors.max()),'archived_vs_recomputed_new_projection_bag_RMS':float(np.sqrt(np.mean(errors**2))),
        'old_leading_singular_value':float(singular[0]),'reference_leading_singular_value':panel.read_json(panel.CACHE/'loader_diagnostics.json')['direct_svd']['leading_singular_value'],
        'FIT_only_expression_read':True,'non_FIT_rows_zeroed_without_reading':True,'projection_batch_size':4096,
        'teacher_inputs_sha256':base.sha(args.out/'teacher_inputs.npz')})
    print('TEACHER_INPUTS_BUILT',json.dumps(panel.read_json(args.out/'input_build.json')),flush=True)


def teacher_bundle(args,spec):
    arrays=load(args.out/'response_targets.npz');x=load(args.out/'teacher_inputs.npz')
    identity,projection,target=spec;ip='new' if identity else 'old';bp='new' if projection else 'old';cp='rebuilt' if target else 'current'
    f=arrays[cp+'_fit'];mean=f.mean(0,keepdims=True);std=np.maximum(f.std(0,keepdims=True),1e-6)
    return SimpleNamespace(identity={'fit':x['identity_'+ip]},bags_fit=x[bp+'_bags'],masks_fit=x['masks'],coeff={'fit':f},
        coefficient_mean=mean,coefficient_std=std,decoder=arrays['decoder_'+cp],matched_fit=arrays['matched_'+('restored' if target else 'current')+'_fit'])


def train_one(args,name,spec):
    bundle=teacher_bundle(args,spec);folder=args.out/'teachers'/name;folder.mkdir(parents=True)
    original_class=base.PrivilegedTeacher;original_epochs=base.TEACHER_EPOCHS;captured={}
    class ObservedTeacher(original_class):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs);self.observed_epoch=0;self.capture_pending=False
        def train(self,mode=True):
            result=super().train(mode)
            if mode:self.observed_epoch+=1;self.capture_pending=True
            elif getattr(self,'capture_pending',False):
                self.capture_pending=False
                if self.observed_epoch==25:captured['state']={k:v.detach().cpu().clone() for k,v in self.state_dict().items()}
            return result
    base.PrivilegedTeacher=ObservedTeacher;base.TEACHER_EPOCHS=25
    try:_,_,metadata=base.teacher_bank(bundle,torch.device('cuda'))
    finally:base.PrivilegedTeacher=original_class;base.TEACHER_EPOCHS=original_epochs
    torch.save({'state_dict':captured['state'],'epoch':25},folder/'teacher.pt')
    model=base.PrivilegedTeacher(64,128).to('cuda');model.load_state_dict(captured['state']);model.eval()
    keys,pred=tp.teacher_forward(model,{'family_fit':bundle.identity['fit']},{'bags':bundle.bags_fit,'masks':bundle.masks_fit})
    save(folder/'keys.npz',keys=keys)
    report={'epoch':25,'spec':spec,'original_function_metadata':metadata,'FIT_selected_return_ignored':True,
        'checkpoint_sha256':base.sha(folder/'teacher.pt'),'keys_sha256':base.sha(folder/'keys.npz')}
    if name=='original_replay':
        archived=torch.load(ARCHIVE/'archived_teacher/teacher.pt',map_location='cpu',weights_only=False)['state_dict']
        report['archived_parameter_max_error']=max(float((captured['state'][k]-v).abs().max()) for k,v in archived.items())
        report['archived_keys_max_error']=float(abs(keys-np.load(panel.CACHE/'teacher_keys.npy',allow_pickle=False)).max())
        write(args.out/'original_teacher_reconstruction.json',report)
        assert report['archived_parameter_max_error']==report['archived_keys_max_error']==0.,report
    write(folder/'metadata.json',report);print('TEACHER_COMPONENT_DONE',name,json.dumps(report),flush=True)


def teachers(args):
    a.readout.guard()
    for name,spec in SPECS.items():
        if spec is not None:train_one(args,name,spec)


def variant_data(args,data,variant):return tp.variant_data(args,data,variant)


def students(args):
    a.readout.guard();_,truth,_,data=t.context(args);rows=[]
    manifest={'files_sha256':{**data['hashes'],**{n:base.sha(args.out/n) for n in ('family.npz','response_targets.npz','teacher_inputs.npz','old_response64_bags.npz')}},
        'protocol':panel.read_json(args.out/'protocol.json'),'teacher_checkpoints':{v:panel.read_json(args.out/'teachers'/v/'metadata.json') for v in SPECS}}
    write(args.out/'input_manifest.json',manifest)
    refs={r['arm']:r for r in panel.read_json(PARENT/'tune_records.json')}
    original={r['arm']:r for r in panel.read_json(ARCHIVE/'tune_records.json')}
    for variant in SPECS:
        d=variant_data(args,data,variant)
        for seed in SEEDS:
            source=None
            if variant=='rebuilt_recomputed_residuals':pr=refs[f'old_cells_s{seed}'];source=PARENT/'arms'/pr['arm']
            if variant=='original_replay':pr=original[f'old_teacher_s{seed}'];source=ARCHIVE/'arms'/pr['arm']
            if source:
                assert base.sha(source/'model.pt')==pr['checkpoint_sha256'];model=gap.pinned.initialize('baseline',seed,d['device'])
                model.load_state_dict(torch.load(source/'model.pt',map_location='cuda',weights_only=False)['state_dict']);history=pr['history']
            else:
                previous=pop.SEED;pop.SEED=seed
                try:model,history=pop.train(d,variant)
                finally:pop.SEED=previous
            model.eval();pred,diag=pop.predict(model,d);name=f'{variant}_s{seed}';folder=args.out/'arms'/name;folder.mkdir(parents=True)
            for s in a.SPLITS:
                fields={k:v for k,v in pred[s].items() if s!='fit' or not k.startswith('gene_delta')};save(folder/(s+'.npz'),**fields)
                if source:
                    expected=load(source/(s+'.npz'))
                    for k,v in fields.items():np.testing.assert_array_equal(v,expected[k])
            torch.save({'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},'seed':seed,'epoch':16},folder/'model.pt')
            with torch.no_grad():losses={s:pop.numeric_terms(a.learning.terms(model,d,s,{})) for s in ('fit','tune')}
            r={'arm':name,'variant':variant,'spec':SPECS[variant],'seed':seed,'teacher_epoch':25,'student_epoch':16,'student_retrained':True,'reused_student_checkpoint':bool(source),
                'tune_PD':float(panel.pearson_delta(pred['tune']['gene_delta'],truth['tune'])),
                'coefficient_row_correlation':{s:float(panel.pearson_rows(pred[s]['coefficients'],d['targets'][s].cpu().numpy()).mean()) for s in ('fit','tune')},
                'teacher_alignment_fit':float(F.cosine_similarity(torch.as_tensor(pred['fit']['student_query'],device='cuda'),d['keys'],dim=1).mean()),'teacher_alignment_tune':None,
                'collapse':a.frozen.collapse_statistics(model,d),'retrieval':diag,'loss_terms':losses,'history':history,
                'checkpoint_sha256':base.sha(folder/'model.pt'),'hold_prediction_sha256':base.sha(folder/'hold.npz'),
                'teacher_checkpoint_sha256':base.sha(args.out/'teachers'/variant/'teacher.pt'),'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],
                'input_manifest_sha256':base.sha(args.out/'input_manifest.json'),'changed_components':variant,
                'legality':{'FIT_used_for_fitting':True,'TUNE_used_for_selection_only':True,'FIT_plus_TUNE_refit':False,'HOLD_response_truth_access_before_freeze':False}}
            rows.append(r);write(folder/'tune_result.json',r);print('TEACHER_COMPONENT_TUNE',name,r['tune_PD'],flush=True)
    means={v:float(np.mean([r['tune_PD'] for r in rows if r['variant']==v])) for v in SPECS};selected=max(SPECS,key=lambda v:means[v])
    write(args.out/'tune_records.json',rows);write(args.out/'tune_freeze.json',{'mean_TUNE':means,'selected':selected,'all_predictions_frozen':True,'HOLD_truth_opened_for_new_arms':False,
        'prediction_hashes':{r['arm']:r['hold_prediction_sha256'] for r in rows}})
    print('TEACHER_COMPONENT_FREEZE',means,selected,flush=True)


def evaluate(args):
    a.readout.guard();freeze=panel.read_json(args.out/'tune_freeze.json');rows=panel.read_json(args.out/'tune_records.json');truth=load(args.out/'labels/hold.npz')
    for r in rows:
        p=args.out/'arms'/r['arm']/'hold.npz';assert base.sha(p)==freeze['prediction_hashes'][r['arm']];pred=load(p);np.testing.assert_array_equal(pred['perts'],truth['perts'])
        pd=float(panel.pearson_delta(pred['gene_delta'],truth['gene_delta']));old=float(panel.pearson_delta(pred['gene_delta'],truth['current_gene_delta']))
        r.update(step02_hold_PD=pd,step03_hold_PD=pd,original_current_truth_hold_PD=old,query_only_hold_PD=float(panel.pearson_delta(pred['gene_delta_q_only'],truth['gene_delta'])),
            selected_by_TUNE=r['variant']==freeze['selected'],original_gap_recovered_fraction=(old-gap.CURRENT)/(gap.HISTORICAL-gap.CURRENT))
        print('TEACHER_COMPONENT_HOLD',r['arm'],r['tune_PD'],pd,flush=True)
    write(args.out/'results.json',rows)
    means={v:{'mean_TUNE':float(np.mean([r['tune_PD'] for r in rows if r['variant']==v])), 'mean_HOLD':float(np.mean([r['step03_hold_PD'] for r in rows if r['variant']==v]))} for v in SPECS}
    write(args.out/'summary.json',{'variants':means,'selected':freeze['selected']})
    lines=['| Arm | TUNE PD | Step02 HOLD | Step03 HOLD | Original truth HOLD |','|---|---:|---:|---:|---:|']
    for r in rows:lines.append(f"| {r['arm']} | {r['tune_PD']:.9f} | {r['step02_hold_PD']:.9f} | {r['step03_hold_PD']:.9f} | {r['original_current_truth_hold_PD']:.9f} |")
    (args.out/'results.md').write_text('\n'.join(lines)+'\n')


def verify(args):
    a.readout.guard();_,_,_,data=t.context(args);rows=panel.read_json(args.out/'results.json');errors={}
    for r in rows:
        d=variant_data(args,data,r['variant']);folder=args.out/'arms'/r['arm'];model=gap.pinned.initialize('baseline',r['seed'],d['device'])
        assert base.sha(folder/'model.pt')==r['checkpoint_sha256'] and base.sha(folder/'hold.npz')==r['hold_prediction_sha256']
        model.load_state_dict(torch.load(folder/'model.pt',map_location='cuda',weights_only=False)['state_dict']);model.eval();pred,_=pop.predict(model,d)
        for s in a.SPLITS:
            z=load(folder/(s+'.npz'))
            for k in z:
                np.testing.assert_array_equal(pred[s][k],z[k])
                if z[k].dtype.kind in 'fc':errors[f"{r['arm']}/{s}/{k}"]=float(abs(pred[s][k]-z[k]).max())
    for variant,spec in SPECS.items():
        if spec is None:
            x=load(args.out/'family.npz');b=load(args.out/'old_response64_bags.npz');fam=x
        else:
            bundle=teacher_bundle(args,spec);fam={'family_fit':bundle.identity['fit']};b={'bags':bundle.bags_fit,'masks':bundle.masks_fit}
        folder=args.out/'teachers'/variant;model=base.PrivilegedTeacher(64,128).to('cuda');model.load_state_dict(torch.load(folder/'teacher.pt',map_location='cuda',weights_only=False)['state_dict']);model.eval()
        keys,_=tp.teacher_forward(model,fam,b);saved=load(folder/'keys.npz')['keys'];np.testing.assert_array_equal(keys,saved);errors[variant+'/keys']=float(abs(keys-saved).max())
    write(args.out/'runner_verification.json',{'verified':True,'max_absolute_error':max(errors.values()),'errors':errors,'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID']})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','build','teachers','students','evaluate','verify'));p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    a.readout.guard();globals()[args.phase](args)

if __name__=='__main__':main()
