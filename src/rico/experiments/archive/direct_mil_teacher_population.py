"""Matched FIT-cell population intervention. Execute only in Actions on L4.

Only the teacher's cell pool changes. Its projection, normalization, targets,
Family64, seed and epoch25 stay fixed; students use the fixed epoch16 recipe.
"""
from __future__ import annotations
import argparse
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
import torch
import torch.nn.functional as F
from rico.experiments.archive import direct_mil_teacher_checkpoint as t

a, pop, gap, base, panel = t.a, t.pop, t.gap, t.base, t.panel
load, save, write = t.load, t.save, t.write
PARENT = gap.ROOT/'36301383781-1'
SOURCE = t.PARENT
VARIANTS = ('old_cells', 'restored_cells')
SEEDS = t.SEEDS
ATLAS = gap.ROOT/'truth_inputs/K562_essential_slim_log1p.h5ad'
ATLAS_HASH = '9438ee7004c2f68b2bdeb98a6216b5218a89417d4d95cddce431aaca2f74b45b'


def prepare(args):
    a.readout.guard(); args.out.mkdir(parents=True,exist_ok=False)
    assert panel.read_json(PARENT/'runner_verification.json')['max_absolute_error']==0.
    protocol=panel.read_json(PARENT/'protocol.json')
    for name,h in protocol['feature_hashes'].items():
        assert base.sha(PARENT/name)==h; shutil.copyfile(PARENT/name,args.out/name)
    shutil.copytree(PARENT/'labels',args.out/'labels')
    shutil.copytree(PARENT/'teachers/25',args.out/'teachers/restored_cells')
    meta=panel.read_json(args.out/'teachers/restored_cells/metadata.json')
    assert base.sha(args.out/'teachers/restored_cells/teacher.pt')==meta['checkpoint_sha256']
    assert base.sha(args.out/'teachers/restored_cells/keys.npz')==meta['keys_sha256']
    source_hashes={}
    for name,h in a.SOURCE_HASHES.items():
        assert base.sha(SOURCE/'sources'/name)==h;source_hashes[name]=h
    assert base.sha(ATLAS)==ATLAS_HASH
    write(args.out/'protocol.json',{'variants':VARIANTS,'teacher_epoch':25,'teacher_seed':123460,'student_epoch':16,'student_seeds':SEEDS,
        'changed_components':['FIT teacher cell pool, with its deterministic bag sampling and OT recomputed by the same recipe'],
        'fixed':['response210 decoder and coefficient targets','teacher response64 projection and normalization','Family64 and PPI112','all teacher/student hyperparameters and seeds','control programs, deployed control predictor and shift','1427 donor values and inference scorer'],
        'selection':'mean TUNE PD over three paired student seeds; no checkpoint or hyperparameter search',
        'interpretation':'Conditional effect of teacher cell population at fixed restored response representation and targets; includes population-induced OT and bag-composition changes',
        'FIT_used_for_fitting':True,'TUNE_used_for_selection_only':True,'FIT_plus_TUNE_refit':False,'HOLD_response_truth_access_before_freeze':False,
        'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],'parent_viper':panel.read_json(PARENT/'cloud_results.ref.json')['snapshot'],
        'feature_hashes':protocol['feature_hashes'],'source_hashes':source_hashes,'old_atlas_sha256':ATLAS_HASH})


def _open_reader(genes):
    global _reader, _genes
    _reader=a.FastH5ADLoader(ATLAS).open();_genes=genes


def _read_rows(rows):
    # Limit each selection to avoid the loader's column-first whole-atlas path.
    assert len(rows)<=1024 and len(rows)/_reader.n_obs<=.1
    block=_reader.read_selected(row_idx=rows,gene_ids=_genes)
    assert not block.missing_gene_ids
    return block.values


def _parallel_blocks(pool,rows):
    pending=deque();cursor=0
    while cursor<len(rows) or pending:
        while cursor<len(rows) and len(pending)<8:
            end=min(cursor+1024,len(rows));pending.append((cursor,end,pool.submit(_read_rows,rows[cursor:end])));cursor=end
        start,end,future=pending.popleft()
        yield start,end,future.result()


def build_old_bags(args):
    a.readout.guard(); current,_,arrays,_=t.context(args)
    b=load(args.out/'response64_bags.npz')
    state=load(SOURCE/'sources/control_state.npz'); summary=load(SOURCE/'sources/matched_control_residuals.npz')
    lookup={str(c):i for i,c in enumerate(state['cell_ids'])}
    shared=np.array([lookup.get(str(c),-1) for c in b['fit_cell_ids']])
    old=np.flatnonzero(shared>=0)
    assert len(old)==197151 and len(shared)==202537
    cellids=b['fit_cell_ids'][old]; labels=b['fit_cell_labels'][old]
    fitstate=state['coefficients'][shared[old]].astype(np.float32)
    np.testing.assert_array_equal(fitstate,b['fit_control_states'][old])
    cm=state['split_labels'].astype(str)=='control'; controls=state['coefficients'][cm].astype(np.float32)
    assert len(controls)==10576
    both=np.concatenate([controls,fitstate]); white=a._whiten_on_controls(both,np.arange(len(both))<len(controls),ridge=1e-4)
    wc=torch.as_tensor(white[:len(controls)],device='cuda'); wf=torch.as_tensor(white[len(controls):],device='cuda')
    pt=torch.as_tensor(b['gene_to_response64'],device='cuda')
    with np.load(args.stack/'response_target_bundle.npz',allow_pickle=False) as z: genes=tuple(z['response_gene_ids'].astype(str))
    np.testing.assert_array_equal(summary['response_gene_ids'].astype(str),genes)
    projected=np.empty((len(old),64),np.float32)
    with a.FastH5ADLoader(ATLAS) as atlas:
        al={str(c):i for i,c in enumerate(atlas.obs_names)}
        rows=np.array([al[str(c)] for c in cellids]); control_rows=np.array([al[str(c)] for c in state['cell_ids'][cm]])
    with ProcessPoolExecutor(max_workers=4,mp_context=get_context('spawn'),initializer=_open_reader,initargs=(genes,)) as pool:
        for start,end,values in _parallel_blocks(pool,rows):
            projected[start:end]=(torch.as_tensor(values,device='cuda')@pt).cpu().numpy()
            if start%32768==0:print('OLD_FIT_PROJECTED',start,len(rows),flush=True)
        control_values=np.concatenate([values for _,_,values in _parallel_blocks(pool,control_rows)])
        # Keep the original one-call control matrix multiplication for parity.
        cp=torch.as_tensor(control_values,device='cuda')@pt
    save(args.out/'old_cell_projection_checkpoint.npz',projected=projected,control_projection=cp.cpu().numpy(),cell_ids=cellids)
    bags=np.zeros_like(b['bags']); masks=np.zeros_like(b['masks']); ids=np.full_like(b['cell_ids'],'')
    sl={str(p):i for i,p in enumerate(summary['perturbation_labels'])}; cfg=a.MatchedControlTransportConfig()
    counts=[]; shifts=[]; mean_errors=[]; ot_errors=[]; unchanged_errors=[]; unchanged=0
    for j,p in enumerate(current['perts']['fit']):
        ix=np.flatnonzero(labels==p); assert len(ix)>0
        cost=a._pairwise_squared_distances(wf[ix],wc)/20.
        plan=a._sinkhorn_plan(cost,torch.full((len(ix),),1./len(ix),device='cuda'),torch.full((len(wc),),1./len(wc),device='cuda'),cfg).plan
        matched=(plan/plan.sum(1,keepdim=True).clamp_min(1e-30))@cp
        anchor=torch.as_tensor(summary['matched_control_means'][sl[str(p)]],device='cuda')@pt
        shift=anchor-matched.mean(0); shifts.append(shift.cpu().numpy());ot_errors.append(float(shift.abs().max()))
        residual=torch.as_tensor(projected[ix],device='cuda')-matched-shift
        expected=torch.as_tensor(arrays['matched_current_fit'][j],device='cuda')@pt
        mean_errors.append(float((residual.mean(0)-expected).abs().max()))
        value=((residual.cpu().numpy()-b['response_mean'])/b['response_std']).astype(np.float32)
        keep=a._select_even_rows(np.arange(len(ix)),192)
        bags[j,:len(keep)]=value[keep];masks[j,:len(keep)]=True;ids[j,:len(keep)]=cellids[ix[keep]];counts.append(len(ix))
        if len(ix)==b['counts'][j]:
            np.testing.assert_array_equal(ids[j],b['cell_ids'][j]);np.testing.assert_array_equal(masks[j],b['masks'][j])
            unchanged_errors.append(float(abs(bags[j]-b['bags'][j]).max()));unchanged+=1
        if j%200==0:print('OLD_FIT_OT',j,'mean_error',max(mean_errors),'unchanged_bag_error',max(unchanged_errors,default=0.),flush=True)
    diagnostics={'old_FIT_cells':len(old),'restored_FIT_cells':len(shared),'added_cells':len(shared)-len(old),
        'old_bag_cells':int(masks.sum()),'restored_bag_cells':int(b['masks'].sum()),'unchanged_perturbations':unchanged,
        'old_OT_anchor_max_error':max(ot_errors),'old_projected_residual_mean_max_error':max(mean_errors),
        'unchanged_population_bag_max_error':max(unchanged_errors),'same_selected_cell_fraction':float(np.mean(ids[b['masks']]==b['cell_ids'][b['masks']])),
        'TUNE_expression_read':False,'HOLD_expression_read':False,'projection_reused_exactly':True,'normalization_reused_exactly':True,
        'control_refit':False,'targets_reused_exactly':True,'transport':cfg.model_dump(mode='json')}
    write(args.out/'cell_population_build.json',diagnostics)
    assert max(ot_errors)<.003 and max(mean_errors)<.003,diagnostics
    assert unchanged>0 and max(unchanged_errors)<.003,diagnostics
    save(args.out/'old_response64_bags.npz',bags=bags,masks=masks,cell_ids=ids,counts=np.asarray(counts),control_anchor_corrections=np.array(shifts),
         **{k:b[k] for k in ('response_basis','response_mean','response_std','gene_to_response64','coefficient_encoder')})
    print('OLD_BAGS_READY',json.dumps(diagnostics),flush=True)


def teacher(args):
    a.readout.guard();_,_,arrays,_=t.context(args);b=load(args.out/'old_response64_bags.npz');fam=load(args.out/'family.npz')
    f=arrays['rebuilt_fit'];mean=f.mean(0,keepdims=True);std=np.maximum(f.std(0,keepdims=True),1e-6)
    bundle=SimpleNamespace(identity={'fit':fam['family_fit']},bags_fit=b['bags'],masks_fit=b['masks'],coeff={'fit':f},
        coefficient_mean=mean,coefficient_std=std,decoder=arrays['decoder_rebuilt'],matched_fit=arrays['matched_restored_fit'])
    folder=args.out/'teachers/old_cells';folder.mkdir(parents=True)
    original_class=base.PrivilegedTeacher;original_epochs=base.TEACHER_EPOCHS;captured={}
    class ObservedTeacher(original_class):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs);self.observed_epoch=0;self.capture_pending=False
        def train(self,mode=True):
            result=super().train(mode)
            if mode:self.observed_epoch+=1;self.capture_pending=True
            elif getattr(self,'capture_pending',False):
                self.capture_pending=False
                if self.observed_epoch==25:
                    captured['state']={k:v.detach().cpu().clone() for k,v in self.state_dict().items()}
            return result
    base.PrivilegedTeacher=ObservedTeacher;base.TEACHER_EPOCHS=25
    try:_,_,metadata=base.teacher_bank(bundle,torch.device('cuda'))
    finally:base.PrivilegedTeacher=original_class;base.TEACHER_EPOCHS=original_epochs
    assert captured
    torch.save({'state_dict':captured['state'],'epoch':25},folder/'teacher.pt')
    model=base.PrivilegedTeacher(64,128).to('cuda');model.load_state_dict(captured['state']);model.eval()
    keys,pz=teacher_forward(model,fam,b);save(folder/'keys.npz',keys=keys)
    coeff=torch.as_tensor(f,device='cuda');mt=torch.as_tensor(mean,device='cuda');st=torch.as_tensor(std,device='cuda'); kt=torch.as_tensor(keys,device='cuda');pt=torch.as_tensor(pz,device='cuda')
    logits=kt@kt.T/.1;logits.fill_diagonal_(-1e9);retr=torch.softmax(logits,1)@coeff
    terms={'coefficient_MSE_standardized':float(F.mse_loss(pt,(coeff-mt)/st)),
        'decoded_gene_MSE':float(F.mse_loss((pt*st+mt)@torch.as_tensor(bundle.decoder.T,device='cuda'),torch.as_tensor(bundle.matched_fit,device='cuda'))),
        'retrieval_MSE_standardized':float(F.mse_loss((retr-mt)/st,(coeff-mt)/st)),
        'retrieval_corr_loss':float(1-base.rowcorr_t(retr,coeff).mean())}
    write(folder/'metadata.json',{'epoch':25,'checkpoint_sha256':base.sha(folder/'teacher.pt'),'keys_sha256':base.sha(folder/'keys.npz'),
        'original_function_metadata':metadata,'FIT_selected_return_ignored':True,'FIT_evaluation_terms':terms,
        'original_function_sha256':base.sha(Path(base.__file__))})
    print('OLD_TEACHER_READY',json.dumps(terms),flush=True)


@torch.no_grad()
def teacher_forward(model,fam,b):
    keys=[];pred=[]
    for st in range(0,1427,256):
        k,p=model(torch.as_tensor(fam['family_fit'][st:st+256],device='cuda'),torch.as_tensor(b['bags'][st:st+256],device='cuda'),torch.as_tensor(b['masks'][st:st+256],device='cuda'))
        keys.append(k);pred.append(p)
    return torch.cat(keys).cpu().numpy(),torch.cat(pred).cpu().numpy()


def variant_data(args,data,variant):
    return {**data,'keys':F.normalize(torch.as_tensor(load(args.out/'teachers'/variant/'keys.npz')['keys'],device='cuda'),dim=1)}


def students(args):
    a.readout.guard();_,truth,_,data=t.context(args)
    manifest={'files_sha256':{**data['hashes'],**{n:base.sha(args.out/n) for n in ('family.npz','response_targets.npz','response64_bags.npz','old_response64_bags.npz')}},
        'protocol':panel.read_json(args.out/'protocol.json'),'teacher_checkpoints':{v:panel.read_json(args.out/'teachers'/v/'metadata.json') for v in VARIANTS}}
    write(args.out/'input_manifest.json',manifest)
    parent={r['arm']:r for r in panel.read_json(PARENT/'tune_records.json')};rows=[]
    for variant in VARIANTS:
        d=variant_data(args,data,variant)
        for seed in SEEDS:
            model=gap.pinned.initialize('baseline',seed,d['device']);reused=variant=='restored_cells'
            if reused:
                source=PARENT/'arms'/f'teacher25_s{seed}';pr=parent[f'teacher25_s{seed}']
                assert base.sha(source/'model.pt')==pr['checkpoint_sha256']
                model.load_state_dict(torch.load(source/'model.pt',map_location='cuda',weights_only=False)['state_dict']);history=pr['history']
            else:
                opt=torch.optim.AdamW(model.parameters(),lr=base.LR,weight_decay=base.WD,fused=True);rng=torch.Generator(device='cuda').manual_seed(seed+29);history=[]
                for epoch in range(1,17):
                    model.train();order=torch.randperm(len(d['memory']),generator=rng,device='cuda')
                    for start in range(0,len(order),base.BATCH):
                        terms=a.learning.terms(model,d,'fit',{},order[start:start+base.BATCH]);assert torch.isfinite(terms[0])
                        opt.zero_grad(set_to_none=True);terms[0].backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);opt.step()
                    model.eval()
                    with torch.no_grad():history.append({'epoch':epoch,**{s:pop.numeric_terms(a.learning.terms(model,d,s,{})) for s in ('fit','tune')}})
            model.eval();pred,diag=pop.predict(model,d);name=f'{variant}_s{seed}';folder=args.out/'arms'/name;folder.mkdir(parents=True)
            for s in a.SPLITS:
                fields={k:v for k,v in pred[s].items() if s!='fit' or not k.startswith('gene_delta')};save(folder/(s+'.npz'),**fields)
                if reused:
                    expected=load(source/(s+'.npz'))
                    for k,v in fields.items():np.testing.assert_array_equal(v,expected[k])
            torch.save({'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},'seed':seed,'epoch':16},folder/'model.pt')
            with torch.no_grad():losses={s:pop.numeric_terms(a.learning.terms(model,d,s,{})) for s in ('fit','tune')}
            r={'arm':name,'variant':variant,'seed':seed,'teacher_epoch':25,'student_epoch':16,'student_retrained':True,'reused_student_checkpoint':reused,
               'tune_PD':float(panel.pearson_delta(pred['tune']['gene_delta'],truth['tune'])),
               'coefficient_row_correlation':{s:float(panel.pearson_rows(pred[s]['coefficients'],d['targets'][s].cpu().numpy()).mean()) for s in ('fit','tune')},
               'teacher_alignment_fit':float(F.cosine_similarity(torch.as_tensor(pred['fit']['student_query'],device='cuda'),d['keys'],dim=1).mean()),
               'teacher_alignment_tune':None,'collapse':a.frozen.collapse_statistics(model,d),'retrieval':diag,'loss_terms':losses,'history':history,
               'checkpoint_sha256':base.sha(folder/'model.pt'),'hold_prediction_sha256':base.sha(folder/'hold.npz'),
               'teacher_checkpoint_sha256':base.sha(args.out/'teachers'/variant/'teacher.pt'),'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],
               'input_manifest_sha256':base.sha(args.out/'input_manifest.json'),'changed_components':[] if reused else ['teacher FIT cell pool, induced OT and deterministic bag sampling; teacher and student retrained'],
               'legality':{'FIT_used_for_fitting':True,'TUNE_used_for_selection_only':True,'FIT_plus_TUNE_refit':False,'HOLD_response_truth_access_before_freeze':False}}
            rows.append(r);write(folder/'tune_result.json',r);print('POPULATION_TUNE',name,r['tune_PD'],flush=True)
    means={v:float(np.mean([r['tune_PD'] for r in rows if r['variant']==v])) for v in VARIANTS};selected=max(VARIANTS,key=lambda v:means[v])
    write(args.out/'tune_records.json',rows);write(args.out/'tune_freeze.json',{'mean_TUNE':means,'selected':selected,'all_predictions_frozen':True,
        'HOLD_truth_opened_for_new_arms':False,'prediction_hashes':{r['arm']:r['hold_prediction_sha256'] for r in rows}})
    print('POPULATION_FREEZE',means,selected,flush=True)


def evaluate(args):
    a.readout.guard();freeze=panel.read_json(args.out/'tune_freeze.json');rows=panel.read_json(args.out/'tune_records.json');truth=load(args.out/'labels/hold.npz')
    parent={r['arm']:r for r in panel.read_json(PARENT/'results.json')}
    for r in rows:
        p=args.out/'arms'/r['arm']/'hold.npz';assert base.sha(p)==freeze['prediction_hashes'][r['arm']];pred=load(p);np.testing.assert_array_equal(pred['perts'],truth['perts'])
        pd=float(panel.pearson_delta(pred['gene_delta'],truth['gene_delta']));old=float(panel.pearson_delta(pred['gene_delta'],truth['current_gene_delta']))
        r.update(step02_hold_PD=pd,step03_hold_PD=pd,original_current_truth_hold_PD=old,
            query_only_hold_PD=float(panel.pearson_delta(pred['gene_delta_q_only'],truth['gene_delta'])),selected_by_TUNE=r['variant']==freeze['selected'],
            delta_hold_vs_paired_restored=pd-parent[f"teacher25_s{r['seed']}"]['step03_hold_PD'],
            delta_hold_vs_paired_original_teacher=pd-parent[f"old_teacher_s{r['seed']}"]['step03_hold_PD'],
            original_gap_recovered_fraction=(old-gap.CURRENT)/(gap.HISTORICAL-gap.CURRENT))
        print('POPULATION_HOLD',r['arm'],r['tune_PD'],pd,r['delta_hold_vs_paired_restored'],flush=True)
    write(args.out/'results.json',rows)
    means={v:{'mean_TUNE':float(np.mean([r['tune_PD'] for r in rows if r['variant']==v])), 'mean_HOLD':float(np.mean([r['step03_hold_PD'] for r in rows if r['variant']==v]))} for v in VARIANTS}
    write(args.out/'summary.json',{'variants':means,'selected':freeze['selected'],
        'restored_minus_old_mean_HOLD':means['restored_cells']['mean_HOLD']-means['old_cells']['mean_HOLD'],
        'restored_minus_old_mean_TUNE':means['restored_cells']['mean_TUNE']-means['old_cells']['mean_TUNE']})
    lines=['| Arm | TUNE PD | Step02 HOLD | Step03 HOLD | Old truth HOLD | Delta vs restored |','|---|---:|---:|---:|---:|---:|']
    for r in rows:lines.append(f"| {r['arm']} | {r['tune_PD']:.9f} | {r['step02_hold_PD']:.9f} | {r['step03_hold_PD']:.9f} | {r['original_current_truth_hold_PD']:.9f} | {r['delta_hold_vs_paired_restored']:+.9f} |")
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
    fam=load(args.out/'family.npz')
    for variant in VARIANTS:
        b=load(args.out/('old_response64_bags.npz' if variant=='old_cells' else 'response64_bags.npz'));folder=args.out/'teachers'/variant
        model=base.PrivilegedTeacher(64,128).to('cuda');model.load_state_dict(torch.load(folder/'teacher.pt',map_location='cuda',weights_only=False)['state_dict']);model.eval()
        keys,_=teacher_forward(model,fam,b);saved=load(folder/'keys.npz')['keys'];np.testing.assert_array_equal(keys,saved);errors[variant+'/teacher_keys']=float(abs(keys-saved).max())
    write(args.out/'runner_verification.json',{'verified':True,'max_absolute_error':max(errors.values()),'errors':errors,'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID']})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','build_old_bags','teacher','students','evaluate','verify'));p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    a.readout.guard();globals()[args.phase](args)

if __name__=='__main__':main()
