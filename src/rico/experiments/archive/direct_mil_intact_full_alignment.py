"""Full restored-population and exact coefficient-encoder alignment of the locked GO model."""
from __future__ import annotations
import argparse,gc,os,shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from rico.experiments.archive import direct_mil_ppi_dedup_heads as h
d,c,s=h.d,h.c,h.s
MODE='full_population_aligned'
BASE='split_go_learned'
SEEDS=(123460,123461,123462)
REV='74918d786f42d8ebd4449af444209924d1e51614684fc1e7e34eb531685cb21f'
RUN='36387342869'


def restore(out):
    from viper.gcs import GcsProvider
    from viper.references import GcsStageResultSnapshotRef
    snap=GcsStageResultSnapshotRef(kind='gcs',bucket=s.a.BUCKET,prefix='viper',owner='pvd232',workspace='rico_rebuild',revision=REV)
    provider=GcsProvider(out,s.a.BUCKET);manifest={x.path:x for x in provider.list_files(snap)}
    prefix=f'experiments/direct_mil_press_graph/{RUN}/'
    wanted=['parent/fixed/'+n for n in ('response_targets.npz','decoder.npz','shifts.npz')]
    wanted+=['parent/labels/'+v+'.npz' for v in d.SPLITS]
    wanted+=['parent/archive/36304741914/teacher_inputs.npz','results.json','source_registry.json','prediction_freeze.json','runner_verification.json']
    wanted+=['identities/'+BASE+'/'+n for n in ('identity.npz','metadata.json')]
    wanted+=['teachers/'+BASE+'/'+n for n in ('teacher.pt','keys.npz','metadata.json')]
    wanted+=[f'arms/{BASE}_e16_s{seed}/{n}' for seed in SEEDS for n in ('model.pt','fit.npz','tune.npz','hold.npz')]
    cache=Path('/home/machina/rico-controlstate-stopping-experiment/direct_mil_split_prior_probe')/(RUN+'-1')
    def one(rel):
        entry=manifest[prefix+rel];dst=out/'source'/rel;dst.parent.mkdir(parents=True,exist_ok=True)
        if (cache/rel).exists() and c.base.sha(cache/rel)==entry.sha256:shutil.copyfile(cache/rel,dst)
        else:provider.fetch_to_path(provider.file_ref(snap,entry.path),entry,dst)
        assert c.base.sha(dst)==entry.sha256
        return {'relative_path':str(dst.relative_to(out)),'sha256':entry.sha256,'viper_path':entry.path}
    with ThreadPoolExecutor(max_workers=6) as pool:receipts=list(pool.map(one,wanted))
    c.write(out/'source_receipts.json',{'snapshot':snap.model_dump(mode='json'),'files':receipts})
    shutil.copytree(out/'source/parent',out/'parent')
    for mode in (BASE,MODE):
        shutil.copytree(out/'source/identities'/BASE,out/'identities'/mode)
    shutil.copytree(out/'source/teachers'/BASE,out/'teachers'/BASE)


def data(out,mode):
    z=c.load(out/'identities'/mode/'identity.npz');r=c.load(out/'parent/fixed/response_targets.npz')
    tensor=lambda x:torch.as_tensor(x,device='cuda')
    ident={v:tensor(z['identity_'+v]) for v in d.SPLITS}
    return {'device':torch.device('cuda'),'legacy':ident,'student_features':ident,'similarity':ident,
      'perts':{v:z['perts_'+v] for v in d.SPLITS},'keys':F.normalize(tensor(c.load(out/'teachers'/mode/'keys.npz')['keys']),dim=1),
      'teacher_tune':None,'memory':tensor(r['rebuilt_fit']),'targets':{v:tensor(r['rebuilt_'+v]) for v in ('fit','tune')},
      'decoder':c.load(out/'parent/fixed/decoder.npz')['decoder'],'shifts':c.load(out/'parent/fixed/shifts.npz'),
      'hashes':{**{n:c.base.sha(out/'parent/fixed'/n) for n in ('response_targets.npz','decoder.npz','shifts.npz')},
        'active_identity':c.base.sha(out/'identities'/mode/'identity.npz'),'active_teacher':c.base.sha(out/'teachers'/mode/'teacher.pt'),
        'active_keys':c.base.sha(out/'teachers'/mode/'keys.npz'),'teacher_inputs':c.base.sha(out/('aligned_teacher_inputs.npz' if mode==MODE else 'parent/archive/36304741914/teacher_inputs.npz'))}}


def initialize(out,seed):
    model=h.Student(176,seed,True)
    scalar=c.panel.read_json(out/'identities'/BASE/'metadata.json')['interaction_scalar']
    with torch.no_grad():model.student.body[0].weight[:,64:].div_(scalar)
    return model


def baseline_replay(out):
    ctx=data(out,BASE);rows=[]
    saved=c.panel.read_json(out/'source/results.json')
    for seed in SEEDS:
        folder=out/'source/arms'/f'{BASE}_e16_s{seed}'
        model=initialize(out,seed);model.load_state_dict(torch.load(folder/'model.pt',map_location='cuda',weights_only=True)['state_dict']);model.eval()
        pred,_=s.predict(model,ctx,.2,4.)
        for v in d.SPLITS:
            for k,value in c.load(folder/(v+'.npz')).items():np.testing.assert_array_equal(pred[v][k],value)
        r=next(r for r in saved if r['arm']==folder.name)
        assert c.base.sha(folder/'hold.npz')==r['hold_prediction_sha256']
        rows.append({'seed':seed,'TUNE':r['tune_PD'],'HOLD':r['step03_hold_PD'],'prediction_sha256':r['hold_prediction_sha256']})
    c.write(out/'baseline_replay.json',{'maximum_absolute_error':0.,'rows':rows})


def restore_population(out):
    from viper.gcs import GcsProvider
    from viper.references import GcsStageResultSnapshotRef
    pin=c.panel.read_json('configs/frozen_direct_mil_modern_family_candidate_2026-09-27.json')
    snap=GcsStageResultSnapshotRef(**pin['viper']);provider=GcsProvider(out,s.a.BUCKET)
    manifest={e.path:e for e in provider.list_files(snap)}
    path='experiments/direct_mil_press_graph/36307344349/response64_bags.npz'
    entry=manifest[path];assert entry.sha256=='987d921e0448048f24e0add3fe7c78c564ab35cd2e839356a3155689d0521d59'
    dst=out/'restored_population.npz';provider.fetch_to_path(provider.file_ref(snap,path),entry,dst)
    assert c.base.sha(dst)==entry.sha256
    c.write(out/'population_source_receipt.json',{'snapshot':pin['viper'],'path':path,'sha256':entry.sha256,
      'used':'Restored FIT cell IDs, labels, frozen control-program states and deterministic sampled IDs. Old response bags/projection NOT used.'})


def build_cells(out, *, capture_full=False):
    import h5py
    from anndata.io import read_elem
    from rico.config import MatchedControlTransportConfig
    from rico.domain.transport_residuals import _whiten_on_controls,_pairwise_squared_distances,_sinkhorn_plan
    from rico.data.fast_h5ad import FastH5ADLoader
    raw=Path('/home/machina/rico-controlstate-stopping-experiment/direct_mil_crossfit/work_v1/raw')
    hashes={'control_state.npz':'abb27ebd81bc8655b9f6b1255f96997295506dfa60218aceec375073ed6844c3',
      'matched_control_residuals.npz':'56c2749b6830b7b5c61da7db21253543c01990b1eeb5e90a01db144d0faee091',
      'historical_atlas.h5ad':'51d6c7ecb349d34ec4c0e1bfb44a6d832e4113b26f46a319fc7993c028a5f060',
      'current_atlas.h5ad':'9438ee7004c2f68b2bdeb98a6216b5218a89417d4d95cddce431aaca2f74b45b'}
    for name,digest in hashes.items():assert c.base.sha(raw/name)==digest,name
    c.write(out/'raw_source_receipts.json',{'files':{n:{'path':str(raw/n),'sha256':v} for n,v in hashes.items()},
      'historical_atlas_url':'https://huggingface.co/datasets/pvd232/k562-gwps-raw/resolve/c4c0363249c7770a1e3e0bd4cfcf9cc51f5f09ee/k562_gwps_essential_atlas_slim.h5ad',
      'current_atlas_gcs':'gs://mantra-mlfg-prod-uscentral1-8e7a/rico_gap_inputs/20260926/truth_audit/K562_essential_slim_log1p.h5ad',
      'control_source_gcs_prefix':'gs://mantra-mlfg-prod-uscentral1-8e7a/rico_gap_inputs/20260927/aligned_population/'})
    saved=c.load(out/'restored_population.npz');a=c.load(out/'parent/fixed/response_targets.npz')
    state=c.load(raw/'control_state.npz');summary=c.load(raw/'matched_control_residuals.npz')
    ident=c.load(out/'identities'/MODE/'identity.npz');perts=ident['perts_fit'];genes=c.load(out/'parent/labels/fit.npz')['response_gene_ids'].astype(str)
    np.testing.assert_array_equal(genes,summary['response_gene_ids'].astype(str))
    _,singular,vh=np.linalg.svd(a['rebuilt_fit'].astype(np.float64),full_matrices=False)
    basis=vh[:64].T.astype(np.float32);encoder=a['projection_rebuilt'];mapping=(encoder@basis).astype(np.float32)
    np.testing.assert_allclose(c.pop.projector(a['decoder_rebuilt']).cpu().numpy(),encoder,rtol=0,atol=1e-6)
    response=a['rebuilt_fit']@basis;mean=response.mean(0,keepdims=True);std=np.maximum(response.std(0,keepdims=True),1e-6)
    pt=torch.as_tensor(mapping,device='cuda')
    if capture_full:full_pt=torch.as_tensor(encoder,device='cuda')
    with h5py.File(raw/'historical_atlas.h5ad','r') as f:obs=read_elem(f['obs']);var=read_elem(f['var'])
    selected=np.flatnonzero(obs['gene'].astype(str).isin(set(perts)).to_numpy()&obs['qc_pass_minimal'].to_numpy(bool))
    ids=np.asarray(obs.index[selected],dtype=str);labels=np.asarray(obs.iloc[selected]['gene'],dtype=str)
    assert len(ids)==202537 and len(set(ids))==202537
    np.testing.assert_array_equal(ids,saved['fit_cell_ids']);np.testing.assert_array_equal(labels,saved['fit_cell_labels'])
    lookup={str(g):i for i,g in enumerate(var['gene_id'])};gi=np.array([lookup[g] for g in genes])
    projected=np.empty((len(ids),64),np.float32)
    if capture_full:
        full_projected=np.empty((len(ids),210),np.float32)
        all_residual64=np.empty_like(projected);all_coeff210=np.empty_like(full_projected)
    with h5py.File(raw/'historical_atlas.h5ad','r') as f:
        for start in range(0,len(ids),1024):
            end=min(start+1024,len(ids));block=np.asarray(f['X'][selected[start:end],:],np.float32)[:,gi]
            projected[start:end]=(torch.as_tensor(block,device='cuda')@pt).cpu().numpy()
            if capture_full:full_projected[start:end]=(torch.as_tensor(block,device='cuda')@full_pt).cpu().numpy()
            if start%32768==0:print('RESTORED_FIT_PROJECTED',start,len(ids),flush=True)
    mask=state['split_labels'].astype(str)=='control';controls=state['coefficients'][mask];assert len(controls)==10576
    both=np.concatenate([controls,saved['fit_control_states']]);white=_whiten_on_controls(both,np.arange(len(both))<len(controls),ridge=1e-4)
    wc=torch.as_tensor(white[:len(controls)],device='cuda');wf=torch.as_tensor(white[len(controls):],device='cuda')
    with h5py.File(raw/'current_atlas.h5ad','r') as f:co=read_elem(f['obs'])
    lookup={str(cid):i for i,cid in enumerate(co.index)};rows=np.array([lookup[str(cid)] for cid in state['cell_ids'][mask]])
    with FastH5ADLoader(raw/'current_atlas.h5ad') as atlas:cv=atlas.read_selected(row_idx=rows,gene_ids=tuple(genes)).values
    cp=torch.as_tensor(cv,device='cuda')@pt;sl={str(p):i for i,p in enumerate(summary['perturbation_labels'])};cfg=MatchedControlTransportConfig()
    if capture_full:full_cp=torch.as_tensor(cv,device='cuda')@full_pt;full_errors=[]
    bags=np.zeros((1427,192,64),np.float32);masks=np.zeros((1427,192),bool);bagids=np.full_like(saved['cell_ids'],'')
    errors=[];counts=[];anchors=[]
    for j,p in enumerate(perts):
        ix=np.flatnonzero(labels==p);cost=_pairwise_squared_distances(wf[ix],wc)/20.
        tm=torch.full((len(ix),),1./len(ix),device='cuda');cm=torch.full((len(wc),),1./len(wc),device='cuda')
        plan=_sinkhorn_plan(cost,tm,cm,cfg).plan;matched=(plan/plan.sum(1,keepdim=True).clamp_min(1e-30))@cp
        anchor=torch.as_tensor(summary['matched_control_means'][sl[str(p)]],device='cuda')@pt
        correction=anchor-matched.mean(0);residual=torch.as_tensor(projected[ix],device='cuda')-matched-correction
        if capture_full:
            full_matched=(plan/plan.sum(1,keepdim=True).clamp_min(1e-30))@full_cp
            full_anchor=torch.as_tensor(summary['matched_control_means'][sl[str(p)]],device='cuda')@full_pt
            full_residual=torch.as_tensor(full_projected[ix],device='cuda')-full_matched-(full_anchor-full_matched.mean(0))
            all_residual64[ix]=residual.cpu().numpy();all_coeff210[ix]=full_residual.cpu().numpy()
            full_errors.append(float(abs(full_residual.mean(0)-torch.as_tensor(a['rebuilt_fit'][j],device='cuda')).max()))
        expected=torch.as_tensor(response[j],device='cuda');errors.append(float(abs(residual.mean(0)-expected).max()))
        chosen=c.a._select_even_rows(np.arange(len(ix)),192);n=len(chosen)
        bags[j,:n]=((residual.cpu().numpy()[chosen]-mean)/std).astype(np.float32);masks[j,:n]=True;bagids[j,:n]=ids[ix[chosen]]
        counts.append(len(ix));anchors.append(correction.cpu().numpy())
        if j%200==0:print('RESTORED_FIT_MATCHED',j,'coefficient_mean_error',max(errors),flush=True)
    assert max(errors)<.003,max(errors)
    np.testing.assert_array_equal(masks,saved['masks']);np.testing.assert_array_equal(bagids,saved['cell_ids'])
    if capture_full:
        known=set(state['cell_ids'].astype(str));restored=np.array([cid not in known for cid in ids])
        assert int(restored.sum())==5386
        assert max(full_errors)<.003,max(full_errors)
        c.save(out/'full_FIT_cells.npz',coefficients210=all_coeff210,residual64=all_residual64,
          cell_ids=ids,labels=labels,restored=restored,perts_fit=perts,coefficient_encoder=encoder,
          maximum_coefficient_mean_error=np.array(max(full_errors)))
        print('FULL_FIT_210_READY',all_coeff210.shape,'mean_error',max(full_errors),flush=True)
    c.save(out/'aligned_teacher_inputs.npz',new_bags=bags,masks=masks,cell_ids=bagids,counts=np.array(counts),
      perts_fit=perts,fit_cell_ids=ids,fit_cell_labels=labels,coefficient_encoder=encoder,response_basis=basis,new_projection=mapping,
      new_mean=mean,new_std=std,singular_values=singular,control_anchor_corrections=np.array(anchors))
    c.write(out/'cell_build.json',{'FIT_population':202537,'previous_teacher_population':197151,'restored_cells':5386,
      'sampled_FIT_cells':int(masks.sum()),'max_cells_per_perturbation':192,'controls':10576,
      'maximum_projected_perturbation_mean_error':max(errors),'TUNE_HOLD_treated_expression_read':False,
      'response_encoder':'Exact saved projection_rebuilt: gene-centered decoder ridge .001, shared with donor coefficient encoding',
      'matching':'Frozen cell control states and control pool; recomputed OT, anchored to approved matched-control means',
      'normalization':'Rebuilt FIT perturbation coefficient projected moments; padding excluded from fitting and zeroed',
      'control_predictor_refitted':False,'gene_shift_refitted':False,'transport':cfg.model_dump(mode='json')})


def check_frame(out):
    x=c.load(out/'aligned_teacher_inputs.npz');r=c.load(out/'parent/fixed/response_targets.npz')
    assert x['new_bags'].shape==(1427,192,64) and len(x['fit_cell_ids'])==202537
    assert x['counts'].sum()==202537 and np.all(x['new_bags'][~x['masks']]==0) and np.isfinite(x['new_bags']).all()
    np.testing.assert_array_equal(x['coefficient_encoder'],r['projection_rebuilt'])
    np.testing.assert_array_equal(r['decoder_rebuilt'],c.load(out/'parent/fixed/decoder.npz')['decoder'])
    _,_,vh=np.linalg.svd(r['rebuilt_fit'].astype(np.float64),full_matrices=False);basis=vh[:64].T.astype(np.float32)
    response=r['rebuilt_fit']@basis
    for key,value in {'response_basis':basis,'new_projection':r['projection_rebuilt']@basis,
      'new_mean':response.mean(0,keepdims=True),'new_std':np.maximum(response.std(0,keepdims=True),1e-6)}.items():np.testing.assert_array_equal(x[key],value)
    c.write(out/'frame_contract.json',{'all_response_dependents_use_restored_FIT_population':True,'FIT_cells':202537,
      'teacher_input_width':64,'teacher_target_width':210,'one_coefficient_encoder':True,'mean_projection_verified':True,
      'FIT_only_fitting':True,'FIT_plus_TUNE_refit':False,'control_contract_preserved':True,
      'shared_biological_identity':'Same GO/gene-family/CORUM64 + intact interaction112 for teacher/student/similarity; already fitted against rebuilt response coefficients',
      'teacher_inputs_sha256':c.base.sha(out/'aligned_teacher_inputs.npz'),'cell_build':c.panel.read_json(out/'cell_build.json')})


def prepare(args):
    s.a.b.guard();args.out.mkdir(parents=True,exist_ok=False);(args.out/'code').mkdir()
    restore(args.out);baseline_replay(args.out);restore_population(args.out);build_cells(args.out);check_frame(args.out)
    c.write(args.out/'protocol.json',{'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],'parent_run':RUN,'parent_revision':REV,
      'intervention':'Restore teacher FIT cells to202537; use exact donor coefficient encoder, rebuilt projection/statistics/targets; retrain teacher and student.',
      'fixed':'Shared GO identity, max192 cells deterministically resampled from restored population,64-D cell input, teacher/student losses, teacher25/student16, all1427 donors, scorerT0.2/family4, controls/ctrl19/shift, output basis and donor values.',
      'seeds':SEEDS,'FIT_only_fitting':True,'FIT_plus_TUNE_refit':False,'HOLD_guided_development_selection':True,'HOLD_is_independent_test':False,
      'no_old_student_prediction_targets':True,'no_hyperparameter_sweep':True,'baseline_exact_replay_required':True})


def train(args):
    d.train_teacher(args.out,MODE,response_frame='rebuilt',teacher_inputs_path=args.out/'aligned_teacher_inputs.npz')
    rows=[]
    for seed in SEEDS:
        c.base.seed_all(seed);ctx=data(args.out,MODE);model=initialize(args.out,seed)
        opt=torch.optim.AdamW(model.parameters(),lr=c.base.LR,weight_decay=c.base.WD,fused=True)
        gen=torch.Generator(device='cuda').manual_seed(seed+29);history=[]
        for epoch in range(1,17):
            model.train();order=torch.randperm(d.NF,generator=gen,device='cuda')
            for start in range(0,d.NF,c.base.BATCH):
                terms=c.a.learning.terms(model,ctx,'fit',{},order[start:start+c.base.BATCH]);loss=terms[0]+model.anchor_loss();assert torch.isfinite(loss)
                opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),c.base.GRAD_CLIP,error_if_nonfinite=True);opt.step()
            model.eval()
            with torch.no_grad():history.append({'epoch':epoch,'similarity_anchor_loss':float(model.anchor_loss()),**{v:c.pop.numeric_terms(c.a.learning.terms(model,ctx,v,{})) for v in ('fit','tune')}})
        row=d.record(args,model,ctx,MODE,seed,16,history)
        row.update(changed_components=['teacher_FIT_cell_population','teacher_exact_donor_encoder','teacher_response_frame','teacher_keys','retrained_student_and_metric'],biological_identity_changed=False,cell_population_changed=True)
        rows.append(row);del model,opt,ctx;gc.collect();torch.cuda.empty_cache()
    c.write(args.out/'metrics_before_HOLD.json',rows)
    c.write(args.out/'prediction_freeze.json',{'all_predictions_frozen':True,'HOLD_truth_opened_for_new_predictions':False,'prediction_hashes':{r['arm']:r['hold_prediction_sha256'] for r in rows}})


def evaluate(args):
    d.evaluate(args)
    rows=c.panel.read_json(args.out/'results.json');base={r['seed']:r for r in c.panel.read_json(args.out/'baseline_replay.json')['rows']}
    for r in rows:
        r.update(delta_HOLD=r['step03_hold_PD']-base[r['seed']]['HOLD'],delta_TUNE=r['tune_PD']-base[r['seed']]['TUNE'])
    c.write(args.out/'results.json',rows)
    c.write(args.out/'summary.json',{'baseline_mean_HOLD':float(np.mean([r['HOLD'] for r in base.values()])),
      'aligned_mean_HOLD':float(np.mean([r['step03_hold_PD'] for r in rows])),
      'mean_delta_HOLD':float(np.mean([r['delta_HOLD'] for r in rows])),'mean_delta_TUNE':float(np.mean([r['delta_TUNE'] for r in rows])),
      'rows':[{k:r[k] for k in ('seed','tune_PD','step03_hold_PD','delta_TUNE','delta_HOLD')} for r in rows]})


def verify(args):
    baseline_replay(args.out);check_frame(args.out)
    x=c.load(args.out/'aligned_teacher_inputs.npz');ident=c.load(args.out/'identities'/MODE/'identity.npz')
    teacher=c.base.PrivilegedTeacher(176,128).cuda();teacher.load_state_dict(torch.load(args.out/'teachers'/MODE/'teacher.pt',map_location='cuda',weights_only=True)['state_dict']);teacher.eval()
    keys,_=c.tp.teacher_forward(teacher,{'family_fit':ident['identity_fit']},{'bags':x['new_bags'],'masks':x['masks']})
    np.testing.assert_array_equal(keys,c.load(args.out/'teachers'/MODE/'keys.npz')['keys'])
    ctx=data(args.out,MODE)
    for row in c.panel.read_json(args.out/'results.json'):
        folder=args.out/'arms'/row['arm'];model=initialize(args.out,row['seed']);model.load_state_dict(torch.load(folder/'model.pt',map_location='cuda',weights_only=True)['state_dict']);model.eval()
        pred,_=s.predict(model,ctx,.2,4.)
        for v in d.SPLITS:
            for k,value in c.load(folder/(v+'.npz')).items():np.testing.assert_array_equal(pred[v][k],value)
    c.write(args.out/'runner_verification.json',{'verified':True,'maximum_absolute_error':0.,'all_completed_HOLD_arms_reported':True,'baseline_all_three_seeds_exact':True,'teacher_keys_exact':True,'aligned_predictions_exact':True})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','train','evaluate','verify'));p.add_argument('--out',required=True,type=Path);args=p.parse_args()
    c.base.seed_all(123460);d.PRESERVE_QUERY_CORE=True;c.a.frozen.representations=h.representations
    {'prepare':prepare,'train':train,'evaluate':evaluate,'verify':verify}[args.phase](args)
if __name__=='__main__':main()
