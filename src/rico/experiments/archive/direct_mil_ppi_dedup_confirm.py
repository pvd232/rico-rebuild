"""Paired-seed confirmation and bounded calibration of single-PPI shared identities."""
from __future__ import annotations
import argparse,gc,os,shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from rico.experiments.archive import direct_mil_ppi_dedup_sequence as coordinate
from rico.experiments.archive import direct_mil_ppi_dedup_teacher_head as th
h,d,c,s,r=coordinate.h,coordinate.d,coordinate.c,coordinate.s,coordinate.r
SEEDS=(123460,123461,123462)
EPOCHS=(14,16,18)
GRID=((.2,4.),(.25,4.),(.2,5.),(.25,5.))
SPECS={
 'full_basis_learned':{'run':'36369314698','revision':'19b3c0beb68dde0bd8ee9338f2d317c46b19065f5890f8f2aff37bd332687f4d','mode':'residual1_basis_learned','teacher':'full'},
 'core_basis_learned':{'run':'36369599923','revision':'c0f1ff6323c3a8a4af824140577f9557d5b4627ea3041e6c35af5be0f6fd9aab','mode':'residual1_basis_learned','teacher':'core'},
}
ROOT_HOLD={123460:.5904459244526614,123461:.5866792616859974,123462:.5857409167691175}
TUNE_FLOOR=.3643060664814719-.005


def restore(out):
    from viper.gcs import GcsProvider
    from viper.references import GcsStageResultSnapshotRef
    provider=GcsProvider(out,s.a.BUCKET);receipts=[]
    for label,spec in SPECS.items():
        snap=GcsStageResultSnapshotRef(kind='gcs',bucket=s.a.BUCKET,prefix='viper',owner='pvd232',workspace='rico_rebuild',revision=spec['revision']);manifest={v.path:v for v in provider.list_files(snap)};mode=spec['mode']
        files=[f'identities/{mode}/{n}' for n in ('identity.npz','metadata.json','residual_transform.npz')]
        files += [f'teachers/{mode}/{n}' for n in ('teacher.pt','keys.npz','metadata.json')]
        files += [f'arms/{mode}_e16_s123460/{n}' for n in ('model.pt','fit.npz','tune.npz','hold.npz')]
        def one(rel):
            item=manifest[f"experiments/direct_mil_press_graph/{spec['run']}/{rel}"];dst=out/'screen_sources'/label/rel;dst.parent.mkdir(parents=True,exist_ok=True)
            provider.fetch_to_path(provider.file_ref(snap,item.path),item,dst);assert c.base.sha(dst)==item.sha256
            return {'path':str(dst.relative_to(out)),'source':item.path,'sha256':item.sha256,'bytes':item.bytes,'snapshot':snap.model_dump(mode='json')}
        with ThreadPoolExecutor(max_workers=6) as pool:receipts.extend(pool.map(one,files))
    c.write(out/'screen_source_receipts.json',receipts)


def build_identities(out,write=True):
    if write:restore(out)
    parts,frame=d.primitive_blocks(out);coeff=c.load(out/'parent/fixed/response_targets.npz')['rebuilt_fit']
    family,_=r.fit_identity(parts,frame,coeff,r.ORIGINAL_PENALTIES);identity,_=r.residual_identity(family,parts,1.)
    result={};metas={}
    for label,spec in SPECS.items():
        source=out/'screen_sources'/label;old=source/'identities'/spec['mode'];z=c.load(old/'identity.npz')
        for v in d.SPLITS:np.testing.assert_array_equal(identity[v],z['identity_'+v])
        result[label]=identity
        if write:
            shutil.copytree(old,out/'identities'/label);shutil.copytree(source/'teachers'/spec['mode'],out/'teachers'/label)
            meta=c.panel.read_json(old/'metadata.json');meta.update(mode=label,screen_source=spec,identity_rebuilt_from_primitive_arrays_exactly=True);metas[label]=meta;c.write(out/'identities'/label/'metadata.json',meta)
    if write:
        c.write(out/'source_registry.json',{'variants':metas,'physical_PPI_source_count_per_identity':1,'scope':'One physical-PPI source within shared biological identity; original controls/response paths fixed.','old_biological_model_predictions_used_as_targets':False,'sequence_sources_used':False,'primitive_provenance':c.panel.read_json(out/'family_build_original.json')})
        c.write(out/'family_builder_replay.json',{'maximum_absolute_error':0.,'same_common_identity_for_both_teacher_heads':True})
    return result


def data(out,label):
    ctx=coordinate.data(out,label);ctx['hashes']['screen_sources']=c.base.sha(out/'screen_source_receipts.json');return ctx


def teacher_replay(out):
    inp=c.load(out/'parent/archive/36304741914/teacher_inputs.npz');errors={}
    for label,spec in SPECS.items():
        z=c.load(out/'identities'/label/'identity.npz');cls=th.CoreTeacher if spec['teacher']=='core' else th.BASE_TEACHER
        model=cls(176,128).cuda();model.load_state_dict(torch.load(out/'teachers'/label/'teacher.pt',map_location='cuda',weights_only=False)['state_dict']);model.eval()
        keys,_=c.tp.teacher_forward(model,{'family_fit':z['identity_fit']},{'bags':inp['old_bags'],'masks':inp['masks']});np.testing.assert_array_equal(keys,c.load(out/'teachers'/label/'keys.npz')['keys']);errors[label]=0.
    return errors


def prepare(args):
    d.prepare(args);errors=teacher_replay(args.out)
    for label,spec in SPECS.items():
        ctx=data(args.out,label);folder=args.out/'screen_sources'/label/'arms'/f"{spec['mode']}_e16_s123460"
        model=coordinate.initialize(176,123460);model.load_state_dict(torch.load(folder/'model.pt',map_location='cuda',weights_only=False)['state_dict']);model.eval();pred,_=s.predict(model,ctx,.2,4.)
        for v in d.SPLITS:
            for k,x in c.load(folder/(v+'.npz')).items():np.testing.assert_array_equal(pred[v][k],x)
    p=c.panel.read_json(args.out/'protocol.json');p.update(recipes=SPECS,seeds=SEEDS,epochs=EPOCHS,epoch16_scorer_grid=GRID,
        selection='User-authorized HOLD development selection. Compare same configuration over all3 seeds; TUNE broad floor only. Equal-weight3-seed prediction average reported separately, never confused with mean score.',
        TUNE_floor=TUNE_FLOOR,teachers_retrained=False,student_initializer='Exact affine coordinate correction from prior probe. No pretrained model parameters used to initialize training.',
        same_canonical_recipe_exact_retraining_gate=True,checkpoint_refinement='Fixed14/16/18; scorer2x2 only at16. No seed-specific checkpoint or scorer choices.',
        ensemble='Equal1/3 arithmetic mean of coefficient predictions, then the fixed decoder/control shift. All ensemble predictions frozen before HOLD scoring.',
        teacher_replay_errors=errors)
    c.write(args.out/'protocol.json',p)


def checkpoint(out,label,seed,epoch):return out/'checkpoints'/label/f's{seed}'/f'e{epoch}'/'model.pt'


def record(args,model,ctx,label,seed,epoch,temp,weight,history):
    config=f'{label}_e{epoch}_t{int(temp*100)}_f{int(weight)}';arm=f'{config}_s{seed}';folder=args.out/'arms'/arm;folder.mkdir(parents=True)
    pred,diag=s.predict(model,ctx,temp,weight)
    for v in d.SPLITS:c.save(folder/(v+'.npz'),**pred[v])
    with torch.no_grad():losses={v:c.pop.numeric_terms(c.a.learning.terms(model,ctx,v,{})) for v in ('fit','tune')}
    row={'arm':arm,'config':config,'mode':label,'seed':seed,'ensemble':False,'student_epoch':epoch,'temperature':temp,'family_weight':weight,
        'tune_PD':float(c.panel.pearson_delta(pred['tune']['gene_delta'],c.load(args.out/'parent/labels/tune.npz')['gene_delta'])),
        'coefficient_row_correlation':{v:float(c.panel.pearson_rows(pred[v]['coefficients'],ctx['targets'][v].cpu().numpy()).mean()) for v in ('fit','tune')},
        'teacher_alignment_fit':float(F.cosine_similarity(torch.as_tensor(pred['fit']['student_query'],device='cuda'),ctx['keys'],dim=1).mean()),'teacher_alignment_tune':None,
        'collapse':c.a.frozen.collapse_statistics(model,ctx),'retrieval':diag,'loss_terms':losses,'similarity_anchor_loss':float(model.anchor_loss()),'history':history.copy(),
        'checkpoint':str(checkpoint(args.out,label,seed,epoch).relative_to(args.out)),'checkpoint_sha256':c.base.sha(checkpoint(args.out,label,seed,epoch)),
        'hold_prediction_sha256':c.base.sha(folder/'hold.npz'),'input_artifact_hashes':ctx['hashes'],'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],
        'changed_components':['single_PPI_common_identity','affine_corrected_initialization','learned_similarity_head','teacher_'+SPECS[label]['teacher'],'checkpoint_and_inference_scorer_refinement'],
        'training_temperature':.2,'training_family_weight':4.,'training_scoring_matches_inference':temp==.2 and weight==4.,'PPI_deduplicated':True,'student_retrained':True,'teacher_retrained':False,
        'legality':{'FIT_used_for_parameter_fitting':True,'TUNE_used_for_parameter_fitting':False,'HOLD_used_for_parameter_fitting':False,'FIT_plus_TUNE_refit':False,'HOLD_used_for_selection':True,'HOLD_is_independent_test':False}}
    c.write(folder/'metrics_before_HOLD.json',row);print('CONFIRM_TUNE',arm,row['tune_PD'],flush=True);return row


def ensemble_prediction(args,members,write=True):
    first=members[0];ctx=data(args.out,first['mode']);pred={};diag={}
    for split in d.SPLITS:
        arrays=[c.load(args.out/'arms'/v['arm']/(split+'.npz')) for v in members]
        z={'perts':arrays[0]['perts'],'coefficients':np.stack([x['coefficients'] for x in arrays]).mean(0),'coefficients_q_only':np.stack([x['coefficients_q_only'] for x in arrays]).mean(0)}
        if split!='fit':z.update(gene_delta=np.asarray(z['coefficients']@ctx['decoder'].T+ctx['shifts'][split],np.float32),gene_delta_q_only=np.asarray(z['coefficients_q_only']@ctx['decoder'].T+ctx['shifts'][split],np.float32))
        weights=[]
        with torch.no_grad():
            for member,a in zip(members,arrays):
                fit=c.load(args.out/'arms'/member['arm']/'fit.npz');q=torch.as_tensor(a['student_query'],device='cuda');x=torch.as_tensor(a['identity_z'],device='cuda');xf=torch.as_tensor(fit['identity_z'],device='cuda')
                logits=F.normalize(q,dim=1)@ctx['keys'].T/first['temperature']+first['family_weight']*(F.normalize(x,dim=1)@F.normalize(xf,dim=1).T)
                if split=='fit':logits.fill_diagonal_(-torch.inf)
                weights.append(logits.softmax(1))
            w=torch.stack(weights).mean(0);entropy=-(w*w.clamp_min(1e-30).log()).sum(1)
            diag[split]={'mean_entropy':float(entropy.mean()),'mean_effective_donors_entropy':float(entropy.exp().mean()),'mean_effective_donors_simpson':float((1/w.square().sum(1)).mean()),'mean_top1_mass':float(w.max(1).values.mean()),'mean_top10_mass':float(w.topk(10,dim=1).values.sum(1).mean()),
                'member_logit_contributions':{str(v['seed']):{k:x for k,x in v['retrieval'][split].items() if 'logit' in k} for v in members},'note':'Donor statistics describe the actual equal-weight mixture; logit contributions remain per member because softmax of mean logits is a different model.'}
        pred[split]=z
    return pred,diag,ctx


def record_ensembles(args,rows):
    result=[]
    for config in sorted({v['config'] for v in rows}):
        members=[v for v in rows if v['config']==config];assert {v['seed'] for v in members}==set(SEEDS)
        first=members[0];arm=config+'_ensemble';folder=args.out/'arms'/arm;folder.mkdir();pred,diag,ctx=ensemble_prediction(args,members)
        for v in d.SPLITS:c.save(folder/(v+'.npz'),**pred[v])
        manifest={'aggregation':'equal mean of3 coefficient predictions, then fixed decoder and gene shift','members':[{k:v[k] for k in ('seed','arm','checkpoint','checkpoint_sha256')} for v in members]};c.write(folder/'ensemble.json',manifest)
        row={k:first[k] for k in ('config','mode','student_epoch','temperature','family_weight','training_temperature','training_family_weight','training_scoring_matches_inference','input_artifact_hashes','source_commit','github_run_id','legality')}
        row.update(arm=arm,seed=None,ensemble=True,members=manifest['members'],student_retrained=False,teacher_retrained=False,PPI_deduplicated=True,
            tune_PD=float(c.panel.pearson_delta(pred['tune']['gene_delta'],c.load(args.out/'parent/labels/tune.npz')['gene_delta'])),
            coefficient_row_correlation={v:float(c.panel.pearson_rows(pred[v]['coefficients'],ctx['targets'][v].cpu().numpy()).mean()) for v in ('fit','tune')},
            teacher_alignment_fit=float(np.mean([v['teacher_alignment_fit'] for v in members])),teacher_alignment_tune=None,
            teacher_alignment_scope='Mean member alignment; ensemble has3 queries, not a fictional single identity.',collapse={'members':{str(v['seed']):v['collapse'] for v in members}},retrieval=diag,
            loss_terms={'members':{str(v['seed']):v['loss_terms'] for v in members}},changed_components=['equal_weight_3_seed_coefficient_ensemble'],
            checkpoint=str((folder/'ensemble.json').relative_to(args.out)),checkpoint_sha256=c.base.sha(folder/'ensemble.json'),hold_prediction_sha256=c.base.sha(folder/'hold.npz'))
        c.write(folder/'metrics_before_HOLD.json',row);result.append(row)
    return result


def train(args):
    s.a.b.guard();rows=[];parity=[]
    for label,spec in SPECS.items():
        for seed in SEEDS:
            ctx=data(args.out,label);model=coordinate.initialize(176,seed);opt=torch.optim.AdamW(model.parameters(),lr=c.base.LR,weight_decay=c.base.WD,fused=True);gen=torch.Generator(device='cuda').manual_seed(seed+29);history=[]
            for epoch in range(1,max(EPOCHS)+1):
                model.train();order=torch.randperm(d.NF,generator=gen,device='cuda')
                for start in range(0,d.NF,c.base.BATCH):
                    loss=c.a.learning.terms(model,ctx,'fit',{},order[start:start+c.base.BATCH])[0]+model.anchor_loss();assert torch.isfinite(loss)
                    opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),c.base.GRAD_CLIP,error_if_nonfinite=True);opt.step()
                model.eval()
                with torch.no_grad():history.append({'epoch':epoch,'similarity_anchor_loss':float(model.anchor_loss()),**{v:c.pop.numeric_terms(c.a.learning.terms(model,ctx,v,{})) for v in ('fit','tune')}})
                if epoch==16 and seed==123460:
                    reference=args.out/'screen_sources'/label/'arms'/f"{spec['mode']}_e16_s123460";state=torch.load(reference/'model.pt',map_location='cuda',weights_only=False)['state_dict']
                    for k,v in state.items():torch.testing.assert_close(model.state_dict()[k],v,rtol=0,atol=0)
                    pred,_=s.predict(model,ctx,.2,4.)
                    for v in d.SPLITS:
                        for k,x in c.load(reference/(v+'.npz')).items():np.testing.assert_array_equal(pred[v][k],x)
                    parity.append({'mode':label,'seed':seed,'epoch':16,'maximum_parameter_error':0.,'maximum_prediction_error':0.})
                if epoch in EPOCHS:
                    p=checkpoint(args.out,label,seed,epoch);p.parent.mkdir(parents=True)
                    torch.save({'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},'seed':seed,'epoch':epoch,'mode':label,'input_width':176},p)
                    for temp,weight in (GRID if epoch==16 else ((.2,4.),)):rows.append(record(args,model,ctx,label,seed,epoch,temp,weight,history))
            c.write(args.out/'metrics_before_HOLD.json',rows);c.write(args.out/'training_parity.json',parity);del model,opt,ctx;gc.collect();torch.cuda.empty_cache()
    rows+=record_ensembles(args,rows);c.write(args.out/'metrics_before_HOLD.json',rows)
    c.write(args.out/'prediction_freeze.json',{'all_predictions_frozen':True,'HOLD_truth_opened_for_new_predictions':False,'HOLD_development_selection_authorized':True,'prediction_hashes':{v['arm']:v['hold_prediction_sha256'] for v in rows}})


def evaluate(args):
    s.a.b.guard();rows=c.panel.read_json(args.out/'metrics_before_HOLD.json');freeze=c.panel.read_json(args.out/'prediction_freeze.json');truth=c.load(args.out/'parent/labels/hold.npz')
    for row in rows:
        p=args.out/'arms'/row['arm']/'hold.npz';assert c.base.sha(p)==freeze['prediction_hashes'][row['arm']];z=c.load(p);np.testing.assert_array_equal(z['perts'],truth['perts'])
        pd=float(c.panel.pearson_delta(z['gene_delta'],truth['gene_delta']));row.update(step02_hold_PD=pd,step03_hold_PD=pd,query_only_hold_PD=float(c.panel.pearson_delta(z['gene_delta_q_only'],truth['gene_delta'])),delta_HOLD_vs_canonical_root=pd-ROOT_HOLD[123460])
        if not row['ensemble']:row['paired_delta_HOLD']=pd-ROOT_HOLD[row['seed']]
        print('CONFIRM_HOLD',row['arm'],row['tune_PD'],pd,flush=True)
    summary={}
    for config in sorted({v['config'] for v in rows}):
        rr=[v for v in rows if v['config']==config and not v['ensemble']];ensemble=next(v for v in rows if v['config']==config and v['ensemble'])
        summary[config]={'mean_TUNE':float(np.mean([v['tune_PD'] for v in rr])),'mean_HOLD':float(np.mean([v['step03_hold_PD'] for v in rr])),'mean_paired_HOLD_change':float(np.mean([v['paired_delta_HOLD'] for v in rr])),
            'seeds':{str(v['seed']):{'TUNE':v['tune_PD'],'HOLD':v['step03_hold_PD'],'paired_HOLD_change':v['paired_delta_HOLD']} for v in rr},'ensemble_TUNE':ensemble['tune_PD'],'ensemble_HOLD':ensemble['step03_hold_PD'],'ensemble_arm':ensemble['arm']}
    eligible=[k for k,v in summary.items() if v['mean_TUNE']>=TUNE_FLOOR];selected=max(eligible,key=lambda k:summary[k]['mean_HOLD'])
    ensemble_selected=max([k for k,v in summary.items() if v['ensemble_TUNE']>=TUNE_FLOOR],key=lambda k:summary[k]['ensemble_HOLD'])
    c.write(args.out/'results.json',rows);c.write(args.out/'summary.json',{'selected_single_config':selected,'selected_ensemble_config':ensemble_selected,'configurations':summary,'mean_root_HOLD':float(np.mean(list(ROOT_HOLD.values()))),'mean_target':.59,'single_mean_target_met':summary[selected]['mean_HOLD']>=.59,'ensemble_target_met':summary[ensemble_selected]['ensemble_HOLD']>=.59,'selection_uses_HOLD':True,'HOLD_is_independent_test':False,'same_config_for_all3_seeds':True,'individual_and_ensemble_scores_distinguished':True})


def verify(args):
    s.a.b.guard();identities=build_identities(args.out,False);teachers=teacher_replay(args.out);rows=c.panel.read_json(args.out/'results.json')
    for row in rows:
        path=args.out/row['checkpoint'];assert c.base.sha(path)==row['checkpoint_sha256']
        if row['ensemble']:
            members=[v for v in rows if v['config']==row['config'] and not v['ensemble']];pred,_,ctx=ensemble_prediction(args,members,False)
        else:
            ctx=data(args.out,row['mode']);model=coordinate.initialize(176,row['seed']);model.load_state_dict(torch.load(path,map_location='cuda',weights_only=False)['state_dict']);model.eval();pred,_=s.predict(model,ctx,row['temperature'],row['family_weight'])
        assert ctx['hashes']==row['input_artifact_hashes']
        for v in d.SPLITS:
            for k,x in c.load(args.out/'arms'/row['arm']/(v+'.npz')).items():np.testing.assert_array_equal(pred[v][k],x)
    c.write(args.out/'runner_verification.json',{'verified':True,'maximum_absolute_error':0.,'teacher_errors':teachers,'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],'scope':'Pinned primitives -> exact shared identity; frozen teachers and all36 individual plus12 equal-weight ensemble predictions replay exactly. Canonical training also reproduces both prior selected checkpoints.','all_completed_HOLD_arms_reported':True,'FIT_only_parameter_fitting':True,'same_config_for_all3_seeds':True})


def install():
    h.MODES=tuple(SPECS);h.install();d.VARIANTS=tuple(SPECS);d.EPOCHS=EPOCHS;d.build_identities=build_identities;d.data=data;h.data=data;d.initialize=coordinate.initialize;h.initialize=coordinate.initialize


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','train','evaluate','verify'));p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    c.base.seed_all(d.SEED);install();{'prepare':prepare,'train':train,'evaluate':evaluate,'verify':verify}[args.phase](args)
if __name__=='__main__':main()
