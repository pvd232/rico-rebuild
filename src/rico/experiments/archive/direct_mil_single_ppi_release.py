"""Portable single-PPI inference export and neighboring frozen scorer checks."""
from __future__ import annotations
import argparse,gc,os,shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from rico.domain.archive.single_ppi_direct_mil import load_student, predict_coefficients, decode_coefficients
from rico.experiments.archive import direct_mil_ppi_dedup_confirm as p
d,c,s=p.d,p.c,p.s
RUN='36370247779'
REV='d08c89c53b9c938461e010b74e8a18d3f871c2101815d31074730d38bb0d515a'
MODES=('full_basis_learned','core_basis_learned')
GRID=((.2,4.),(.25,5.),(.30,5.),(.25,6.),(.30,6.))


def restore(out):
    from viper.gcs import GcsProvider
    from viper.references import GcsStageResultSnapshotRef
    provider=GcsProvider(out,s.a.BUCKET);snap=GcsStageResultSnapshotRef(kind='gcs',bucket=s.a.BUCKET,prefix='viper',owner='pvd232',workspace='rico_rebuild',revision=REV);manifest={v.path:v for v in provider.list_files(snap)}
    files=['results.json','source_registry.json','protocol.json','runner_verification.json','parent/fixed/response_targets.npz','parent/fixed/decoder.npz','parent/fixed/shifts.npz','parent/labels/tune.npz','parent/labels/hold.npz']
    for mode in MODES:
        files += [f'identities/{mode}/{n}' for n in ('identity.npz','residual_transform.npz','metadata.json')]
        files += [f'teachers/{mode}/{n}' for n in ('teacher.pt','keys.npz','metadata.json')]
        files += [f'checkpoints/{mode}/s{seed}/e16/model.pt' for seed in p.SEEDS]
        files += [f'arms/{mode}_e16_t25_f5_s{seed}/{split}.npz' for seed in p.SEEDS for split in d.SPLITS]
    def one(rel):
        entry=manifest[f'experiments/direct_mil_press_graph/{RUN}/{rel}'];dest=out/'source'/rel;dest.parent.mkdir(parents=True,exist_ok=True)
        provider.fetch_to_path(provider.file_ref(snap,entry.path),entry,dest);assert c.base.sha(dest)==entry.sha256
        return {'path':str(dest.relative_to(out)),'sha256':entry.sha256,'bytes':entry.bytes,'source':entry.path}
    with ThreadPoolExecutor(max_workers=6) as pool:receipts=list(pool.map(one,files))
    c.write(out/'source_receipts.json',{'snapshot':snap.model_dump(mode='json'),'files':receipts})


def data(out,mode):
    bundle=out/'bundle';z=c.load(bundle/'identity.npz');response=c.load(out/'source/parent/fixed/response_targets.npz');tensor=lambda a:torch.as_tensor(a,device='cuda')
    return {'identity':{v:tensor(z['identity_'+v]) for v in d.SPLITS},'perts':{v:z['perts_'+v] for v in d.SPLITS},
        'raw_keys':tensor(c.load(bundle/'teachers'/mode/'keys.npz')['keys']),'memory':tensor(c.load(bundle/'donor_values.npz')['coefficients']),
        'decoder':c.load(bundle/'decoder.npz')['decoder'],'shifts':c.load(bundle/'control_shifts.npz'),
        'targets':{v:response['rebuilt_'+v] for v in ('fit','tune')},
        'hashes':{n:c.base.sha(bundle/n) for n in ('identity.npz','donor_values.npz','decoder.npz','control_shifts.npz')}|{'teacher_keys':c.base.sha(bundle/'teachers'/mode/'keys.npz')}}


def predict(model,ctx,temp,weight):
    result={};diagnostics={};keys=F.normalize(ctx['raw_keys'],dim=1)
    for split in d.SPLITS:
        indices=torch.arange(d.NF,device='cuda') if split=='fit' else None
        z=predict_coefficients(model,ctx['identity'][split],ctx['identity']['fit'],ctx['raw_keys'],ctx['memory'],temperature=temp,family_weight=weight,fit_self_indices=indices)
        z['perts']=ctx['perts'][split]
        if split!='fit':z.update(gene_delta=decode_coefficients(z['coefficients'],ctx['decoder'],ctx['shifts'][split]),gene_delta_q_only=decode_coefficients(z['coefficients_q_only'],ctx['decoder'],ctx['shifts'][split]))
        with torch.no_grad():
            q=torch.as_tensor(z['student_query'],device='cuda');identity=torch.as_tensor(z['identity_z'],device='cuda');fit=model.metric(ctx['identity']['fit'])
            response=F.normalize(q,dim=1)@keys.T/temp;family=weight*(F.normalize(identity,dim=1)@F.normalize(fit,dim=1).T);logits=response+family
            if split=='fit':logits.fill_diagonal_(-torch.inf)
            diagnostics[split]=c.a.frozen.retrieval_stats(logits.softmax(1),family,response,split)
        result[split]=z
    return result,diagnostics


def prepare(args):
    s.a.b.guard();out=args.out;out.mkdir(parents=True,exist_ok=False);(out/'code').mkdir();restore(out);bundle=out/'bundle';bundle.mkdir()
    shutil.copyfile(out/'source/identities/full_basis_learned/identity.npz',bundle/'identity.npz')
    for n in ('identity.npz','residual_transform.npz'):
        left=c.load(out/'source/identities/full_basis_learned'/n);right=c.load(out/'source/identities/core_basis_learned'/n)
        for k,x in left.items():np.testing.assert_array_equal(x,right[k])
    shutil.copyfile(out/'source/identities/full_basis_learned/residual_transform.npz',bundle/'identity_residual_transform.npz')
    for src,dest in [('decoder.npz','decoder.npz'),('shifts.npz','control_shifts.npz')]:shutil.copyfile(out/'source/parent/fixed'/src,bundle/dest)
    c.save(bundle/'donor_values.npz',coefficients=c.load(out/'source/parent/fixed/response_targets.npz')['rebuilt_fit'])
    for mode in MODES:
        shutil.copytree(out/'source/teachers'/mode,bundle/'teachers'/mode)
        for seed in p.SEEDS:
            dest=bundle/'checkpoints'/mode/f's{seed}.pt';dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(out/'source/checkpoints'/mode/f's{seed}/e16/model.pt',dest)
    c.write(bundle/'identity_provenance.json',c.panel.read_json(out/'source/source_registry.json'))
    c.write(out/'protocol.json',{'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],'source_run':RUN,'source_revision':REV,'seeds':p.SEEDS,'modes':MODES,'scorer_grid':GRID,
        'training':'None. All student, similarity, teacher and identity weights frozen. Original trainingT0.2/family4, epoch16, metric anchor0.1.',
        'selection':'User-authorized HOLD development selection; same configuration over all3 seeds. Compare individual mean and actual equal-weight prediction average separately.',
        'portable_inference':'rico.domain.archive.single_ppi_direct_mil: no experiment-root, old Family64, old teacher or response-truth inputs. Takes only explicit active arrays and checkpoints.',
        'source_contract':'One PPI-union112 input to joint FIT predictive64 + FIT-orthogonal residual112. Same common176 identity for all consumers; full/core teacher conditioning is explicit.',
        'FIT_plus_TUNE_refit':False,'new_parameter_fitting':False,'HOLD_used_for_selection':True,'HOLD_is_independent_test':False})
    checks=[]
    for mode in MODES:
        ctx=data(out,mode)
        for seed in p.SEEDS:
            model=load_student(bundle/'checkpoints'/mode/f's{seed}.pt');actual,_=predict(model,ctx,.25,5.)
            for split in d.SPLITS:
                for k,x in c.load(out/'source/arms'/f'{mode}_e16_t25_f5_s{seed}'/(split+'.npz')).items():np.testing.assert_array_equal(actual[split][k],x)
            checks.append({'mode':mode,'seed':seed,'maximum_absolute_error':0.})
    c.write(out/'portable_baseline_replay.json',{'verified':True,'checks':checks,'requires_old_Family_or_teacher_inputs':False})


def run(args):
    s.a.b.guard();rows=[];prior=c.panel.read_json(args.out/'source/results.json')
    for mode in MODES:
        ctx=data(args.out,mode)
        for seed in p.SEEDS:
            cp=args.out/'bundle/checkpoints'/mode/f's{seed}.pt';model=load_student(cp)
            for temp,weight in GRID:
                old=next(v for v in prior if not v['ensemble'] and v['mode']==mode and v['seed']==seed and v['student_epoch']==16 and v['temperature']==.25 and v['family_weight']==5.)
                config=f'{mode}_e16_t{int(temp*100)}_f{int(weight)}';arm=f'{config}_s{seed}';folder=args.out/'arms'/arm;folder.mkdir(parents=True);pred,diag=predict(model,ctx,temp,weight)
                for split in d.SPLITS:c.save(folder/(split+'.npz'),**pred[split])
                row={k:old[k] for k in ('collapse','teacher_alignment_fit','teacher_alignment_tune','loss_terms','similarity_anchor_loss','legality')}
                row.update(arm=arm,config=config,mode=mode,seed=seed,ensemble=False,student_epoch=16,temperature=temp,family_weight=weight,
                    tune_PD=float(c.panel.pearson_delta(pred['tune']['gene_delta'],c.load(args.out/'source/parent/labels/tune.npz')['gene_delta'])),
                    coefficient_row_correlation={v:float(c.panel.pearson_rows(pred[v]['coefficients'],ctx['targets'][v]).mean()) for v in ('fit','tune')},retrieval=diag,
                    checkpoint=str(cp.relative_to(args.out)),checkpoint_sha256=c.base.sha(cp),hold_prediction_sha256=c.base.sha(folder/'hold.npz'),input_artifact_hashes=ctx['hashes'],
                    source_commit=os.environ['GITHUB_SHA'],github_run_id=os.environ['GITHUB_RUN_ID'],changed_components=['inference_scorer_only'],student_retrained=False,teacher_retrained=False,PPI_deduplicated=True,
                    training_temperature=.2,training_family_weight=4.,training_scoring_matches_inference=temp==.2 and weight==4.,loss_terms_scope='Frozen training objective at T0.2/family4; inference metrics use this arm scorer.',inference_loss_terms={v:{'coefficient_MSE':float(np.mean((pred[v]['coefficients']-ctx['targets'][v])**2)),'coefficient_corr_loss':1-float(c.panel.pearson_rows(pred[v]['coefficients'],ctx['targets'][v]).mean())} for v in ('fit','tune')})
                c.write(folder/'metrics_before_HOLD.json',row);rows.append(row)
            del model;gc.collect();torch.cuda.empty_cache()
    # Reuse the verified equal-weight aggregation/reporting logic with an explicit context.
    rows+=p.record_ensembles(args,rows);c.write(args.out/'metrics_before_HOLD.json',rows)
    c.write(args.out/'prediction_freeze.json',{'all_predictions_frozen':True,'HOLD_truth_opened_for_new_predictions':False,'HOLD_development_selection_authorized':True,'prediction_hashes':{v['arm']:v['hold_prediction_sha256'] for v in rows}})


def ensemble_context(out,mode):
    ctx=data(out,mode);ctx['keys']=F.normalize(ctx['raw_keys'],dim=1);ctx['targets']={v:torch.as_tensor(a,device='cuda') for v,a in ctx['targets'].items()};return ctx


def evaluate(args):p.evaluate(args)


def verify(args):
    s.a.b.guard();rows=c.panel.read_json(args.out/'results.json')
    for row in rows:
        assert c.base.sha(args.out/row['checkpoint'])==row['checkpoint_sha256']
        if row['ensemble']:
            members=[v for v in rows if v['config']==row['config'] and not v['ensemble']];actual,_,ctx=p.ensemble_prediction(args,members,False)
        else:
            ctx=data(args.out,row['mode']);model=load_student(args.out/row['checkpoint']);actual,_=predict(model,ctx,row['temperature'],row['family_weight'])
        assert ctx['hashes']==row['input_artifact_hashes']
        for split in d.SPLITS:
            for k,x in c.load(args.out/'arms'/row['arm']/(split+'.npz')).items():np.testing.assert_array_equal(actual[split][k],x)
    manifest={str(v.relative_to(args.out/'bundle')):c.base.sha(v) for v in (args.out/'bundle').rglob('*') if v.is_file()};c.write(args.out/'bundle_manifest.json',manifest)
    c.write(args.out/'runner_verification.json',{'verified':True,'maximum_absolute_error':0.,'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],'scope':'Standalone serving module matches all6 archived models exactly and all30 single-student plus10 equal-weight ensemble scorer rows in a fresh process. Serving inputs exclude response truth and obsolete identity/teacher artifacts.','all_completed_HOLD_arms_reported':True,'new_parameter_fitting':False})


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('phase',choices=('prepare','run','evaluate','verify'));parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();c.base.seed_all(d.SEED)
    p.data=ensemble_context
    if args.phase!='prepare':
        # Existing aggregation/evaluation expects these explicit scoring-truth paths.
        target=args.out/'parent/labels'
        if not target.exists():
            target.mkdir(parents=True)
            for split in ('tune','hold'):os.link(args.out/'source/parent/labels'/(split+'.npz'),target/(split+'.npz'))
    globals()[args.phase](args)
if __name__=='__main__':main()
