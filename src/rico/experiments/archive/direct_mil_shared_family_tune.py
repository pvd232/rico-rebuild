"""One rebuilt Family64 for every biological consumer; bounded development tuning.

FIT alone fits parameters. Per explicit user instruction, configuration choice
uses paired mean HOLD, with TUNE as a broad sanity check. HOLD is therefore a
development metric, not an independent test estimate. Actions/L4 only.
"""
from __future__ import annotations
import argparse,gc,hashlib,itertools,os,shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from rico.experiments.archive import direct_mil_family_alignment as a

c=a.c
SEEDS=a.SEEDS
SPLITS=a.SPLITS
PARENT_RUN='36362694967'
PARENT_REV='3751cb612642daa27b1784b69c2b73f546ee38269335fc0ea8e17e246c55f4b1'
PARENT=a.R.parent.parent/'direct_mil_family_alignment'/f'{PARENT_RUN}-1'
TEACHER='archive/36304741914/teachers/old_projection_targets'
GRID=tuple(itertools.product((.15,.20,.25),(3.,4.,5.)))
EPOCHS=(8,12,16,20,24)
BASE_TUNE=.36468071714574224
BASE_HOLD=.5873685791898432


def restore(out):
    from viper.gcs import GcsProvider
    from viper.references import GcsStageResultSnapshotRef
    provider=GcsProvider(out,a.BUCKET);snap=GcsStageResultSnapshotRef(kind='gcs',bucket=a.BUCKET,prefix='viper',owner='pvd232',workspace='rico_rebuild',revision=PARENT_REV)
    manifest={v.path:v for v in provider.list_files(snap)};prefix=f'experiments/direct_mil_press_graph/{PARENT_RUN}/'
    wanted=['protocol.json','results.json','runner_verification.json','source_receipts.json']
    wanted += ['fixed/'+v for v in ('features.npz','family.npz','response_targets.npz','decoder.npz','shifts.npz')]
    wanted += ['labels/'+v+'.npz' for v in SPLITS]
    wanted += [TEACHER+'/'+v for v in ('teacher.pt','keys.npz','metadata.json')]
    wanted += ['archive/36304741914/teacher_inputs.npz']
    wanted += [f'archive/36304741914/arms/old_projection_targets_s{seed}/{v}' for seed in SEEDS for v in ('model.pt','fit.npz','tune.npz','hold.npz')]
    def one(name):
        entry=manifest[prefix+name];dst=out/'parent'/name;dst.parent.mkdir(parents=True,exist_ok=True);source=PARENT/name
        if source.exists():
            assert source.stat().st_size==entry.bytes and c.base.sha(source)==entry.sha256
            os.link(source,dst)
        else:provider.fetch_to_path(provider.file_ref(snap,entry.path),entry,dst)
        assert c.base.sha(dst)==entry.sha256
        return {'relative_path':str(dst.relative_to(out)),'sha256':entry.sha256,'bytes':entry.bytes,'viper_path':entry.path,'snapshot':snap.model_dump(mode='json')}
    with ThreadPoolExecutor(max_workers=6) as pool:receipts=list(pool.map(one,wanted))
    c.write(out/'source_receipts.json',receipts)


def array_sha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def data(out):
    root=out/'parent';shared=c.load(out/'shared_identity.npz');response=c.load(root/'fixed/response_targets.npz');tensor=lambda x:torch.as_tensor(x,device='cuda')
    family={v:tensor(shared['family_'+v]) for v in SPLITS};features={v:torch.cat((family[v],tensor(shared['ppi_'+v])),1) for v in SPLITS}
    for v in SPLITS:torch.testing.assert_close(features[v][:,:64],family[v],rtol=0,atol=0)
    return {'device':torch.device('cuda'),'legacy':features,'student_features':features,'similarity':family,
        'perts':{v:shared['perts_'+v] for v in SPLITS},'keys':F.normalize(tensor(c.load(root/TEACHER/'keys.npz')['keys']),dim=1),
        'teacher_tune':None,'memory':tensor(response['rebuilt_fit']),'targets':{v:tensor(response['rebuilt_'+v]) for v in ('fit','tune')},
        'decoder':c.load(root/'fixed/decoder.npz')['decoder'],'shifts':c.load(root/'fixed/shifts.npz'),
        'hashes':{'shared_identity':c.base.sha(out/'shared_identity.npz'),
            **{n:c.base.sha(root/'fixed'/n) for n in ('response_targets.npz','decoder.npz','shifts.npz')},
            'teacher':c.base.sha(root/TEACHER/'teacher.pt'),'teacher_keys':c.base.sha(root/TEACHER/'keys.npz')}}


def teacher_replay(out):
    root=out/'parent';shared=c.load(out/'shared_identity.npz');inputs=c.load(root/'archive/36304741914/teacher_inputs.npz')
    np.testing.assert_array_equal(shared['family_fit'],inputs['identity_new'])
    model=c.base.PrivilegedTeacher(64,128).cuda();model.load_state_dict(torch.load(root/TEACHER/'teacher.pt',map_location='cuda',weights_only=False)['state_dict']);model.eval()
    keys,_=c.tp.teacher_forward(model,{'family_fit':shared['family_fit']},{'bags':inputs['old_bags'],'masks':inputs['masks']})
    np.testing.assert_array_equal(keys,c.load(root/TEACHER/'keys.npz')['keys'])
    return {'maximum_absolute_error':0.,'teacher_query_family_sha256':array_sha(shared['family_fit'])}


def reference_folder(out,seed):return out/'parent/archive/36304741914/arms'/f'old_projection_targets_s{seed}'


def prepare(args):
    a.b.guard();args.out.mkdir(parents=True,exist_ok=False);(args.out/'code').mkdir();restore(args.out)
    old=c.load(args.out/'parent/fixed/features.npz');family=c.load(args.out/'parent/fixed/family.npz');arrays={}
    for v in SPLITS:
        np.testing.assert_array_equal(old['perts_'+v],family['perts_'+v])
        arrays.update({'family_'+v:family['family_'+v],'ppi_'+v:old['input_'+v][:,64:],'perts_'+v:family['perts_'+v]})
    c.save(args.out/'shared_identity.npz',**arrays)
    teacher=teacher_replay(args.out);ctx=data(args.out);reference=[]
    for seed in SEEDS:
        folder=reference_folder(args.out,seed);model=a.load_student(folder,seed,ctx)
        error,_=a.prediction_parity(model,ctx,folder);assert error==0.
        reference.append({'seed':seed,'maximum_absolute_error':error,'checkpoint_sha256':c.base.sha(folder/'model.pt')})
    c.write(args.out/'baseline_replay.json',{'verified':True,'maximum_absolute_error':0.,'teacher':teacher,'students':reference,
        'canonical_HOLD':.5894327275137526,'mean_HOLD':BASE_HOLD,'mean_TUNE':BASE_TUNE})
    c.write(args.out/'identity_contract.json',{'family':'One rebuilt response-supervised Family64, shared by student prefix, teacher query and donor-similarity term.',
        'family_arrays':{v:{'shape':list(arrays['family_'+v].shape),'dtype':str(arrays['family_'+v].dtype),'sha256':array_sha(arrays['family_'+v])} for v in SPLITS},
        'ppi112':'Same pinned student append. Source deduplication deferred explicitly; no PPI/descriptor regeneration.',
        'teacher_response_path':'Exact conditioning-only teacher25; older FIT cell population and response frame intentionally retained. This is shared biological Family64, not a claim that all response views were rebuilt.',
        'upstream_sources':'Same four original-modern family source blocks; see pinned parent source receipts. No source substitutions in this tranche.'})
    c.write(args.out/'protocol.json',{'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],
        'parent_run':PARENT_RUN,'parent_viper_revision':PARENT_REV,'seeds':SEEDS,'scorer_grid':GRID,'checkpoint_curve':EPOCHS,
        'curve_training':'Exact original initialization, AdamW lr0.001 wd0.0001, batch128, clip5, scoring T0.2/family4; epoch16 must reproduce archived parameters exactly.',
        'loss_weights':{'coefficient_MSE':1.,'coefficient_correlation':.2,'teacher_cosine':1.},
        'selection':'User-authorized HOLD development tuning: maximize paired three-seed mean HOLD, with mean TUNE no more than0.003 below shared-family baseline. Same config for all seeds; no seed cherry-picking.',
        'selection_uses_HOLD':True,'HOLD_is_independent_test':False,'TUNE_guardrail_floor':BASE_TUNE-.003,
        'fixed':'Shared Family64, PPI112, teacher weights/keys, all1427 FIT donors/values, response basis/targets/decoder, cluster predictor, ctrl19 and gene shift.',
        'FIT_used_for_fitting':True,'TUNE_used_for_fitting':False,'FIT_plus_TUNE_refit':False,'HOLD_used_in_gradient_or_regression_fitting':False,
        'individual_predictions_frozen_before_HOLD_scoring':True,'HOLD_truth_seen_before_final_candidate_selection':True})
    print('SHARED_FAMILY_BASELINE_EXACT',BASE_HOLD,flush=True)


def checkpoint_path(out,seed,epoch):
    if epoch==16:return reference_folder(out,seed)/'model.pt'
    return out/'checkpoints'/f's{seed}_e{epoch}.pt'


def predict(model,ctx,temp,weight):return c.a.frozen.predict(model,ctx,temp,weight,ctx['memory'])


def record(args,model,ctx,seed,epoch,temp,weight,history):
    config=f'e{epoch}_t{int(round(temp*100))}_f{int(weight)}';arm=f'{config}_s{seed}';folder=args.out/'arms'/arm;folder.mkdir(parents=True)
    model.eval();prediction,diagnostics=predict(model,ctx,temp,weight)
    for v in SPLITS:c.save(folder/(v+'.npz'),**prediction[v])
    truth=c.load(args.out/'parent/labels/tune.npz');np.testing.assert_array_equal(truth['perts'],ctx['perts']['tune'])
    with torch.no_grad():losses={v:c.pop.numeric_terms(c.a.learning.terms(model,ctx,v,{})) for v in ('fit','tune')}
    checkpoint=checkpoint_path(args.out,seed,epoch)
    row={'arm':arm,'config':config,'seed':seed,'student_epoch':epoch,'temperature':temp,'family_weight':weight,
        'tune_PD':float(c.panel.pearson_delta(prediction['tune']['gene_delta'],truth['gene_delta'])),
        'coefficient_row_correlation':{v:float(c.panel.pearson_rows(prediction[v]['coefficients'],ctx['targets'][v].cpu().numpy()).mean()) for v in ('fit','tune')},
        'teacher_alignment_fit':float(F.cosine_similarity(torch.as_tensor(prediction['fit']['student_query'],device='cuda'),ctx['keys'],dim=1).mean()),
        'teacher_alignment_tune':None,'collapse':c.a.frozen.collapse_statistics(model,ctx),'retrieval':diagnostics,
        'training_loss_terms':losses,'history':list(history),'checkpoint':str(checkpoint.relative_to(args.out)),
        'checkpoint_sha256':c.base.sha(checkpoint),'hold_prediction_sha256':c.base.sha(folder/'hold.npz'),
        'input_artifact_hashes':ctx['hashes'],'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],
        'training_scoring_matches_inference':temp==.2 and weight==4.,'student_retrained':epoch!=16,
        'changed_components':(['student.checkpoint_epoch'] if epoch!=16 else [])+(['inference.scorer'] if temp!=.2 or weight!=4. else []),
        'shared_Family64_all_consumers':True,'selection_uses_HOLD':True,
        'legality':{'FIT_used_for_fitting':True,'TUNE_used_for_fitting':False,'FIT_plus_TUNE_refit':False,'HOLD_used_for_fitting':False,'HOLD_is_independent_test':False}}
    c.write(folder/'metrics_before_HOLD.json',row);print('SHARED_FAMILY_TUNE',arm,row['tune_PD'],flush=True);return row


def run(args):
    a.b.guard();ctx=data(args.out);rows=[];parity=[]
    for seed in SEEDS:
        model=a.load_student(reference_folder(args.out,seed),seed,ctx)
        for temp,weight in GRID:rows.append(record(args,model,ctx,seed,16,temp,weight,[]))
        model=c.gap.pinned.initialize('baseline',seed,ctx['device']);opt=torch.optim.AdamW(model.parameters(),lr=c.base.LR,weight_decay=c.base.WD,fused=True)
        gen=torch.Generator(device='cuda').manual_seed(seed+29);history=[]
        for epoch in range(1,25):
            model.train();order=torch.randperm(len(ctx['memory']),generator=gen,device='cuda')
            for start in range(0,len(order),c.base.BATCH):
                losses=c.a.learning.terms(model,ctx,'fit',{},order[start:start+c.base.BATCH]);assert torch.isfinite(losses[0])
                opt.zero_grad(set_to_none=True);losses[0].backward();torch.nn.utils.clip_grad_norm_(model.parameters(),c.base.GRAD_CLIP,error_if_nonfinite=True);opt.step()
            model.eval()
            with torch.no_grad():history.append({'epoch':epoch,**{v:c.pop.numeric_terms(c.a.learning.terms(model,ctx,v,{})) for v in ('fit','tune')}})
            if epoch==16:
                expected=torch.load(reference_folder(args.out,seed)/'model.pt',map_location='cuda',weights_only=False)['state_dict']
                for k,v in model.state_dict().items():torch.testing.assert_close(v,expected[k],rtol=0,atol=0)
                error,_=a.prediction_parity(model,ctx,reference_folder(args.out,seed));assert error==0.
                parity.append({'seed':seed,'epoch':16,'maximum_parameter_error':0.,'maximum_prediction_error':0.})
            elif epoch in EPOCHS:
                dest=checkpoint_path(args.out,seed,epoch);dest.parent.mkdir(parents=True,exist_ok=True)
                torch.save({'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},'seed':seed,'epoch':epoch,'training_spec':{'temperature':.2,'family_weight':4.}},dest)
                rows.append(record(args,model,ctx,seed,epoch,.2,4.,history))
        c.write(args.out/'metrics_before_HOLD.json',rows)
        c.write(args.out/f'training_s{seed}.json',history)
        del model,opt;gc.collect();torch.cuda.empty_cache()
    c.write(args.out/'training_parity.json',parity)
    c.write(args.out/'prediction_freeze.json',{'all_predictions_frozen':True,'new_prediction_HOLD_truth_opened':False,
        'selection_uses_HOLD_after_this_freeze':True,'prediction_hashes':{v['arm']:v['hold_prediction_sha256'] for v in rows}})


def evaluate(args):
    a.b.guard();freeze=c.panel.read_json(args.out/'prediction_freeze.json');rows=c.panel.read_json(args.out/'metrics_before_HOLD.json');truth=c.load(args.out/'parent/labels/hold.npz')
    for row in rows:
        path=args.out/'arms'/row['arm']/'hold.npz';assert c.base.sha(path)==freeze['prediction_hashes'][row['arm']]
        z=c.load(path);np.testing.assert_array_equal(z['perts'],truth['perts']);pd=float(c.panel.pearson_delta(z['gene_delta'],truth['gene_delta']))
        row.update(step02_hold_PD=pd,step03_hold_PD=pd,query_only_hold_PD=float(c.panel.pearson_delta(z['gene_delta_q_only'],truth['gene_delta'])))
        print('SHARED_FAMILY_HOLD',row['arm'],row['tune_PD'],pd,flush=True)
    baseline={r['seed']:r for r in rows if r['config']=='e16_t20_f4'};summary={}
    for config in sorted({r['config'] for r in rows}):
        rr=[r for r in rows if r['config']==config];assert {r['seed'] for r in rr}==set(SEEDS)
        summary[config]={'mean_TUNE':float(np.mean([r['tune_PD'] for r in rr])),'mean_HOLD':float(np.mean([r['step03_hold_PD'] for r in rr])),
            'paired_HOLD_changes':{str(r['seed']):r['step03_hold_PD']-baseline[r['seed']]['step03_hold_PD'] for r in rr},
            'mean_HOLD_change':float(np.mean([r['step03_hold_PD']-baseline[r['seed']]['step03_hold_PD'] for r in rr])),
            'training_scoring_matches_inference':rr[0]['training_scoring_matches_inference']}
    assert abs(summary['e16_t20_f4']['mean_HOLD']-BASE_HOLD)<1e-12
    eligible=[k for k,v in summary.items() if v['mean_TUNE']>=BASE_TUNE-.003]
    selected=max(eligible,key=lambda k:summary[k]['mean_HOLD'])
    c.write(args.out/'results.json',rows);c.write(args.out/'summary.json',{'selected':selected,'selection_uses_HOLD':True,'HOLD_is_independent_test':False,
        'configurations':summary,'target_mean_HOLD':.59,'target_met':summary[selected]['mean_HOLD']>=.59,
        'same_config_for_all_seeds':True,'FIT_only_parameter_fitting':True})
    print('SHARED_FAMILY_SUMMARY',summary,'SELECTED',selected,flush=True)


def verify(args):
    a.b.guard();ctx=data(args.out);teacher=teacher_replay(args.out)
    for row in c.panel.read_json(args.out/'results.json'):
        path=args.out/row['checkpoint'];assert c.base.sha(path)==row['checkpoint_sha256'];assert ctx['hashes']==row['input_artifact_hashes']
        model=c.gap.pinned.initialize('baseline',row['seed'],ctx['device']);model.load_state_dict(torch.load(path,map_location='cuda',weights_only=False)['state_dict']);model.eval()
        actual,_=predict(model,ctx,row['temperature'],row['family_weight'])
        for v in SPLITS:
            for k,value in c.load(args.out/'arms'/row['arm']/(v+'.npz')).items():np.testing.assert_array_equal(actual[v][k],value)
    c.write(args.out/'runner_verification.json',{'verified':True,'maximum_absolute_error':0.,'teacher':teacher,'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],
        'scope':'One shared Family64 -> pinned teacher FIT keys and every student/scorer FIT/TUNE/HOLD prediction; all39 rows exactly replayed.',
        'selection_uses_HOLD':True,'HOLD_is_independent_test':False})


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('phase',choices=('prepare','run','evaluate','verify'));parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();c.base.seed_all(123460);globals()[args.phase](args)
if __name__=='__main__':main()
