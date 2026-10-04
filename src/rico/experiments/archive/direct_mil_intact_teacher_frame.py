"""One matched response-frame alignment against the locked intact-interaction GO model."""
from __future__ import annotations
import argparse,gc,os,shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from rico.experiments.archive import direct_mil_ppi_dedup_heads as h
d,c,s=h.d,h.c,h.s
MODE='rebuilt_frame_learned'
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
        'active_keys':c.base.sha(out/'teachers'/mode/'keys.npz'),'teacher_inputs':c.base.sha(out/'parent/archive/36304741914/teacher_inputs.npz')}}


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


def check_frame(out):
    x=c.load(out/'parent/archive/36304741914/teacher_inputs.npz');r=c.load(out/'parent/fixed/response_targets.npz')
    assert x['new_bags'].shape==x['old_bags'].shape==(1427,192,64)
    assert x['masks'].shape==(1427,192) and np.all(x['new_bags'][~x['masks']]==0)
    coeff=r['rebuilt_fit'];decoder=r['decoder_rebuilt']
    np.testing.assert_array_equal(decoder,c.load(out/'parent/fixed/decoder.npz')['decoder'])
    _,_,vh=np.linalg.svd(coeff.astype(np.float64),full_matrices=False);basis=vh[:64].T.astype(np.float32)
    # Preserve the teacher-specific projection formula; substitute the rebuilt decoder.
    enc=(decoder.astype(np.float64)@np.linalg.inv((decoder.T@decoder).astype(np.float64)+.001*np.eye(210))).astype(np.float32)
    mapping=(enc@basis).astype(np.float32);response=coeff@basis
    checks={'projection':float(abs(mapping-x['new_projection']).max()),'mean':float(abs(response.mean(0,keepdims=True)-x['new_mean']).max()),'std':float(abs(np.maximum(response.std(0,keepdims=True),1e-6)-x['new_std']).max())}
    assert max(checks.values())<5e-5,checks
    c.write(out/'frame_contract.json',{'checks':checks,'tolerance':5e-5,'cell_population_unchanged':True,'cells':'Same archived197151 FIT pool, same selected cell_ids and masks; no restored-cell population intervention.',
      'projection':'Top64 uncentered SVD of rebuilt_fit; teacher encoder D_rebuilt(D_rebuilt.T D_rebuilt+0.001I)^-1. Teacher projector formula preserved; donor coordinate encoder retains its existing gene-centering convention.',
      'normalization':'FIT perturbation-level projected rebuilt coefficients mean/std floor1e-6; same normalization rule, rebuilt statistics.',
      'targets':'rebuilt_fit with its FIT mean/std; decoder_rebuilt and matched_restored_fit',
      'new_bags_sha256':s.array_sha(x['new_bags']),'old_bags_sha256':s.array_sha(x['old_bags']),'selected_cells_sha256':s.array_sha(x['cell_ids']),'masks_sha256':s.array_sha(x['masks'])})


def prepare(args):
    s.a.b.guard();args.out.mkdir(parents=True,exist_ok=False);(args.out/'code').mkdir()
    restore(args.out);baseline_replay(args.out);check_frame(args.out)
    c.write(args.out/'protocol.json',{'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],'parent_run':RUN,'parent_revision':REV,
      'intervention':'Teacher response projection, normalization statistics,210-D target/decoder/gene target aligned to rebuilt donor frame; then retrain student.',
      'fixed':'Shared GO identity,192 sampled cells and masks,64-D cell input, teacher/student losses, teacher25/student16, all1427 donors, scorerT0.2/family4, controls/ctrl19/shift, output basis and donor values.',
      'seeds':SEEDS,'FIT_only_fitting':True,'FIT_plus_TUNE_refit':False,'HOLD_guided_development_selection':True,'HOLD_is_independent_test':False,
      'no_old_student_prediction_targets':True,'no_hyperparameter_sweep':True,'baseline_exact_replay_required':True})


def train(args):
    d.train_teacher(args.out,MODE,response_frame='rebuilt')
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
        row.update(changed_components=['teacher_response_frame','teacher_keys','retrained_student_and_metric'],biological_identity_changed=False,cell_population_changed=False)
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
    x=c.load(args.out/'parent/archive/36304741914/teacher_inputs.npz');ident=c.load(args.out/'identities'/MODE/'identity.npz')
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
