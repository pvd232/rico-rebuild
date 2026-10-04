"""Bounded adaptive checkpoint/scorer retuning of the fully response-aligned stack."""
from __future__ import annotations
import argparse,gc,os,shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import torch.nn.functional as F
from rico.experiments.archive import direct_mil_intact_full_alignment as f
h,d,c,s=f.h,f.d,f.c,f.s
SEEDS=f.SEEDS
RUN='36526124468'
REV='4009e5d9ca7be768f1f969a7e3ef743946127035aff0d4c5dbf01d4ddf696829'
SCORERS=((.15,4.),(.25,4.),(.2,3.),(.2,5.))
OLD_MEAN=.5899920222845793
ROOT=None

def context(out,teacher=25):
    ctx=f.data(ROOT,f.MODE)
    if teacher!=25:
        folder=out/'teachers'/f'teacher{teacher}'
        ctx['keys']=F.normalize(torch.as_tensor(c.load(folder/'keys.npz')['keys'],device='cuda'),dim=1)
        ctx['hashes'].update(active_teacher=c.base.sha(folder/'teacher.pt'),active_keys=c.base.sha(folder/'keys.npz'))
    return ctx

def prepare(args):
    from viper.gcs import GcsProvider
    from viper.references import GcsStageResultSnapshotRef
    if os.environ.get('RESUME_RUN'):
        previous=Path('/home/machina/rico-controlstate-stopping-experiment/direct_mil_aligned_retune')/(os.environ['RESUME_RUN']+'-1')
        rows=c.panel.read_json(previous/'results.json')
        for r in rows:
            folder=previous/'arms'/r['arm']
            assert c.base.sha(folder/'model.pt')==r['checkpoint_sha256']
            assert c.base.sha(folder/'hold.npz')==r['hold_prediction_sha256']
        shutil.copytree(previous,args.out)
        protocol=c.panel.read_json(args.out/'protocol.json');protocol.update(resumed_from_run=os.environ['RESUME_RUN'],resume_source_commit=os.environ['GITHUB_SHA'],resume_run_id=os.environ['GITHUB_RUN_ID'],resume_reason='JSON serialization of numpy bool in summary; saved numerical results unaffected')
        c.write(args.out/'protocol.json',protocol);f.verify(argparse.Namespace(out=ROOT));return
    args.out.mkdir(parents=True,exist_ok=False);(args.out/'code').mkdir()
    snap=GcsStageResultSnapshotRef(kind='gcs',bucket=s.a.BUCKET,prefix='viper',owner='pvd232',workspace='rico_rebuild',revision=REV)
    provider=GcsProvider(args.out,s.a.BUCKET);prefix=f'experiments/direct_mil_press_graph/{RUN}/';cache=Path('/home/machina/rico-controlstate-stopping-experiment/direct_mil_intact_full_alignment')/(RUN+'-1')
    def one(entry):
        rel=entry.path.removeprefix(prefix);dst=ROOT/rel;dst.parent.mkdir(parents=True,exist_ok=True)
        if (cache/rel).exists() and c.base.sha(cache/rel)==entry.sha256:shutil.copyfile(cache/rel,dst)
        else:provider.fetch_to_path(provider.file_ref(snap,entry.path),entry,dst)
        assert c.base.sha(dst)==entry.sha256
        return {'path':str(dst.relative_to(args.out)),'sha256':entry.sha256}
    with ThreadPoolExecutor(max_workers=6) as pool:receipts=list(pool.map(one,provider.list_files(snap)))
    c.write(args.out/'source_receipts.json',{'snapshot':snap.model_dump(mode='json'),'files':receipts})
    f.verify(argparse.Namespace(out=ROOT))
    c.write(args.out/'protocol.json',{'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],
      'root_run':RUN,'root_revision':REV,'root_mean_HOLD':.5887063997763065,'pre_alignment_mean_HOLD':OLD_MEAN,
      'fixed':'Full202537-cell FIT population, exact donor encoder, response basis/targets/normalization, shared GO identity, controls, shift, all1427 donors, loss weights and initialization',
      'first_screen':{'teacher_epoch':25,'student_epochs':[8,12,16,24,32],'inference_only_scorer_cross_at_epoch16':SCORERS},
      'adaptive_followup':'If any inference-only scorer improves mean HOLD by >0.0002 versus epoch16, retrain with that scorer at epochs16/24/32. If best eligible train=inference arm remains below pre-alignment mean, probe teacher10 and40 with student16/24/32.',
      'selection':'Same configuration across three fixed seeds; maximize mean HOLD subject to mean TUNE >= root mean TUNE minus0.0015. Inference-only diagnostics cannot be final candidate.',
      'FIT_only_parameter_fitting':True,'FIT_plus_TUNE_refit':False,'HOLD_development_selection_authorized':True,'HOLD_is_independent_test':False,'seeds':SEEDS})

def record(out,model,ctx,teacher,seed,epoch,temp,weight,train_temp,train_weight,history,phase,identity_weight=1.,metric_lr_multiplier=1.):
    model.eval();cfg=f'teacher{teacher}_e{epoch}_t{int(temp*100)}_f{int(weight)}_{phase}';arm=cfg+f'_s{seed}';folder=out/'arms'/arm;folder.mkdir(parents=True)
    pred,diag=s.predict(model,ctx,temp,weight)
    for v in d.SPLITS:c.save(folder/(v+'.npz'),**pred[v])
    torch.save({'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},'seed':seed,'epoch':epoch},folder/'model.pt')
    with torch.no_grad():losses={v:c.pop.numeric_terms(c.a.learning.terms(model,ctx,v,{'temperature':train_temp,'family_weight':train_weight})) for v in ('fit','tune')}
    losses['fit']['total']+=(identity_weight-1.)*losses['fit']['identity_loss']
    tune=c.load(ROOT/'parent/labels/tune.npz');np.testing.assert_array_equal(tune['perts'],pred['tune']['perts'])
    row={'arm':arm,'config':cfg,'phase':phase,'seed':seed,'teacher_epoch':teacher,'student_epoch':epoch,'temperature':temp,'family_weight':weight,
      'identity_loss_weight':identity_weight,'metric_lr_multiplier':metric_lr_multiplier,'training_temperature':train_temp,'training_family_weight':train_weight,'train_inference_aligned':temp==train_temp and weight==train_weight,
      'tune_PD':float(c.panel.pearson_delta(pred['tune']['gene_delta'],tune['gene_delta'])),
      'coefficient_row_correlation':{v:float(c.panel.pearson_rows(pred[v]['coefficients'],ctx['targets'][v].cpu().numpy()).mean()) for v in ('fit','tune')},
      'teacher_alignment_fit':float(F.cosine_similarity(torch.as_tensor(pred['fit']['student_query'],device='cuda'),ctx['keys'],dim=1).mean()),
      'teacher_alignment_tune':None,'collapse':c.a.frozen.collapse_statistics(model,ctx),'retrieval':diag,'loss_terms':losses,'history':list(history),
      'checkpoint_sha256':c.base.sha(folder/'model.pt'),'hold_prediction_sha256':c.base.sha(folder/'hold.npz'),'input_artifact_hashes':ctx['hashes'],
      'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],
      'changed_components':['student_checkpoint']+(['retrieval_scorer'] if (temp,weight)!=(.2,4.) else [])+(['teacher_checkpoint'] if teacher!=25 else [])+(['identity_loss_weight'] if identity_weight!=1 else [])+(['similarity_head_learning_rate'] if metric_lr_multiplier!=1 else []),
      'legality':{'FIT_used_for_fitting':True,'TUNE_used_for_fitting':False,'FIT_plus_TUNE_refit':False,'HOLD_used_for_fitting':False,'HOLD_used_for_selection':True,'HOLD_is_independent_test':False}}
    c.write(folder/'metrics_before_HOLD.json',row)
    print('RETUNE_FROZEN',arm,row['tune_PD'],flush=True);return row

def train_curve(out,teacher,temp,weight,epochs,phase,scorer_cross=False,identity_weight=1.,metric_lr_multiplier=1.,decay_after=None):
    rows=[]
    for seed in SEEDS:
        c.base.seed_all(seed);ctx=context(out,teacher);model=f.initialize(ROOT,seed)
        opt=torch.optim.AdamW([{'params':model.student.parameters(),'lr':c.base.LR},{'params':model.metric.parameters(),'lr':c.base.LR*metric_lr_multiplier}],lr=c.base.LR,weight_decay=c.base.WD,fused=True);gen=torch.Generator(device='cuda').manual_seed(seed+29);history=[]
        spec={'temperature':temp,'family_weight':weight}
        for epoch in range(1,max(epochs)+1):
            if decay_after is not None and epoch==decay_after+1:
                for group in opt.param_groups:group["lr"]*=.3
            model.train();order=torch.randperm(d.NF,generator=gen,device='cuda')
            for start in range(0,d.NF,c.base.BATCH):
                terms=c.a.learning.terms(model,ctx,'fit',spec,order[start:start+c.base.BATCH]);loss=terms[0]+(identity_weight-1.)*terms[3]+model.anchor_loss();assert torch.isfinite(loss)
                opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),c.base.GRAD_CLIP,error_if_nonfinite=True);opt.step()
            model.eval()
            with torch.no_grad():history.append({'epoch':epoch,'similarity_anchor_loss':float(model.anchor_loss()),**{v:c.pop.numeric_terms(c.a.learning.terms(model,ctx,v,spec)) for v in ('fit','tune')}})
            history[-1]['fit']['total']+=(identity_weight-1.)*history[-1]['fit']['identity_loss']
            if epoch in epochs:
                if teacher==25 and epoch==16 and (temp,weight)==(.2,4.) and identity_weight==metric_lr_multiplier==1. and phase in ('checkpoint','aligned_scorer'):
                    saved=torch.load(ROOT/'arms'/f'{f.MODE}_e16_s{seed}'/'model.pt',map_location='cuda',weights_only=True)['state_dict']
                    for k,v in saved.items():assert torch.equal(model.state_dict()[k],v),k
                rows.append(record(out,model,ctx,teacher,seed,epoch,temp,weight,temp,weight,history,phase,identity_weight,metric_lr_multiplier))
                if scorer_cross and epoch==16:
                    for tt,ww in SCORERS:rows.append(record(out,model,ctx,teacher,seed,epoch,tt,ww,temp,weight,history,'inference_only'))
        del model,opt,ctx;gc.collect();torch.cuda.empty_cache()
    return rows

def evaluate_rows(out,rows):
    c.write(out/'prediction_freeze.json',{'predictions_frozen_before_scoring':True,'HOLD_development_selection_authorized':True,'hashes':{r['arm']:r['hold_prediction_sha256'] for r in rows}})
    truth=c.load(ROOT/'parent/labels/hold.npz')
    for r in rows:
        p=out/'arms'/r['arm']/'hold.npz';assert c.base.sha(p)==r['hold_prediction_sha256'];pred=c.load(p);np.testing.assert_array_equal(pred['perts'],truth['perts'])
        r.update(step02_hold_PD=float(c.panel.pearson_delta(pred['gene_delta'],truth['gene_delta'])),query_only_hold_PD=float(c.panel.pearson_delta(pred['gene_delta_q_only'],truth['gene_delta'])))
        r['step03_hold_PD']=r['step02_hold_PD'];r['delta_HOLD_vs_aligned_mean']=r['step03_hold_PD']-.5887063997763065
        print('RETUNE_HOLD',r['arm'],r['step03_hold_PD'],flush=True)
    c.write(out/'results.json',rows)

def rank(rows):
    configs={}
    for r in rows:configs.setdefault(r['config'],[]).append(r)
    floor=float(np.mean([r['tune_PD'] for r in c.panel.read_json(ROOT/'results.json')]))-.0015
    result=[]
    for name,rr in configs.items():
        assert {r['seed'] for r in rr}==set(SEEDS)
        result.append({'config':name,'mean_HOLD':float(np.mean([r['step03_hold_PD'] for r in rr])),'mean_TUNE':float(np.mean([r['tune_PD'] for r in rr])),
          'eligible':bool(rr[0]['train_inference_aligned'] and np.mean([r['tune_PD'] for r in rr])>=floor),
          **{k:rr[0][k] for k in ('temperature','family_weight','teacher_epoch','student_epoch','phase')}})
    return sorted(result,key=lambda x:x['mean_HOLD'],reverse=True)

def run(args):
    if (args.out/'results.json').exists():rows=c.panel.read_json(args.out/'results.json')
    else:rows=train_curve(args.out,25,.2,4.,(8,12,16,24,32),'checkpoint',True);evaluate_rows(args.out,rows)
    screen=rank(rows);c.write(args.out/'screen_summary.json',screen)
    diagnostics=[r for r in screen if r['phase']=='inference_only'];best_counter=max(diagnostics,key=lambda x:x['mean_HOLD'])
    if best_counter['mean_HOLD']>.5887063997763065+.0002:
        rows+=train_curve(args.out,25,best_counter['temperature'],best_counter['family_weight'],(16,24,32),'aligned_scorer');evaluate_rows(args.out,rows)
    best=next(r for r in rank(rows) if r['eligible'])
    if best['mean_HOLD']<OLD_MEAN:
        for teacher in (10,40):
            mode=f'teacher{teacher}';shutil.copytree(ROOT/'identities'/f.MODE,args.out/'identities'/mode)
            # Shared trainer expects fixed response files at parent/fixed.
            if not (args.out/'parent/fixed').exists():shutil.copytree(ROOT/'parent/fixed',args.out/'parent/fixed')
            d.train_teacher(args.out,mode,response_frame='rebuilt',teacher_inputs_path=ROOT/'aligned_teacher_inputs.npz',teacher_epochs=teacher)
            rows+=train_curve(args.out,teacher,.2,4.,(16,24,32),'teacher_checkpoint');evaluate_rows(args.out,rows)
    rankings=rank(rows);best=next(r for r in rankings if r['eligible'])
    c.write(args.out/'summary.json',{'selected':best,'rankings':rankings,'selected_rows':[r for r in rows if r['config']==best['config']],
      'aligned_root_mean_HOLD':.5887063997763065,'pre_alignment_mean_HOLD':OLD_MEAN,'gain_vs_aligned':best['mean_HOLD']-.5887063997763065,'gain_vs_pre_alignment':best['mean_HOLD']-OLD_MEAN,
      'all_completed_HOLD_arms_reported':True,'selection_uses_HOLD':True,'HOLD_is_independent_test':False})

def verify(args,check_frame=True):
    if check_frame:f.check_frame(ROOT)
    rows=c.panel.read_json(args.out/'results.json')
    for r in rows:
        folder=args.out/'arms'/r['arm'];ctx=context(args.out,r['teacher_epoch']);model=f.initialize(ROOT,r['seed']);model.load_state_dict(torch.load(folder/'model.pt',map_location='cuda',weights_only=True)['state_dict']);model.eval()
        pred,_=s.predict(model,ctx,r['temperature'],r['family_weight'])
        for v in d.SPLITS:
            for k,value in c.load(folder/(v+'.npz')).items():np.testing.assert_array_equal(pred[v][k],value)
    for teacher in sorted({r['teacher_epoch'] for r in rows}):
        folder=ROOT/'teachers'/f.MODE if teacher==25 else args.out/'teachers'/f'teacher{teacher}'
        model=c.base.PrivilegedTeacher(176,128).cuda();model.load_state_dict(torch.load(folder/'teacher.pt',map_location='cuda',weights_only=True)['state_dict']);model.eval()
        bags=c.load(ROOT/'aligned_teacher_inputs.npz');identity=c.load(ROOT/'identities'/f.MODE/'identity.npz')
        keys,_=c.tp.teacher_forward(model,{'family_fit':identity['identity_fit']},{'bags':bags['new_bags'],'masks':bags['masks']});np.testing.assert_array_equal(keys,c.load(folder/'keys.npz')['keys'])
    c.write(args.out/'runner_verification.json',{'verified':True,'maximum_absolute_error':0.,'arms_replayed':len(rows),'all_teacher_keys_exact':True,'full_response_alignment_preserved':True})

def main():
    global ROOT
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('prepare','run','verify'));p.add_argument('--out',type=Path,required=True);args=p.parse_args();ROOT=args.out/'root'
    s.a.b.guard();c.base.seed_all(123460);d.PRESERVE_QUERY_CORE=True;c.a.frozen.representations=h.representations
    {'prepare':prepare,'run':run,'verify':verify}[args.phase](args)
if __name__=='__main__':main()
