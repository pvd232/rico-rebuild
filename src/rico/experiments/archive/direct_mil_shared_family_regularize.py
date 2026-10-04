"""Three bounded regularization probes and one within-trajectory weight average.

One shared Family64 and all response/control artifacts stay pinned. FIT-only
parameter fitting; paired HOLD development selection authorized by the user.
"""
from __future__ import annotations
import argparse,gc,os
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from rico.experiments.archive import direct_mil_shared_family_tune as s
c=s.c
RUN='36365010576'
REV='78c7cd6896861bd4261605cb399b91956ba2fa8a028bb6b73c447f1ff18bffb8'
CURVES={'lr_half':{'lr':.0005,'identity_weight':1.,'epochs':(16,24,32)},
        'teacher_half':{'lr':.001,'identity_weight':.5,'epochs':(12,16,20,24)},
        'teacher_quarter':{'lr':.001,'identity_weight':.25,'epochs':(12,16,20,24)}}


def prepare(args):
    s.prepare(args)
    from viper.gcs import GcsProvider
    from viper.references import GcsStageResultSnapshotRef
    snap=GcsStageResultSnapshotRef(kind='gcs',bucket=s.a.BUCKET,prefix='viper',owner='pvd232',workspace='rico_rebuild',revision=REV)
    provider=GcsProvider(args.out,s.a.BUCKET);manifest={v.path:v for v in provider.list_files(snap)};receipts=[]
    for seed in s.SEEDS:
        for epoch in (20,24):
            rel=f'checkpoints/s{seed}_e{epoch}.pt';entry=manifest[f'experiments/direct_mil_press_graph/{RUN}/{rel}'];dst=args.out/'previous'/rel;dst.parent.mkdir(parents=True,exist_ok=True)
            source=s.a.R.parent.parent/'direct_mil_shared_family_tune'/f'{RUN}-1'/rel
            if source.exists():
                assert c.base.sha(source)==entry.sha256;os.link(source,dst)
            else:provider.fetch_to_path(provider.file_ref(snap,entry.path),entry,dst)
            assert c.base.sha(dst)==entry.sha256
            receipts.append({'relative_path':str(dst.relative_to(args.out)),'sha256':entry.sha256,'bytes':entry.bytes,'viper_path':entry.path,'snapshot':snap.model_dump(mode='json')})
    c.write(args.out/'regularization_source_receipts.json',receipts)
    protocol=c.panel.read_json(args.out/'protocol.json')
    protocol.update(previous_screen_run=RUN,previous_screen_viper_revision=REV,regularization_curves=CURVES,
        scorer_grid=[(.2,4.)],checkpoint_curve={k:v['epochs'] for k,v in CURVES.items()},
        curve_training='From the same original seed initialization; change only learning rate or teacher-cosine weight. AdamW wd0.0001, batch128, clip5, same aligned scorer T0.2/family4.',
        weight_average='Equal arithmetic average of one seed trajectory at epochs16,20,24; produces one student with unchanged inference cost, not a multi-model prediction ensemble.',
        selection='User-authorized maximum paired mean HOLD with mean TUNE >=0.361680717; same config for all three seeds. All individual predictions frozen before this evaluation.')
    c.write(args.out/'protocol.json',protocol)


def terms(model,ctx,split,spec,idx=None):
    values=c.a.learning.terms(model,ctx,split,{},idx)
    return (values[0]+(spec['identity_weight']-1.)*values[3],*values[1:])


def record(args,model,ctx,seed,config,epoch,spec,history,origins=None):
    arm=f'{config}_s{seed}';folder=args.out/'arms'/arm;folder.mkdir(parents=True)
    state={k:v.detach().cpu() for k,v in model.state_dict().items()}
    torch.save({'state_dict':state,'seed':seed,'epoch':epoch,'training_spec':spec,'averaged_checkpoint_origins':origins},folder/'model.pt')
    model.eval();pred,diag=s.predict(model,ctx,.2,4.)
    for split in s.SPLITS:c.save(folder/(split+'.npz'),**pred[split])
    truth=c.load(args.out/'parent/labels/tune.npz');np.testing.assert_array_equal(truth['perts'],ctx['perts']['tune'])
    with torch.no_grad():loss={v:c.pop.numeric_terms(terms(model,ctx,v,spec)) for v in ('fit','tune')}
    row={'arm':arm,'config':config,'seed':seed,'student_epoch':epoch,'temperature':.2,'family_weight':4.,'training_spec':spec,
        'tune_PD':float(c.panel.pearson_delta(pred['tune']['gene_delta'],truth['gene_delta'])),
        'coefficient_row_correlation':{v:float(c.panel.pearson_rows(pred[v]['coefficients'],ctx['targets'][v].cpu().numpy()).mean()) for v in ('fit','tune')},
        'teacher_alignment_fit':float(F.cosine_similarity(torch.as_tensor(pred['fit']['student_query'],device='cuda'),ctx['keys'],dim=1).mean()),
        'teacher_alignment_tune':None,'collapse':c.a.frozen.collapse_statistics(model,ctx),'retrieval':diag,'training_loss_terms':loss,'history':list(history),
        'checkpoint':str((folder/'model.pt').relative_to(args.out)),'checkpoint_sha256':c.base.sha(folder/'model.pt'),'hold_prediction_sha256':c.base.sha(folder/'hold.npz'),
        'input_artifact_hashes':ctx['hashes'],'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],
        'training_scoring_matches_inference':True,'student_retrained':origins is None,'weight_averaged':origins is not None,'averaged_checkpoint_origins':origins,
        'changed_components':(['student.weight_average'] if origins else (['optimizer.learning_rate'] if config.startswith('lr_half') else ['loss.identity_cosine_weight'])+(['student.checkpoint_epoch'] if epoch!=16 else [])),
        'shared_Family64_all_consumers':True,'selection_uses_HOLD':True,
        'legality':{'FIT_used_for_fitting':True,'TUNE_used_for_fitting':False,'FIT_plus_TUNE_refit':False,'HOLD_used_for_fitting':False,'HOLD_is_independent_test':False}}
    c.write(folder/'metrics_before_HOLD.json',row);print('SHARED_REGULARIZATION_TUNE',arm,row['tune_PD'],flush=True);return row


def run(args):
    s.a.b.guard();ctx=s.data(args.out);rows=[]
    for seed in s.SEEDS:
        model=s.a.load_student(s.reference_folder(args.out,seed),seed,ctx)
        rows.append(s.record(args,model,ctx,seed,16,.2,4.,[]))
        sources=[s.reference_folder(args.out,seed)/'model.pt']+[args.out/'previous/checkpoints'/f's{seed}_e{e}.pt' for e in (20,24)]
        states=[torch.load(p,map_location='cuda',weights_only=False)['state_dict'] for p in sources]
        model.load_state_dict({k:torch.stack([v[k] for v in states]).mean(0) for k in states[0]})
        rows.append(record(args,model,ctx,seed,'average_e16_20_24',None,{'lr':.001,'identity_weight':1.},[],
            [{'path':str(p.relative_to(args.out)),'sha256':c.base.sha(p),'weight':1/3} for p in sources]))
        del model,states
        for name,spec in CURVES.items():
            model=c.gap.pinned.initialize('baseline',seed,ctx['device']);opt=torch.optim.AdamW(model.parameters(),lr=spec['lr'],weight_decay=c.base.WD,fused=True)
            gen=torch.Generator(device='cuda').manual_seed(seed+29);history=[]
            for epoch in range(1,max(spec['epochs'])+1):
                model.train();order=torch.randperm(len(ctx['memory']),generator=gen,device='cuda')
                for start in range(0,len(order),c.base.BATCH):
                    loss=terms(model,ctx,'fit',spec,order[start:start+c.base.BATCH]);assert torch.isfinite(loss[0])
                    opt.zero_grad(set_to_none=True);loss[0].backward();torch.nn.utils.clip_grad_norm_(model.parameters(),c.base.GRAD_CLIP,error_if_nonfinite=True);opt.step()
                model.eval()
                with torch.no_grad():history.append({'epoch':epoch,**{v:c.pop.numeric_terms(terms(model,ctx,v,spec)) for v in ('fit','tune')}})
                if epoch in spec['epochs']:rows.append(record(args,model,ctx,seed,f'{name}_e{epoch}',epoch,spec,history))
            c.write(args.out/f'training_{name}_s{seed}.json',history)
            del model,opt;gc.collect();torch.cuda.empty_cache()
        c.write(args.out/'metrics_before_HOLD.json',rows)
    c.write(args.out/'prediction_freeze.json',{'all_predictions_frozen':True,'new_prediction_HOLD_truth_opened':False,
        'selection_uses_HOLD_after_this_freeze':True,'prediction_hashes':{v['arm']:v['hold_prediction_sha256'] for v in rows}})


def verify(args):
    s.verify(args)
    receipt=c.panel.read_json(args.out/'runner_verification.json')
    receipt['scope']='Same shared Family64 -> pinned teacher and all39 regularization arm/seed FIT/TUNE/HOLD predictions; exact fresh-process replay.'
    c.write(args.out/'runner_verification.json',receipt)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','run','evaluate','verify'));p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    c.base.seed_all(123460)
    (s.evaluate if args.phase=='evaluate' else globals()[args.phase])(args)
if __name__=='__main__':main()
