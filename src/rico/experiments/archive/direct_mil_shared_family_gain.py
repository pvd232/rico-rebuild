"""One FIT-only scalar calibrates retrieved response amplitude; controls fixed."""
from __future__ import annotations
import argparse,copy,os
from pathlib import Path
import numpy as np
import torch
from rico.experiments.archive import direct_mil_shared_family_tune as s
c=s.c
RUN='36365010576'
REV='78c7cd6896861bd4261605cb399b91956ba2fa8a028bb6b73c447f1ff18bffb8'
SHRINK=(.25,.5,.75,1.)


def prepare(args):
    s.prepare(args)
    from viper.gcs import GcsProvider
    from viper.references import GcsStageResultSnapshotRef
    snap=GcsStageResultSnapshotRef(kind='gcs',bucket=s.a.BUCKET,prefix='viper',owner='pvd232',workspace='rico_rebuild',revision=REV)
    provider=GcsProvider(args.out,s.a.BUCKET);manifest={v.path:v for v in provider.list_files(snap)};receipts=[]
    for seed in s.SEEDS:
        rel=f'checkpoints/s{seed}_e20.pt';entry=manifest[f'experiments/direct_mil_press_graph/{RUN}/{rel}'];dst=args.out/rel;dst.parent.mkdir(exist_ok=True)
        source=s.a.R.parent.parent/'direct_mil_shared_family_tune'/f'{RUN}-1'/rel
        if source.exists():assert c.base.sha(source)==entry.sha256;os.link(source,dst)
        else:provider.fetch_to_path(provider.file_ref(snap,entry.path),entry,dst)
        assert c.base.sha(dst)==entry.sha256
        receipts.append({'relative_path':rel,'sha256':entry.sha256,'bytes':entry.bytes,'viper_path':entry.path,'snapshot':snap.model_dump(mode='json')})
    c.write(args.out/'gain_source_receipts.json',receipts)
    protocol=c.panel.read_json(args.out/'protocol.json');protocol.update(
        previous_screen_run=RUN,previous_screen_viper_revision=REV,student_retraining=False,
        checkpoint_curve=[16,20],scorer_grid=[(.2,4.)],gain_shrinkage=[0.,*SHRINK],
        curve_training='No student or teacher training; restore the exact epoch16 and epoch20 checkpoints.',
        calibration='Fit one positive scalar per student using only FIT: row-center response=coefficients@decoder.T and residual=FIT_truth-fixed_shift, then a=sum(response*residual)/sum(response^2). Use gain=1+shrink*(a-1). No intercept, no per-gene slopes, no new control-state/shift fit.',
        control_route='Cluster predictions, ctrl19 and gene shift are byte-identical pinned inputs. Only the retrieved response component receives the scalar.',
        selection='User-authorized paired mean HOLD, same shrinkage and epoch for all3 seeds; same TUNE guardrail as prior screens.')
    c.write(args.out/'protocol.json',protocol)


def fit_gain(prediction,ctx,truth):
    np.testing.assert_array_equal(prediction['fit']['perts'],truth['perts'])
    x=np.asarray(prediction['fit']['coefficients']@ctx['decoder'].T,np.float64)
    y=np.asarray(truth['gene_delta'],np.float64)-np.asarray(ctx['shifts']['fit'],np.float64)
    x-=x.mean(1,keepdims=True);y-=y.mean(1,keepdims=True)
    value=float(np.sum(x*y)/np.sum(x*x));assert np.isfinite(value) and value>0
    return value


def corrected(prediction,ctx,gain):
    result={}
    for v in s.SPLITS:
        r={k:x for k,x in prediction[v].items()}
        for suffix in ('','_q_only'):
            r['coefficients'+suffix]=np.asarray(gain*prediction[v]['coefficients'+suffix],np.float32)
            if v!='fit':r['gene_delta'+suffix]=np.asarray(r['coefficients'+suffix]@ctx['decoder'].T+ctx['shifts'][v],np.float32)
        result[v]=r
    return result


def run(args):
    s.a.b.guard();ctx=s.data(args.out);fit=c.load(args.out/'parent/labels/fit.npz');tune=c.load(args.out/'parent/labels/tune.npz');rows=[]
    for seed in s.SEEDS:
        for epoch in (16,20):
            path=s.checkpoint_path(args.out,seed,epoch);model=c.gap.pinned.initialize('baseline',seed,ctx['device']);model.load_state_dict(torch.load(path,map_location='cuda',weights_only=False)['state_dict']);model.eval()
            raw=s.record(args,model,ctx,seed,epoch,.2,4.,[]);raw.update(upstream_arm=raw['arm'],student_retrained=False,readout_fitted=False,gain_shrinkage=0.,response_gain=1.,response_gain_fit=None)
            rows.append(raw);prediction={v:c.load(args.out/'arms'/raw['arm']/(v+'.npz')) for v in s.SPLITS};gain=fit_gain(prediction,ctx,fit)
            for shrink in SHRINK:
                amount=1+shrink*(gain-1);config=f'e{epoch}_gain{int(shrink*100)}';arm=f'{config}_s{seed}';folder=args.out/'arms'/arm;folder.mkdir(parents=True)
                pred=corrected(prediction,ctx,amount)
                for v in s.SPLITS:c.save(folder/(v+'.npz'),**pred[v])
                row=copy.deepcopy(raw);row.update(arm=arm,config=config,tune_PD=float(c.panel.pearson_delta(pred['tune']['gene_delta'],tune['gene_delta'])),
                    coefficient_row_correlation={v:float(c.panel.pearson_rows(pred[v]['coefficients'],ctx['targets'][v].cpu().numpy()).mean()) for v in ('fit','tune')},
                    hold_prediction_sha256=c.base.sha(folder/'hold.npz'),readout_fitted=True,gain_shrinkage=shrink,response_gain=amount,response_gain_fit=gain,
                    changed_components=['readout.response_component_gain']+(['student.checkpoint_epoch'] if epoch!=16 else []))
                c.write(folder/'calibration.json',{'response_gain':amount,'FIT_fitted_gain':gain,'shrinkage':shrink,'FIT_only':True,'control_shift_changed':False})
                c.write(folder/'metrics_before_HOLD.json',row);rows.append(row)
                print('SHARED_GAIN_TUNE',arm,row['tune_PD'],'GAIN',amount,flush=True)
    c.write(args.out/'metrics_before_HOLD.json',rows)
    c.write(args.out/'prediction_freeze.json',{'all_predictions_frozen':True,'new_prediction_HOLD_truth_opened':False,
        'selection_uses_HOLD_after_this_freeze':True,'prediction_hashes':{v['arm']:v['hold_prediction_sha256'] for v in rows}})


def evaluate(args):
    s.evaluate(args);rows=c.panel.read_json(args.out/'results.json');truth=c.load(args.out/'parent/labels/hold.npz')
    for row in rows:
        pred=c.load(args.out/'arms'/row['upstream_arm']/'hold.npz')
        row['step02_hold_PD']=float(c.panel.pearson_delta(pred['gene_delta'],truth['gene_delta']))
        row['step03_mode']='Single FIT-fitted response-amplitude scalar; gene shift unchanged' if row['readout_fitted'] else 'No added calibration'
    c.write(args.out/'results.json',rows)


def verify(args):
    s.a.b.guard();ctx=s.data(args.out);teacher=s.teacher_replay(args.out);fit=c.load(args.out/'parent/labels/fit.npz');cache={};rows=c.panel.read_json(args.out/'results.json')
    for row in rows:
        key=(row['seed'],row['student_epoch'])
        if key not in cache:
            path=args.out/row['checkpoint'];assert c.base.sha(path)==row['checkpoint_sha256']
            model=c.gap.pinned.initialize('baseline',row['seed'],ctx['device']);model.load_state_dict(torch.load(path,map_location='cuda',weights_only=False)['state_dict']);model.eval()
            prediction,_=s.predict(model,ctx,.2,4.);cache[key]=(prediction,fit_gain(prediction,ctx,fit))
        prediction,gain=cache[key]
        if row['readout_fitted']:
            assert gain==row['response_gain_fit'];amount=1+row['gain_shrinkage']*(gain-1);assert amount==row['response_gain'];actual=corrected(prediction,ctx,amount)
        else:actual=prediction
        for v in s.SPLITS:
            for k,value in c.load(args.out/'arms'/row['arm']/(v+'.npz')).items():np.testing.assert_array_equal(actual[v][k],value)
    c.write(args.out/'runner_verification.json',{'verified':True,'maximum_absolute_error':0.,'teacher':teacher,'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],
        'scope':'Same shared Family64, teacher keys,6 archived students,6 FIT scalar fits, and all30 response-gain arm/seed predictions: exact fresh-process replay.',
        'selection_uses_HOLD':True,'HOLD_is_independent_test':False,'control_shift_changed':False})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','run','evaluate','verify'));p.add_argument('--out',type=Path,required=True);args=p.parse_args();c.base.seed_all(123460);globals()[args.phase](args)
if __name__=='__main__':main()
