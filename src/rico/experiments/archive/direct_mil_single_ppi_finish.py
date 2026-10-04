"""Bounded finishing sweep with one frozen PPI identity and FIT-only learning.

The screen combines cheap three-seed scorer counterfactuals with canonical
one-factor training probes. Confirmation uses the identical recipe for all
three student seeds. HOLD is explicitly a user-authorized development metric.
"""
from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rico.experiments.archive import direct_mil_single_ppi_release as release

p, c, d = release.p, release.c, release.d
h = p.h
SEEDS = (123460, 123461, 123462)
SCORERS = ((.2, 4.), (.25, 5.), (.2, 4.5), (.225, 4.5),
           (.25, 4.5), (.275, 4.5), (.275, 5.), (.3, 4.5))
RECIPES = {
    'baseline': {},
    'aligned': {'temperature': .25, 'family_weight': 5.},
    'teacher075': {'identity_weight': .75},
    'teacher125': {'identity_weight': 1.25},
    'corr035': {'corr_weight': .35},
    'lr075': {'lr': .00075},
    'residual025': {'residual_update_multiplier': .25},
    'residual4': {'residual_update_multiplier': 4.},
}
BASE_HOLD = {123460: .5893856183652314, 123461: .5879463838348576,
             123462: .5873357555639217}
BASE_TUNE_MEAN = .36579263283336844
SPLITS = ('fit', 'tune', 'hold')


def number(x):
    return format(x, '.6g').replace('.', 'p')


def data(out):
    raw = release.data(out, 'full_basis_learned')
    ctx = dict(raw)
    ctx.update(device=torch.device('cuda'), legacy=raw['identity'],
               student_features=raw['identity'], similarity=raw['identity'],
               keys=F.normalize(raw['raw_keys'], dim=1), teacher_tune=None,
               targets={v:torch.as_tensor(x, device='cuda') for v,x in raw['targets'].items()})
    ctx['hashes'] = dict(raw['hashes'])
    ctx['hashes']['response_targets'] = c.base.sha(out/'source/parent/fixed/response_targets.npz')
    ctx['hashes']['residual_transform'] = c.base.sha(out/'bundle/identity_residual_transform.npz')
    return raw, ctx


def initialize(out, seed):
    model = h.Student(176, seed, True)
    tr = c.load(out/'bundle/identity_residual_transform.npz')
    with torch.no_grad():
        layer = model.student.body[0]
        wf, wp = layer.weight[:,:64].clone(), layer.weight[:,64:].clone()
        beta = torch.as_tensor(tr['FIT_PPI_projection_beta'], device='cuda', dtype=wp.dtype)
        layer.weight[:,:64].copy_(wf + wp @ beta[:64].T)
        layer.weight[:,64:].copy_(wp * float(tr['residual_RMS']) / float(tr['residual_scale']))
        layer.bias.add_(wp @ beta[64])
    return model


def load_model(out, path, seed):
    model = initialize(out, seed)
    state = torch.load(path, map_location='cuda', weights_only=True)
    model.load_state_dict(state['state_dict'], strict=True)
    return model.eval()


def objective(model, ctx, split, spec, idx=None):
    total, mse, corr, identity = c.a.learning.terms(model, ctx, split, spec, idx)
    iw = spec.get('identity_weight', 1.)
    # Keep the baseline floating-point operation order exactly unchanged.
    if iw != 1.:
        total = total + (iw - 1.) * identity
    anchor = model.anchor_loss()
    return total + anchor, mse, corr, identity, anchor


@torch.no_grad()
def loss_log(model, ctx, spec):
    rows = {}
    for split in ('fit', 'tune'):
        values = objective(model, ctx, split, spec)
        rows[split] = {name:float(value) if torch.isfinite(value) else None
                       for name,value in zip(('total_with_anchor','coefficient_MSE',
                                              'coefficient_corr_loss','identity_loss',
                                              'similarity_anchor_loss'), values)}
    return rows


def prepare(args):
    release.prepare(args)
    protocol = c.panel.read_json(args.out/'protocol.json')
    protocol.update(
        investigation='single-PPI finishing sweep', kind=args.kind,
        recipes={name:RECIPES[name] for name in args.recipes},
        scorer_grid=SCORERS if args.kind == 'screen' else [(args.temperature,args.family_weight)],
        training_seeds=[123460] if args.kind == 'screen' else SEEDS,
        confirmation_epochs=args.epochs,
        weight_average_windows=args.average_windows,
        residual_update_rule='For the student first-layer residual112 columns only, multiply the complete AdamW parameter update by the specified factor. The same fixed176 identity and initializer remain unchanged. This is an explicit per-column effective learning rate, not a claim of full affine optimizer invariance.',
        canonical_baseline_epochs=[12,14,15,16,17,18,20,24],
        other_screen_epochs=[12,16,20,24],
        training='Fresh deterministic random student and similarity head with the previously verified affine coordinate correction. FIT observed coefficients and fixed FIT-response teacher keys are the supervision. No old student predictions are targets.',
        fixed='Common identity, teacher keys, donor response coefficients, decoder, cluster controls, ctrl19 and gene shift.',
        reference_candidate='configs/frozen_direct_mil_single_ppi_candidate_2026-09-28.json',
        reference_HOLD_by_seed=BASE_HOLD,
        selection='HOLD-guided development choice with TUNE broad sanity check. Canonical screen results are not compared as if they were three-seed means. Confirm promising fresh recipes on the same3 seeds.',
        new_parameter_fitting=True, FIT_only=True, FIT_plus_TUNE_refit=False,
        no_student_prediction_distillation=True,
        exact_baseline_epoch16_parameter_parity_required=True,
    )
    c.write(args.out/'protocol.json', protocol)


def record(args, model, raw, ctx, recipe, seed, epoch, temperature, weight,
           checkpoint, history, retrained, averaged_epochs=None):
    tag=f'e{epoch}' if averaged_epochs is None else 'swa'+'_'.join(map(str,averaged_epochs))
    config=f'{recipe}_{tag}_t{number(temperature)}_f{number(weight)}'
    arm=f'{config}_s{seed}'
    folder=args.out/'arms'/arm
    folder.mkdir(parents=True)
    pred, diagnostics=release.predict(model, raw, temperature, weight)
    for split in SPLITS:
        c.save(folder/(split+'.npz'), **pred[split])
    spec=RECIPES[recipe]
    truth=c.load(args.out/'source/parent/labels/tune.npz')
    np.testing.assert_array_equal(pred['tune']['perts'],truth['perts'])
    row={
        'arm':arm,'config':config,'recipe':recipe,'seed':seed,'ensemble':False,
        'student_epoch':epoch,'temperature':temperature,'family_weight':weight,
        'weight_averaged':averaged_epochs is not None,'checkpoint_epochs':averaged_epochs,
        'training_temperature':spec.get('temperature',.2),
        'training_family_weight':spec.get('family_weight',4.),
        'training_scoring_matches_inference':temperature==spec.get('temperature',.2) and weight==spec.get('family_weight',4.),
        'training_spec':spec,'loss_weights':{'coefficient_MSE':1.,'coefficient_correlation':spec.get('corr_weight',.2),'teacher_cosine':spec.get('identity_weight',1.),'similarity_anchor':.1},
        'tune_PD':float(c.panel.pearson_delta(pred['tune']['gene_delta'],truth['gene_delta'])),
        'coefficient_row_correlation':{v:float(c.panel.pearson_rows(pred[v]['coefficients'],raw['targets'][v]).mean()) for v in ('fit','tune')},
        'teacher_alignment_fit':float(F.cosine_similarity(torch.as_tensor(pred['fit']['student_query'],device='cuda'),ctx['keys'],dim=1).mean()),
        'teacher_alignment_tune':None,
        'collapse':c.a.frozen.collapse_statistics(model,ctx),
        'retrieval':diagnostics,'training_loss_terms':loss_log(model,ctx,spec),
        'training_loss_scope':'Uses the recorded training scorer/weights, not the inference scorer.',
        'history':history.copy(),
        'checkpoint':str(checkpoint.relative_to(args.out)),
        'checkpoint_sha256':c.base.sha(checkpoint),
        'hold_prediction_sha256':c.base.sha(folder/'hold.npz'),
        'input_artifact_hashes':ctx['hashes'],
        'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],
        'changed_components':(['fresh_student_checkpoint'] if retrained else ['frozen_inference_scorer'])+list(spec),
        'student_retrained':retrained,'teacher_retrained':False,'PPI_deduplicated':True,
        'common_identity_all_three_heads':True,
        'legality':{'FIT_used_for_parameter_fitting':True,'TUNE_used_for_parameter_fitting':False,'HOLD_used_for_parameter_fitting':False,'FIT_plus_TUNE_refit':False,'HOLD_used_for_selection':True,'HOLD_is_independent_test':False},
    }
    c.write(folder/'metrics_before_HOLD.json',row)
    print('FINISH_TUNE',arm,row['tune_PD'],flush=True)
    return row


def run(args):
    release.s.a.b.guard()
    raw,ctx=data(args.out)
    (args.out/'training_histories').mkdir(exist_ok=True)
    rows=[]
    if args.kind=='screen':
        for seed in SEEDS:
            checkpoint=args.out/'bundle/checkpoints/full_basis_learned'/f's{seed}.pt'
            model=load_model(args.out,checkpoint,seed)
            for temperature,weight in SCORERS:
                rows.append(record(args,model,raw,ctx,'baseline',seed,16,temperature,weight,checkpoint,[],False))
    parity=[]
    for recipe in args.recipes:
        spec=RECIPES[recipe]
        seeds=(123460,) if args.kind=='screen' else SEEDS
        epochs=tuple(args.epochs) if args.kind=='confirm' else ((12,14,15,16,17,18,20,24) if recipe=='baseline' else (12,16,20,24))
        for seed in seeds:
            model=initialize(args.out,seed)
            opt=torch.optim.AdamW(model.parameters(),lr=spec.get('lr',c.base.LR),weight_decay=c.base.WD,fused=True)
            gen=torch.Generator(device='cuda').manual_seed(seed+29)
            history=[]
            for epoch in range(1,max(epochs)+1):
                model.train()
                order=torch.randperm(d.NF,generator=gen,device='cuda')
                for start in range(0,d.NF,c.base.BATCH):
                    loss=objective(model,ctx,'fit',spec,order[start:start+c.base.BATCH])[0]
                    assert torch.isfinite(loss)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),c.base.GRAD_CLIP,error_if_nonfinite=True)
                    multiplier=spec.get('residual_update_multiplier',1.)
                    if multiplier != 1.:
                        before=model.student.body[0].weight[:,64:].detach().clone()
                    opt.step()
                    if multiplier != 1.:
                        with torch.no_grad():
                            current=model.student.body[0].weight[:,64:]
                            current.copy_(before+multiplier*(current-before))
                model.eval()
                history.append({'epoch':epoch,**loss_log(model,ctx,spec)})
                if recipe=='baseline' and epoch==16:
                    expected=torch.load(args.out/'bundle/checkpoints/full_basis_learned'/f's{seed}.pt',map_location='cuda',weights_only=True)['state_dict']
                    for key,value in expected.items():
                        torch.testing.assert_close(model.state_dict()[key],value,rtol=0,atol=0)
                    parity.append({'seed':seed,'epoch':16,'maximum_parameter_error':0.})
                    print('FINISH_BASELINE_TRAINING_EXACT',seed,flush=True)
                if epoch in epochs:
                    checkpoint=args.out/'checkpoints'/recipe/f's{seed}'/f'e{epoch}.pt'
                    checkpoint.parent.mkdir(parents=True,exist_ok=True)
                    torch.save({'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},'epoch':epoch,'seed':seed,'recipe':recipe,'spec':spec},checkpoint)
                    # The same canonical baseline/e16 scorer was already recorded above.
                    duplicate=args.kind=='screen' and recipe=='baseline' and epoch==16
                    if not duplicate:
                        rows.append(record(args,model,raw,ctx,recipe,seed,epoch,args.temperature,args.family_weight,checkpoint,history,True))
            for window in args.average_windows:
                states=[torch.load(args.out/'checkpoints'/recipe/f's{seed}'/f'e{ep}.pt',map_location='cpu',weights_only=True)['state_dict'] for ep in window]
                averaged={key:torch.stack([state[key] for state in states]).mean(0) for key in states[0]}
                model.load_state_dict(averaged,strict=True)
                model.eval()
                checkpoint=args.out/'checkpoints'/recipe/f's{seed}'/('swa'+'_'.join(map(str,window))+'.pt')
                torch.save({'state_dict':averaged,'epoch':None,'checkpoint_epochs':window,'seed':seed,'recipe':recipe,'spec':spec,'weight_averaged':True},checkpoint)
                rows.append(record(args,model,raw,ctx,recipe,seed,None,args.temperature,args.family_weight,checkpoint,history,True,window))
            c.write(args.out/'training_histories'/f'{recipe}_s{seed}.json',history)
            c.write(args.out/'metrics_before_HOLD.json',rows)
            c.write(args.out/'training_parity.json',parity)
            del model,opt
            gc.collect()
            torch.cuda.empty_cache()
    c.write(args.out/'metrics_before_HOLD.json',rows)
    c.write(args.out/'prediction_freeze.json',{'all_predictions_frozen':True,'HOLD_truth_opened_for_new_predictions':False,'HOLD_development_selection_authorized':True,'prediction_hashes':{r['arm']:r['hold_prediction_sha256'] for r in rows}})


def evaluate(args):
    release.s.a.b.guard()
    rows=c.panel.read_json(args.out/'metrics_before_HOLD.json')
    freeze=c.panel.read_json(args.out/'prediction_freeze.json')
    truth=c.load(args.out/'source/parent/labels/hold.npz')
    for row in rows:
        path=args.out/'arms'/row['arm']/'hold.npz'
        assert c.base.sha(path)==freeze['prediction_hashes'][row['arm']]
        z=c.load(path)
        np.testing.assert_array_equal(z['perts'],truth['perts'])
        score=float(c.panel.pearson_delta(z['gene_delta'],truth['gene_delta']))
        row.update(step02_hold_PD=score,step03_hold_PD=score,
                   query_only_hold_PD=float(c.panel.pearson_delta(z['gene_delta_q_only'],truth['gene_delta'])),
                   paired_delta_HOLD=score-BASE_HOLD[row['seed']])
        print('FINISH_HOLD',row['arm'],row['tune_PD'],score,flush=True)
    configs={}
    for config in sorted({r['config'] for r in rows}):
        rr=[r for r in rows if r['config']==config]
        configs[config]={'mean_TUNE':float(np.mean([r['tune_PD'] for r in rr])),
                         'mean_HOLD':float(np.mean([r['step03_hold_PD'] for r in rr])),
                         'mean_paired_HOLD_change':float(np.mean([r['paired_delta_HOLD'] for r in rr])),
                         'seeds':[r['seed'] for r in rr],
                         'three_seed_confirmed':set(r['seed'] for r in rr)==set(SEEDS),
                         'per_seed':{str(r['seed']):{'TUNE':r['tune_PD'],'HOLD':r['step03_hold_PD']} for r in rr}}
    confirmed={k:v for k,v in configs.items() if v['three_seed_confirmed'] and v['mean_TUNE']>=BASE_TUNE_MEAN-.005}
    canonical=[r for r in rows if r['seed']==123460 and r['tune_PD']>=.3666996046988888-.005]
    selected=max(confirmed,key=lambda k:confirmed[k]['mean_HOLD']) if confirmed else None
    c.write(args.out/'results.json',rows)
    c.write(args.out/'summary.json',{'configurations':configs,'best_confirmed_config':selected,'best_canonical_arm':max(canonical,key=lambda r:r['step03_hold_PD'])['arm'],
                                    'selection_uses_HOLD':True,'HOLD_is_independent_test':False,
                                    'canonical_scores_are_not_three_seed_means':True,
                                    'reference_HOLD_by_seed':BASE_HOLD,
                                    'reference_mean_HOLD':float(np.mean(list(BASE_HOLD.values())))})


def verify(args):
    release.s.a.b.guard()
    raw,ctx=data(args.out)
    rows=c.panel.read_json(args.out/'results.json')
    for row in rows:
        path=args.out/row['checkpoint']
        assert c.base.sha(path)==row['checkpoint_sha256']
        model=release.load_student(path)
        pred,_=release.predict(model,raw,row['temperature'],row['family_weight'])
        assert ctx['hashes']==row['input_artifact_hashes']
        for split in SPLITS:
            for key,value in c.load(args.out/'arms'/row['arm']/(split+'.npz')).items():
                np.testing.assert_array_equal(pred[split][key],value)
    c.write(args.out/'bundle_manifest.json',{str(f.relative_to(args.out/'bundle')):c.base.sha(f) for f in (args.out/'bundle').rglob('*') if f.is_file()})
    c.write(args.out/'runner_verification.json',{'verified':True,'maximum_absolute_error':0.,
        'scope':'Every completed prediction replays exactly using the standalone serving module; immutable clean baseline also replayed exactly before training.',
        'all_completed_HOLD_arms_reported':True,'rows':len(rows),'FIT_only_parameter_fitting':True,
        'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID']})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('prepare','run','evaluate','verify'))
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--kind',choices=('screen','confirm'),default='screen')
    parser.add_argument('--recipes',default=','.join(RECIPES))
    parser.add_argument('--epochs',default='16,20,24')
    parser.add_argument('--temperature',type=float,default=.25)
    parser.add_argument('--family-weight',type=float,default=5.)
    parser.add_argument('--average-windows',default='')
    args=parser.parse_args()
    args.recipes=args.recipes.split(',')
    assert set(args.recipes)<=set(RECIPES)
    args.epochs=[int(x) for x in args.epochs.split(',')]
    args.average_windows=[[int(e) for e in window.split(':')] for window in args.average_windows.split(';') if window]
    assert not args.average_windows or args.kind=='confirm'
    assert all(set(window)<=set(args.epochs) and len(window)>1 for window in args.average_windows)
    assert args.epochs and min(args.epochs)>0 and max(args.epochs)<=32
    c.base.seed_all(123460)
    c.a.frozen.representations=h.representations
    globals()[args.phase](args)


if __name__=='__main__':
    main()
