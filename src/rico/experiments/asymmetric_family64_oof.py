"""Family64 cross-fitting diagnostic for K=[0,Robs,F], Q=[0,0,F].

This deliberately freezes the full-FIT response coordinate system and shift
predictor. It cross-fits the Family64 regression and its source/output scaling,
NOT every supervised upstream stage. TUNE is deployment-routed; HOLD responses
are never decoded. Standalone experiment with immutable receipts, not a native
Viper stage. No accepted artifact is overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from rico.domain.hopfield import HopfieldEncoder, configure_reproducible_torch
from rico.domain.response_targets import _ridge_predict
from rico.identifiers import load_gene_catalog
from rico.priors import family64 as family_module
from rico.priors.family64 import (
    Family64Config, load_prior_build, _standardize_family64_sources,
    _grouped_ridge_predictions, _direct_svd64_coefficient_targets,
)

EXP = Path('/home/machina/rico-controlstate-stopping-experiment')
ROOT = EXP / 'family64_compact_retune/r1e5_p0125'
PROD = Path('/home/machina/rico')
SOURCE = EXP / 'focused_rf_key_f_query'
SEEDS = (123457, 123458, 123459)
NAMES = ('gene_family', 'ppi_spectral', 'grn_ppr_src', 'corum')
ARMS = ('historical', 'fold_bank_control', 'fold_oof_family')
EPOCHS = (1, 10, 20, 30, 40, 50, 60, 70, 80, 90)
TOPKS = (200, 300, 400, 600, 800, 960, 1200, 1600)
REGIMES = (
    ('adaptive_current', True, .055, .05, .40, .70),
    ('adaptive_moderate', True, .055, .04, .30, .70),
    ('fixed_040', False, .040, .05, .40, .70),
    ('fixed_055', False, .055, .05, .40, .70),
    ('fixed_070', False, .070, .05, .40, .70),
)
PINNED = {
    'descriptor': 'd25827c0b22f5af4a32e6fdd0a1f45e94cc97f26a0655aec6bd77c7377b50b43',
    'family': 'ecd5d4b79a5aeb8034c4eb6b71fe0520615c1978bc823b27967d09b30df70e5c',
    'target': 'bd41feccfb2912e3165de94edbae18b82c9727731dcff847c7dc864a505c078c',
    'control': 'd8d86886f42175c98b7fa33c98b2b8526745039752f61fca36d3ef2ec658c36e',
    'scoring': 'cab3e8d540bd9f7f17d32047de896fa4ebe00387efae98277b468995f41cad66',
    'source_checkpoint': '234ab8588ad35c07338b4e99cd4e0e16887f72bf29bd927b7ab7d85473381bd6',
}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def digest(x: np.ndarray) -> str:
    a = np.ascontiguousarray(x)
    return hashlib.sha256(str(a.dtype).encode() + repr(a.shape).encode() + a.tobytes()).hexdigest()


def state_sha(state: dict) -> str:
    h = hashlib.sha256()
    for name in sorted(state):
        h.update(name.encode()); h.update(state[name].detach().cpu().numpy().tobytes())
    return h.hexdigest()


def save_json(path: Path, obj: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + '\n')
    temporary.replace(path)


def log(tag: str, obj: dict) -> None:
    print(tag, json.dumps(obj, sort_keys=True, allow_nan=False), flush=True)


def code_receipt() -> dict:
    paths = [Path(__file__), Path(family_module.__file__),
             Path(inspect.getfile(HopfieldEncoder)), Path(inspect.getfile(configure_reproducible_torch)),
             Path(inspect.getfile(_ridge_predict))]
    return {str(p): sha(p) for p in paths}


def load_inputs() -> dict:
    paths = dict(descriptor=ROOT/'cluster64_gnn.npz', raw_descriptor=ROOT/'cluster64.npz',
        family=ROOT/'family64.npz', target=ROOT/'response_target_bundle.npz',
        control=ROOT/'ctrl19_holdout.npz', scoring=EXP/'strict_fit_only_1500/global_control_scoring_truth.npz',
        catalog=PROD/'inputs/regenerated/gene_catalog.json',
        source_checkpoint=SOURCE/'frozen_encoder.pt', source_config=SOURCE/'frozen_config.json')
    paths.update({n: PROD/'inputs/regenerated/priors'/f'{n}.npz' for n in NAMES})
    paths['grn_ppr_src'] = Path('/home/machina/rico-fullstack-controlstate-ablation/correct_0580_shared/grn_ppr_src.npz')
    manifest = {k: dict(path=str(p), sha256=sha(p)) for k, p in paths.items()}
    for k, expected in PINNED.items():
        if manifest[k]['sha256'] != expected:
            raise RuntimeError('pinned source changed: ' + k)
    with np.load(paths['descriptor'], allow_pickle=False) as z:
        fit, tune = z['feature_fit'].copy(), z['feature_tune'].copy()
        axis, tune_axis = z['perts_fit'].astype(str), z['perts_tune'].astype(str)
    with np.load(paths['raw_descriptor'], allow_pickle=False) as z:
        response = z['feature_fit'][:, 64:128].copy()
        np.testing.assert_array_equal(z['perts_fit'].astype(str), axis)
    with np.load(paths['family'], allow_pickle=False) as z:
        family_fit, family_tune = z['family64_fit'].copy(), z['family64_tune'].copy()
        ids, tune_ids = z['hgnc_ids_fit'].astype(str), z['hgnc_ids_tune'].astype(str)
        np.testing.assert_array_equal(z['perts_fit'].astype(str), axis)
        np.testing.assert_array_equal(z['perts_tune'].astype(str), tune_axis)
    with np.load(paths['target'], allow_pickle=False) as z:
        coefficient, values, shift_fit = (z[k].copy() for k in
            ('coefficient_targets_fit', 'matched_delta_fit', 'gene_shift_fit'))
        np.testing.assert_array_equal(z['perts_fit'].astype(str), axis)
        np.testing.assert_array_equal(z['perts_tune'].astype(str), tune_axis)
        gene_axis = z['response_gene_ids'].astype(str)
    with np.load(paths['control'], allow_pickle=False) as z:
        control_fit = z['ctrl19_fit'].copy()
        control_tune = (z['cluster_probability_tune'] @ z['cluster_decoder']).astype(np.float32)
        np.testing.assert_array_equal(z['perts_fit'].astype(str), axis)
        np.testing.assert_array_equal(z['perts_tune'].astype(str), tune_axis)
    shift = _ridge_predict(control_fit, shift_fit, control_tune, .1).astype(np.float32)
    with np.load(paths['scoring'], allow_pickle=False) as z:
        truth = z['global_delta_tune'].copy()
        np.testing.assert_array_equal(z['perts_tune'].astype(str), tune_axis)
        np.testing.assert_array_equal(z['response_gene_ids'].astype(str), gene_axis)
    if fit.shape != (1427,192) or tune.shape != (357,192) or coefficient.shape != (1427,210):
        raise ValueError('unexpected input shapes')
    np.testing.assert_array_equal(response, fit[:,64:128])
    if len(set(ids)) != len(ids) or set(ids) & set(tune_ids):
        raise ValueError('invalid perturbation partition')
    config = json.loads(paths['source_config'].read_text())
    if config['source_commit'] != 'eb529e1f417c624309a1c8c820838e27fcec9244':
        raise RuntimeError('wrong asymmetric source variant')
    return dict(paths=paths, manifest=manifest, fit=fit, tune=tune, response=response,
        family_fit=family_fit, family_tune=family_tune, ids=ids, tune_ids=tune_ids,
        axis=axis, tune_axis=tune_axis, coefficient=coefficient, values=values,
        shift=shift, truth=truth, source_config=config)


def ridge_config() -> Family64Config:
    return Family64Config(source_names=NAMES, penalties={n:(.125 if n=='ppi_spectral' else 1.) for n in NAMES},
        ridge_scale=100000., dimensions=64, target_mode='direct_whiten_svd64',
        refit_scope='fit_only', compute_device='cuda')


def source_matrix(data: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    catalog = load_gene_catalog(data['paths']['catalog'])
    rows = {g.hgnc_id:i for i,g in enumerate(catalog.genes)}
    fi, ti = [np.array([rows[x] for x in data[k]], dtype=np.int64) for k in ('ids','tune_ids')]
    parts, tunes, widths = [], [], {}
    expected = tuple(g.hgnc_id for g in catalog.genes)
    for name in NAMES:
        block = load_prior_build(data['paths'][name], catalog=catalog)
        if tuple(block.hgnc_ids) != expected:
            raise ValueError('prior axis mismatch')
        a = np.asarray(block.matrix, dtype=np.float32)
        parts.append(a[fi]); tunes.append(a[ti]); widths[name] = a.shape[1]
    return np.concatenate(parts,1), np.concatenate(tunes,1), widths


def fit_family(raw: np.ndarray, targets: np.ndarray, support: np.ndarray,
               query: np.ndarray, widths: dict) -> tuple[np.ndarray, np.ndarray]:
    # Slice before fitting any source scaling or response regression. Fixed target
    # coordinates are an explicit conditional boundary, not claimed to be OOF.
    augmented = _standardize_family64_sources({'fit':raw[support], 'query':query})
    result = _grouped_ridge_predictions(augmented, {'fit':targets[support]}, widths, ridge_config())
    return result['fit'], result['query']


def scale_family(support_prediction: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    mean = support_prediction.mean(0,keepdims=True)
    scale = np.maximum(support_prediction.std(0,keepdims=True), 1e-6)
    return (1.4 * (prediction-mean)/scale).astype(np.float32)


def prepare(out: Path) -> None:
    if (out/'prepared.json').exists() or (out/'experiment_spec.json').exists():
        raise FileExistsError('refusing to overwrite experiment preparation')
    out.mkdir(parents=True,exist_ok=True)
    data = load_inputs()
    plan = dict(study='asymmetric_family64_oof', source_run='36057834028',
        source_commit='eb529e1f417c624309a1c8c820838e27fcec9244',
        model='one shared HopfieldEncoder; Q=[0,0,F]; K=[0,observed Response64,F]',
        seeds=SEEDS, fold_seed=123457, folds=5, arms=ARMS, updates=90,
        loss='unchanged FIT response-coefficient neighborhood donor KL; re-normalized over allowed donors',
        training_temperature=.041, target_temperature=.043, target_topk=1600,
        optimizer=dict(name='AdamW',lr=2e-4,weight_decay=1e-3,fused=True,gradient_clip=5),
        selection_epochs=EPOCHS, inference_topks=TOPKS, inference_regimes=REGIMES,
        matched_control='same excluded query fold, loss normalization, 90 optimizer steps and initial parameters; original full-FIT Family64',
        fold_update='sum query-count-weighted losses for all five folds, then one optimizer step',
        crossfit_scope='Family64 grouped ridge plus source normalization and output normalization; both query and support keys',
        frozen=['210D response basis','64D response target projection/whitening','observed Response64 coordinates',
                'coefficient teacher geometry','external prior versions','control/shift model','full-FIT inference descriptors'],
        limitation='Partial cross-fitting conditional on frozen full-FIT response geometry, not end-to-end fold independence.',
        tune='predicted control state -> FIT-only shift ridge at penalty 0.1; observed global response for scoring only',
        hold_evaluation=False, promotion=False, code=code_receipt(), inputs=data['manifest'],
        repository_commit=os.environ.get('GITHUB_SHA'),run_id=os.environ.get('GITHUB_RUN_ID'))
    save_json(out/'experiment_spec.json',plan)
    log('OOF_PLAN',{k:plan[k] for k in ('study','arms','seeds','crossfit_scope','limitation','hold_evaluation')})
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    raw, tune_raw, widths = source_matrix(data)
    target64 = _direct_svd64_coefficient_targets({'fit':data['coefficient']},64,
        whiten=True,refit_scope='fit_only')['fit']
    all_rows = np.arange(len(raw))
    full_fit, full_tune = fit_family(raw,target64,all_rows,tune_raw,widths)
    parity = {}
    for name, rebuilt, original in [('fit',full_fit,data['family_fit']),('tune',full_tune,data['family_tune'])]:
        delta = rebuilt-original
        parity[name] = dict(rmse=float(np.sqrt(np.mean(delta.astype(np.float64)**2))),max_abs=float(np.max(np.abs(delta))))
        np.testing.assert_allclose(rebuilt,original,rtol=1e-4,atol=2e-6)
    scaled_fit = scale_family(full_fit,full_fit)
    scaled_tune = scale_family(full_fit,full_tune)
    for name,a,b in [('fit',scaled_fit,data['fit'][:,128:]),('tune',scaled_tune,data['tune'][:,128:])]:
        parity[name]['descriptor_rmse'] = float(np.sqrt(np.mean((a-b).astype(np.float64)**2)))
        np.testing.assert_allclose(a,b,rtol=3e-4,atol=3e-4)
    rng=np.random.default_rng(123457)
    folds=np.empty(len(raw),dtype=np.int64); folds[rng.permutation(len(raw))]=np.arange(len(raw))%5
    matrix, rows = [], []
    for fold in range(5):
        support=np.flatnonzero(folds!=fold); hidden=np.flatnonzero(folds==fold)
        fit_pred, pred = fit_family(raw,target64,support,raw,widths)
        scaled=scale_family(fit_pred,pred)
        poisoned=target64.copy(); poisoned[hidden]+=10000.
        fit_poison, pred_poison = fit_family(raw,poisoned,support,raw,widths)
        np.testing.assert_array_equal(pred,pred_poison)
        np.testing.assert_array_equal(scaled,scale_family(fit_poison,pred_poison))
        matrix.append(scaled)
        difference=scaled[hidden]-data['fit'][hidden,128:]
        row=dict(fold=fold,query_count=len(hidden),support_count=len(support),
            support_ids_sha256=digest(data['ids'][support]),query_ids_sha256=digest(data['ids'][hidden]),
            hidden_label_poison_max_abs=float(np.max(np.abs(pred-pred_poison))),
            query_descriptor_change_rmse=float(np.sqrt(np.mean(difference.astype(np.float64)**2))))
        rows.append(row); log('OOF_FOLD',row)
    # Positive control ensures the poisoned targets can change a fit that sees them.
    poisoned=target64.copy(); poisoned[folds==0]+=10000.
    _, affected=fit_family(raw,poisoned,all_rows,tune_raw,widths)
    positive=float(np.max(np.abs(affected-full_tune)))
    if positive <= 1:
        raise RuntimeError('label poison positive control failed')
    np.savez_compressed(out/'fold_family64.npz',folds=folds,family=np.stack(matrix),
        target64=target64,ids=data['ids'],raw_full_fit=full_fit,raw_full_tune=full_tune)
    checks=dict(full_family_reconstruction=parity,folds=rows,poison_positive_control_max_abs=positive,
        hold_response_arrays_decoded=0,source_widths=widths,
        caveat='Poison checks condition on frozen full-FIT response coordinates; no full pipeline independence claim.')
    save_json(out/'preparation_checks.json',checks)
    receipt=dict(status='prepared',code=code_receipt(),inputs=data['manifest'],
        spec_sha256=sha(out/'experiment_spec.json'),folds_sha256=sha(out/'fold_family64.npz'),
        preparation_checks_sha256=sha(out/'preparation_checks.json'))
    save_json(out/'prepared.json',receipt)
    log('OOF_PREPARED',checks)


def check_prepared(out: Path, data: dict) -> dict:
    receipt=json.loads((out/'prepared.json').read_text())
    if receipt['code']!=code_receipt() or receipt['inputs']!=data['manifest']:
        raise RuntimeError('source/code changed since preparation')
    for name,key in [('experiment_spec.json','spec_sha256'),('fold_family64.npz','folds_sha256'),('preparation_checks.json','preparation_checks_sha256')]:
        if sha(out/name)!=receipt[key]: raise RuntimeError('preparation artifact changed: '+name)
    return receipt


def views(family: torch.Tensor, response: torch.Tensor) -> tuple[torch.Tensor,torch.Tensor]:
    zeros=torch.zeros_like(family)
    return torch.cat((zeros,zeros,family),1), torch.cat((zeros,response,family),1)


def correlation(pred: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    a=pred-pred.mean(1,keepdim=True); b=truth-truth.mean(1,keepdim=True)
    return (a*b).sum(1)/(a.norm(dim=1)*b.norm(dim=1)).clamp_min(1e-8)


def weights(similarity: torch.Tensor, topk: int, regime: tuple) -> torch.Tensor:
    _,adaptive,temp,tmin,tmax,theta=regime
    selected=torch.topk(similarity,k=min(topk,similarity.shape[1]),dim=1)
    if adaptive:
        tau=tmin+(tmax-tmin)*torch.sigmoid(25*(theta-selected.values.max(1,keepdim=True).values))
    else:
        tau=torch.full((len(similarity),1),temp,device=similarity.device,dtype=similarity.dtype)
    return torch.zeros_like(similarity).scatter(1,selected.indices,F.softmax(selected.values/tau,dim=1))


def tensors(data: dict, out: Path) -> dict:
    tensor=lambda a:torch.as_tensor(a,dtype=torch.float32,device='cuda')
    d={k:tensor(data[k]) for k in ('coefficient','values','response','shift','truth')}
    d['qfit'],d['kfit']=views(tensor(data['fit'][:,128:]),d['response'])
    ft=tensor(data['tune'][:,128:]); d['qtune']=torch.cat((torch.zeros_like(ft),torch.zeros_like(ft),ft),1)
    with np.load(out/'fold_family64.npz',allow_pickle=False) as z:
        np.testing.assert_array_equal(z['ids'],data['ids'])
        d['folds']=z['folds'].copy(); d['families']=tensor(z['family'])
    # Preserve the original teacher construction before enabling fast CUDA math.
    torch.backends.cuda.matmul.allow_tf32=False; torch.set_float32_matmul_precision('highest')
    c=F.normalize(d['coefficient']-d['coefficient'].mean(1,keepdim=True),dim=1)
    u=c@c.T; u.fill_diagonal_(-1e9)
    top=torch.topk(u,k=min(1600,len(c)-1),dim=1)
    d['target']=torch.zeros_like(u).scatter(1,top.indices,F.softmax(top.values/.043,dim=1)).detach()
    d['episodes']=[]
    for fold in range(5):
        hidden=torch.as_tensor(np.flatnonzero(d['folds']==fold),device='cuda')
        support=torch.as_tensor(np.flatnonzero(d['folds']!=fold),device='cuda')
        sub=u[hidden][:,support]
        top=torch.topk(sub,k=min(1600,len(support)),dim=1)
        target=torch.zeros_like(sub).scatter(1,top.indices,F.softmax(top.values/.043,dim=1)).detach()
        q,k=views(d['families'][fold],d['response'])
        if torch.count_nonzero(q[:,:128]) or torch.count_nonzero(k[:,:64]):
            raise RuntimeError('asymmetric descriptor contract violated')
        d['episodes'].append((hidden,support,target,q[hidden],k[support]))
    return d


@torch.no_grad()
def score(model: torch.nn.Module, d: dict, policy: dict) -> torch.Tensor:
    model.eval()
    reg=next(r for r in REGIMES if r[0]==policy['regime'])
    sim=model(d['qtune'])@model(d['kfit']).T
    return correlation(weights(sim,policy['topk'],reg)@d['values']+d['shift'],d['truth'])


@torch.no_grad()
def evaluate(model: torch.nn.Module,d: dict,epoch: int) -> tuple[dict,list]:
    model.eval(); sim=model(d['qtune'])@model(d['kfit']).T
    rows=[]
    for k in TOPKS:
        for r in REGIMES:
            pd=float(correlation(weights(sim,k,r)@d['values']+d['shift'],d['truth']).mean().cpu())
            rows.append(dict(epoch=epoch,topk=k,regime=r[0],tune_pd=pd))
    return max(rows,key=lambda x:x['tune_pd']).copy(),rows


def train_arm(data: dict,d: dict,out: Path,seed: int,arm: str) -> dict:
    configure_reproducible_torch(seed,torch.device('cuda'),fast_cuda=True)
    model=HopfieldEncoder(192,384,128).cuda()
    initial=state_sha(model.state_dict())
    optimizer=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=1e-3,fused=True)
    history=[]; searches=[]; best=None; chosen=None
    for epoch in range(1,91):
        model.train(); optimizer.zero_grad(set_to_none=True)
        if arm=='historical':
            ke=model(d['kfit']); qq=model(d['qfit']); logits=qq@ke.T/.041
            logits.fill_diagonal_(-1e9)
            loss=F.kl_div(F.log_softmax(logits,dim=1),d['target'],reduction='batchmean')
            loss.backward(); total_loss=float(loss.detach().cpu())
        else:
            total_loss=0.
            for hidden,support,target,oq,ok in d['episodes']:
                q,k=(oq,ok) if arm=='fold_oof_family' else (d['qfit'][hidden],d['kfit'][support])
                ke=model(k); qq=model(q)
                loss=F.kl_div(F.log_softmax(qq@ke.T/.041,dim=1),target,reduction='batchmean')
                weighted=loss*(len(hidden)/len(d['coefficient']))
                weighted.backward(); total_loss+=float(weighted.detach().cpu())
        norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),5.).cpu())
        if not np.isfinite(norm) or not np.isfinite(total_loss):
            raise RuntimeError('nonfinite optimization')
        optimizer.step()
        if epoch in EPOCHS:
            b,search=evaluate(model,d,epoch); searches.extend(search)
            history.append(dict(epoch=epoch,loss=total_loss,gradient_norm=norm,best=b))
            if best is None or b['tune_pd']>best['tune_pd']:
                best=b; chosen={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    assert chosen is not None and best is not None
    final={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(chosen)
    vector=score(model,d,best).cpu().numpy()
    policy=data['source_config']['retrieval_selection']
    fixed=score(model,d,policy).cpu().numpy()
    if abs(float(vector.mean())-best['tune_pd'])>1e-7: raise RuntimeError('checkpoint replay failed')
    parity=None
    if arm=='historical' and seed==123457:
        old=torch.load(data['paths']['source_checkpoint'],map_location='cpu',weights_only=False)
        difference=max(float((chosen[k]-old['state_dict'][k]).abs().max()) for k in chosen)
        parity=dict(score_difference=best['tune_pd']-policy['deploy_tune_pd'],max_abs_state_difference=difference,
            source_state_sha256=data['source_config']['state_sha256'],retrained_state_sha256=state_sha(chosen))
        if abs(parity['score_difference'])>1e-7 or best['epoch']!=policy['epoch'] or best['topk']!=policy['topk'] or best['regime']!=policy['regime'] or difference>1e-6:
            raise RuntimeError('historical training parity failed: '+json.dumps(parity))
    folder=out/str(seed); folder.mkdir(exist_ok=True)
    torch.save(dict(state_dict=chosen,best=best,seed=seed,arm=arm,initial_state_sha256=initial),folder/(arm+'.pt'))
    torch.save(final,folder/(arm+'_final.pt'))
    np.savez_compressed(folder/(arm+'_scores.npz'),scores=vector,fixed_inference_scores=fixed,perts_tune=data['tune_axis'])
    row=dict(seed=seed,arm=arm,best=best,initial_state_sha256=initial,selected_state_sha256=state_sha(chosen),
        final_state_sha256=state_sha(final),fixed_inference_score=float(fixed.mean()),source_parity=parity,
        fold_assignment_sha256=digest(d['folds']),history=history,searches=searches)
    save_json(folder/(arm+'.json'),row)
    log('OOF_ARM',{k:v for k,v in row.items() if k not in ('history','searches')})
    return row


def train(out: Path) -> None:
    if (out/'summary.json').exists(): raise FileExistsError('refusing to overwrite completed experiment')
    started=time.time(); data=load_inputs(); prepared=check_prepared(out,data); d=tensors(data,out)
    source=torch.load(data['paths']['source_checkpoint'],map_location='cpu',weights_only=False)
    configure_reproducible_torch(123457,torch.device('cuda'),fast_cuda=True)
    model=HopfieldEncoder(192,384,128).cuda(); model.load_state_dict(source['state_dict'])
    source_score=float(score(model,d,data['source_config']['retrieval_selection']).mean().cpu())
    if abs(source_score-.33413437008857727)>1e-7: raise RuntimeError('frozen source TUNE parity failed')
    rows=[]
    for seed in SEEDS:
        for arm in ARMS:
            rows.append(train_arm(data,d,out,seed,arm))
        initial={r['initial_state_sha256'] for r in rows if r['seed']==seed}
        if len(initial)!=1: raise RuntimeError('paired initial weights differ')
        save_json(out/'partial_results.json',rows)
    aggregate=[]; vectors={}; fixed={}
    for arm in ARMS:
        subset=[r for r in rows if r['arm']==arm]
        scores=[r['best']['tune_pd'] for r in subset]
        aggregate.append(dict(arm=arm,canonical=scores[0],mean=float(np.mean(scores)),std=float(np.std(scores)),
            per_seed=scores,epochs=[r['best']['epoch'] for r in subset]))
        for seed in SEEDS:
            with np.load(out/str(seed)/(arm+'_scores.npz'),allow_pickle=False) as z:
                vectors.setdefault(arm,[]).append(z['scores'].astype(np.float64))
                fixed.setdefault(arm,[]).append(z['fixed_inference_scores'].astype(np.float64))
    bootstrap=np.random.default_rng(718).integers(0,357,size=(10000,357)); contrasts=[]
    for a,b in [('fold_bank_control','historical'),('fold_oof_family','fold_bank_control'),('fold_oof_family','historical')]:
        delta=np.stack(vectors[a])-np.stack(vectors[b]); mean=delta.mean(0)
        contrasts.append(dict(candidate=a,reference=b,mean_delta=float(mean.mean()),per_seed_delta=delta.mean(1).tolist(),
            conditional_95pct=np.quantile(mean[bootstrap].mean(1),[.025,.975]).tolist(),
            fixed_inference_delta=float((np.stack(fixed[a])-np.stack(fixed[b])).mean())))
    summary=dict(aggregate=aggregate,contrasts=contrasts,source_replay_tune=source_score,
        qualification='TUNE-selected results and conditional bootstrap, not independent generalization evidence; full-FIT response geometry frozen.',
        hold_evaluated=False,promoted=False,elapsed_seconds=time.time()-started,
        peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),results=rows)
    save_json(out/'summary.json',summary)
    outputs={str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file() and p.suffix!='.log'}
    receipt=dict(status='trained',run_id=os.environ.get('GITHUB_RUN_ID'),repository_commit=os.environ.get('GITHUB_SHA'),
        code=code_receipt(),inputs=data['manifest'],outputs=outputs,prepared_sha256=sha(out/'prepared.json'),
        python=platform.python_version(),torch=torch.__version__,device=torch.cuda.get_device_name(0))
    save_json(out/'resolved_artifact_spec.json',receipt)
    log('OOF_FINAL',{k:v for k,v in summary.items() if k!='results'})


def verify(out: Path) -> None:
    receipt=json.loads((out/'resolved_artifact_spec.json').read_text())
    for rel,h in receipt['outputs'].items():
        if sha(out/rel)!=h: raise RuntimeError('output digest mismatch: '+rel)
    data=load_inputs(); check_prepared(out,data)
    if receipt['code']!=code_receipt() or receipt['inputs']!=data['manifest']:
        raise RuntimeError('input or code drift')
    torch.backends.cuda.matmul.allow_tf32=False; torch.set_float32_matmul_precision('highest')
    raw,_,widths=source_matrix(data)
    with np.load(out/'fold_family64.npz',allow_pickle=False) as z:
        target64=z['target64'].copy(); folds=z['folds'].copy(); stored=z['family'].copy()
    target_replay=_direct_svd64_coefficient_targets({'fit':data['coefficient']},64,whiten=True,refit_scope='fit_only')['fit']
    np.testing.assert_array_equal(target64,target_replay)
    for fold in range(5):
        support=np.flatnonzero(folds!=fold)
        sp,p=fit_family(raw,target64,support,raw,widths)
        np.testing.assert_allclose(scale_family(sp,p),stored[fold],rtol=0,atol=1e-6)
    d=tensors(data,out); replay=[]
    for seed in SEEDS:
        configure_reproducible_torch(seed,torch.device('cuda'),fast_cuda=True)
        for arm in ARMS:
            payload=torch.load(out/str(seed)/(arm+'.pt'),map_location='cpu',weights_only=False)
            model=HopfieldEncoder(192,384,128).cuda(); model.load_state_dict(payload['state_dict'])
            v=score(model,d,payload['best']).cpu().numpy()
            with np.load(out/str(seed)/(arm+'_scores.npz'),allow_pickle=False) as z:
                np.testing.assert_allclose(v,z['scores'],rtol=0,atol=1e-7)
                np.testing.assert_array_equal(z['perts_tune'],data['tune_axis'])
                f=score(model,d,data['source_config']['retrieval_selection']).cpu().numpy()
                np.testing.assert_allclose(f,z['fixed_inference_scores'],rtol=0,atol=1e-7)
            replay.append(dict(seed=seed,arm=arm,tune=float(v.mean())))
    final=dict(status='verified',run_id=os.environ.get('GITHUB_RUN_ID'),inputs_checked=len(receipt['inputs']),
        output_hashes_checked=len(receipt['outputs']),fold_regressions_rebuilt=5,replayed_checkpoints=len(replay),
        replays=replay,hold_response_arrays_decoded=0,promotion=False,
        training_receipt_sha256=sha(out/'resolved_artifact_spec.json'),summary_sha256=sha(out/'summary.json'))
    save_json(out/'verified_receipt.json',final); log('OOF_VERIFIED',final)


def main() -> None:
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=('prepare','train','verify'))
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    {'prepare':prepare,'train':train,'verify':verify}[args.phase](args.output)


if __name__=='__main__':
    main()
