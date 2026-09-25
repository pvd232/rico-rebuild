"""Ridge-preserving prior encoder ablation, including HOLD for every arm.

Five arms: unchanged ridge, self residual, mean PPI context, learned PPI context,
and learned context on one within-split relabeled graph. The asymmetric shared
Hopfield adapter, teacher KL, full FIT memory, response coordinates and predicted
control shift are unchanged. This is not the cross-fitted training recipe.

The graph uses the existing 2057-node catalog. Its dense boolean mask and attention
matrices are deliberate small-catalog execution tensors; no expanded 11k graph or
new raw-interaction identifier reconstruction is claimed. No production mutation.
"""
from __future__ import annotations

import argparse
import inspect
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from rico.domain.ridge_residual_identity import RidgeResidualIdentity
from rico.experiments import asymmetric_family64_oof as base
from rico.experiments import asymmetric_family64_stable as stable
from rico.experiments import asymmetric_ppi_soft_bias as prior

ARMS = ('ridge', 'self_residual', 'ppi_mean', 'ppi_learned', 'shuffled_learned')
MODES = dict(ridge='ridge', self_residual='self', ppi_mean='mean',
             ppi_learned='learned', shuffled_learned='learned')
SEEDS = base.SEEDS
CATALOG_SHA = '5b7aa2c922f5bb46eceb9dafc02621d0c4170b1f2dc16d0ad5c57a62dd4786c2'


def code() -> dict:
    return {**stable.code_receipt(), str(Path(prior.__file__)): base.sha(Path(prior.__file__)),
            str(Path(inspect.getfile(RidgeResidualIdentity))): base.sha(Path(inspect.getfile(RidgeResidualIdentity))),
            str(Path(__file__)): base.sha(Path(__file__))}


def array_inputs(data: dict, hold: dict) -> tuple[dict, dict]:
    prior.precise()
    if data['manifest']['catalog']['sha256'] != CATALOG_SHA:
        raise RuntimeError('canonical graph node ordering changed')
    catalog = base.load_gene_catalog(data['paths']['catalog'])
    ids = np.asarray([g.hgnc_id for g in catalog.genes], dtype=str)
    lookup = {x:i for i,x in enumerate(ids)}
    rows = {s:np.asarray([lookup[x] for x in ii], dtype=np.int64)
            for s,ii in [('fit',data['ids']), ('tune',data['tune_ids']), ('hold',hold['ids'])]}
    joined = np.concatenate(list(rows.values()))
    if len(ids) != 2057 or len(joined) != len(ids) or len(set(joined)) != len(ids):
        raise ValueError('split axes must partition the current catalog')
    pieces = []; widths = {}
    for name in base.NAMES:
        block = base.load_prior_build(data['paths'][name], catalog=catalog)
        np.testing.assert_array_equal(np.asarray(block.hgnc_ids, dtype=str), ids)
        x = np.asarray(block.matrix, dtype=np.float32)
        if not np.isfinite(x).all(): raise ValueError('nonfinite prior: '+name)
        pieces.append(x); widths[name] = x.shape[1]
    raw = np.concatenate(pieces, axis=1)
    aug, stats = stable.stable_augment(raw[rows['fit']], raw, widths)
    features = aug['query'][:, :-1].copy()
    ridge = np.empty((len(ids),64), dtype=np.float32)
    for s,v in [('fit',data['fit'][:,128:]),('tune',data['tune'][:,128:]),('hold',hold['family'])]:
        ridge[rows[s]] = v
    if base.sha(prior.EDGE) != prior.EDGE_SHA: raise RuntimeError('PPI graph changed')
    with np.load(prior.EDGE, allow_pickle=False) as z:
        a,b = z['row_a'].astype(np.int64),z['row_b'].astype(np.int64)
    valid = (a>=0)&(b>=0)&(a<len(ids))&(b<len(ids))&(a!=b)
    adjacency = np.zeros((len(ids),len(ids)),dtype=bool)
    adjacency[a[valid],b[valid]]=True; adjacency[b[valid],a[valid]]=True
    np.fill_diagonal(adjacency,False)
    perm = np.arange(len(ids),dtype=np.int64); rng=np.random.default_rng(prior.PERMUTATION_SEED)
    for ix in rows.values(): perm[ix]=rng.permutation(ix)
    shuffled = adjacency[np.ix_(perm,perm)].copy()
    old_matrices,graph_info=prior.graph_inputs(data,hold)
    for s,ix in rows.items():
        np.testing.assert_array_equal(adjacency[np.ix_(ix,rows['fit'])].astype(np.float32),old_matrices[s])
        np.testing.assert_array_equal(shuffled[np.ix_(ix,rows['fit'])].astype(np.float32),old_matrices['shuffled_'+s])
    arr=dict(ids=ids,features=features,ridge=ridge,adjacency=adjacency,shuffled=shuffled,
             permutation=perm,normalizer_mean=stats['mean'],normalizer_scale=stats['scale'],
             normalizer_std=stats['std'],**{s+'_rows':v for s,v in rows.items()})
    info=dict(widths=widths,graph=graph_info,normalization=stats['blocks'],
              tensor_hashes={k:base.digest(v) for k,v in arr.items()},
              node_count=len(ids),mean_degree=float(adjacency.sum(1).mean()),
              max_degree=int(adjacency.sum(1).max()),isolated_nodes=int(np.sum(adjacency.sum(1)==0)))
    return arr,info


def tensors(data:dict,hold:dict,arr:dict,widths:dict)->dict:
    # This preserves the exact historical teacher and unchanged scoring tensors.
    d=prior.make_tensors(data,hold,{})
    d['ridge']=prior.tensor(arr['ridge'])
    d['adjacency']=torch.as_tensor(arr['adjacency'],device='cuda')
    d['shuffled']=torch.as_tensor(arr['shuffled'],device='cuda')
    d['rows']={s:torch.as_tensor(arr[s+'_rows'],device='cuda') for s in ('fit','tune','hold')}
    d['response']=prior.tensor(data['response']); d['priors']={}; offset=0
    for name,width in widths.items():
        d['priors'][name]=prior.tensor(arr['features'][:,offset:offset+width]); offset+=width
    return d


class Model(nn.Module):
    def __init__(self,widths:dict,arm:str):
        super().__init__()
        self.hop=base.HopfieldEncoder(192,384,128)  # Construct FIRST for historical parity.
        self.identity=RidgeResidualIdentity(widths,MODES[arm])
        self.arm=arm

    def identities(self,d:dict)->torch.Tensor:
        graph=d['shuffled'] if self.arm=='shuffled_learned' else d['adjacency']
        return self.identity(d['priors'],d['ridge'],graph)

    def similarity(self,d:dict,split:str)->torch.Tensor:
        z=self.identities(d)
        qfit,kfit=base.views(z[d['rows']['fit']],d['response'])
        if split=='fit': q=qfit
        else:
            f=z[d['rows'][split]]; q=torch.cat((torch.zeros_like(f),torch.zeros_like(f),f),1)
        k=self.hop(kfit); q=self.hop(q)
        return q@k.T


@torch.no_grad()
def prediction(model:Model,d:dict,split:str,policy:dict)->torch.Tensor:
    model.eval(); sim=model.similarity(d,split)
    reg=next(r for r in base.REGIMES if r[0]==policy['regime'])
    return base.weights(sim,policy['topk'],reg)@d['values']+d['shift' if split=='tune' else 'hold_shift']


@torch.no_grad()
def evaluate(model:Model,d:dict,epoch:int)->tuple[dict,list]:
    model.eval(); sim=model.similarity(d,'tune'); grid=[]
    for k in base.TOPKS:
        for reg in base.REGIMES:
            v=base.correlation(base.weights(sim,k,reg)@d['values']+d['shift'],d['truth'])
            grid.append(dict(epoch=epoch,topk=k,regime=reg[0],tune_pd=float(v.mean().cpu())))
    return max(grid,key=lambda r:r['tune_pd']).copy(),grid


def grad_norm(module:nn.Module)->float:
    vals=[(p.grad.detach().double()**2).sum() for p in module.parameters() if p.grad is not None]
    return float(torch.stack(vals).sum().sqrt().cpu()) if vals else 0.0


def gradient_groups(model:Model)->dict:
    return {'hop':grad_norm(model.hop),**{n:grad_norm(getattr(model.identity,n)) for n in
            ('sources','fusion','self_readout','context_readout','edge_query','edge_key')}}


@torch.no_grad()
def diagnostics(model:Model,d:dict)->dict:
    model.eval(); z=model.identities(d); out={}
    for s,ix in d['rows'].items():
        delta=z[ix]-d['ridge'][ix]; zz=z[ix]
        sv=torch.linalg.svdvals((zz-zz.mean(0)).double()); p=sv/sv.sum().clamp_min(1e-12)
        out[s]=dict(residual_rms=float(delta.square().mean().sqrt().cpu()),
             relative_residual_rms=float((delta.norm()/d['ridge'][ix].norm().clamp_min(1e-8)).cpu()),
             identity_absmax=float(zz.abs().max().cpu()),
             effective_rank=float(torch.exp(-(p*p.clamp_min(1e-20).log()).sum()).cpu()))
    if model.identity.mode in ('mean','learned'):
        graph=d['shuffled'] if model.arm=='shuffled_learned' else d['adjacency']
        h=model.identity.encode_priors(d['priors']); w=model.identity.context_weights(h,graph)
        degree=graph.sum(1); valid=degree>1
        ent=-(w*w.clamp_min(1e-30).log()).sum(1)
        uniform=graph.to(w.dtype)/degree[:,None].clamp_min(1)
        out['context']=dict(mean_entropy_over_log_degree=float((ent[valid]/degree[valid].float().log()).mean().cpu()),
            mean_l1_from_uniform=float((w-uniform).abs().sum(1).mean().cpu()),
            maximum_row_sum_error=float((w.sum(1)-(degree>0).float()).abs().max().cpu()),
            nonedge_weight_max=float(w.masked_select(~graph).abs().max().cpu()))
    return out


def unit_checks()->dict:
    # Fixed synthetic case verifies zero-init and isolated-node semantics.
    torch.manual_seed(271)
    x={'test':torch.randn(5,7,device='cuda')}; r=torch.randn(5,64,device='cuda')
    a=torch.zeros((5,5),device='cuda',dtype=torch.bool)
    a[0,1:3]=True; a[3,1:3]=True
    errors={}
    for mode in ('self','mean','learned'):
        m=RidgeResidualIdentity({'test':7},mode).cuda()
        np.testing.assert_array_equal(m(x,r,a).detach().cpu(),r.cpu())
        if mode in ('mean','learned'):
            h=m.encode_priors(x); w=m.context_weights(h,a)
            assert torch.count_nonzero(w[~a])==0
            np.testing.assert_allclose(w.sum(1).detach().cpu(),np.array([1,0,0,1,0]),atol=1e-6)
            if mode=='learned':
                # Two receivers with identical neighborhoods can rank those neighbors differently.
                errors['query_conditioning_difference']=float((w[0]-w[3]).abs().max().detach().cpu())
                assert errors['query_conditioning_difference']>1e-6
        errors[mode+'_zero_init_exact']=True
    return errors


def train_one(data:dict,d:dict,widths:dict,out:Path,seed:int,arm:str)->dict:
    base.configure_reproducible_torch(seed,torch.device('cuda'),fast_cuda=True)
    model=Model(widths,arm).cuda()
    initial_hop=base.state_sha(model.hop.state_dict()); initial_identity=base.state_sha(model.identity.state_dict())
    with torch.no_grad():
        np.testing.assert_array_equal(model.identities(d).cpu(),d['ridge'].cpu())
        q,k=base.views(model.identities(d)[d['rows']['fit']],d['response'])
        np.testing.assert_array_equal(q.cpu(),d['qfit'].cpu()); np.testing.assert_array_equal(k.cpu(),d['kfit'].cpu())
    params=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(params,lr=2e-4,weight_decay=1e-3,fused=True)
    best=None; chosen=None; history=[]; searches=[]; maximum_grad={}
    for epoch in range(1,91):
        model.train(); optimizer.zero_grad(set_to_none=True)
        logits=model.similarity(d,'fit')/.041; logits.fill_diagonal_(-1e9)
        loss=F.kl_div(F.log_softmax(logits,dim=1),d['target'],reduction='batchmean')
        loss.backward()
        gn=gradient_groups(model)
        for n,v in gn.items(): maximum_grad[n]=max(maximum_grad.get(n,0.0),v)
        norm=float(torch.nn.utils.clip_grad_norm_(params,5.).cpu())
        if not np.isfinite(norm) or not np.isfinite(float(loss.detach().cpu())):
            raise RuntimeError('nonfinite training: '+arm)
        optimizer.step()
        if epoch in base.EPOCHS:
            b,grid=evaluate(model,d,epoch); searches.extend(grid)
            history.append(dict(epoch=epoch,loss=float(loss.detach().cpu()),gradient_norm=norm,gradient_groups=gn,best=b))
            if best is None or b['tune_pd']>best['tune_pd']:
                best=b; chosen={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    assert chosen is not None
    final={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(chosen)
    v=base.correlation(prediction(model,d,'tune',best),d['truth']).cpu().numpy()
    fixed=base.correlation(prediction(model,d,'tune',data['source_config']['retrieval_selection']),d['truth']).cpu().numpy()
    if abs(float(v.mean())-best['tune_pd'])>1e-7: raise RuntimeError('TUNE replay mismatch')
    parity=None
    if arm=='ridge':
        old=torch.load(prior.LEGACY/str(seed)/'historical.pt',map_location='cpu',weights_only=False)
        difference=max(float((model.hop.state_dict()[k].detach().cpu()-old['state_dict'][k]).abs().max()) for k in old['state_dict'])
        if difference!=0 or old['best']!=best: raise RuntimeError('baseline drift: '+str((difference,best,old['best'])))
        parity=dict(max_abs_adapter_difference=difference,source_checkpoint_sha256=base.sha(prior.LEGACY/str(seed)/'historical.pt'))
    else:
        needed=['sources','fusion','self_readout']
        if arm!='self_residual': needed.append('context_readout')
        if 'learned' in arm: needed+=['edge_query','edge_key']
        if any(maximum_grad[n]<=0 for n in needed): raise RuntimeError('frozen residual/edge path: '+str(maximum_grad))
    folder=out/str(seed); folder.mkdir(exist_ok=True); path=folder/(arm+'.pt')
    torch.save(dict(state_dict=chosen,policy=best,seed=seed,arm=arm,widths=widths),path)
    torch.save(final,folder/(arm+'_final.pt'))
    np.savez_compressed(folder/(arm+'_tune.npz'),scores=v,fixed_policy_scores=fixed,perts_tune=data['tune_axis'])
    with torch.no_grad():
        z=model.identities(d).cpu().numpy()
    np.savez_compressed(folder/(arm+'_identity.npz'),identity=z,ids=d['ids_np'])
    row=dict(arm=arm,seed=seed,policy=best,checkpoint_path=str(path),checkpoint_sha256=base.sha(path),
        state_sha256=base.state_sha(chosen),initial_hop_sha256=initial_hop,initial_identity_sha256=initial_identity,
        trainable_parameters=sum(p.numel() for p in params),maximum_gradient_groups=maximum_grad,
        diagnostics=diagnostics(model,d),fixed_policy_tune=float(fixed.mean()),parity=parity)
    base.save_json(folder/(arm+'.json'),dict(**row,history=history,searches=searches))
    base.log('RESIDUAL_TUNE',row)
    return row


def run(out:Path)->None:
    out.mkdir(parents=True,exist_ok=True)
    if (out/'experiment_spec.json').exists(): raise FileExistsError('existing experiment')
    start=time.time(); data=base.load_inputs(); hold=prior.load_hold_inputs(data)
    arr,info=array_inputs(data,hold)
    plan=dict(study='asymmetric_ridge_residual_ppi',arms=ARMS,seeds=SEEDS,updates=90,code=code(),inputs=data['manifest'],construction=info,
        baseline_sources={str(s):base.sha(prior.LEGACY/str(s)/'historical.pt') for s in SEEDS},
        architecture='Z=ridge+self_readout(fused priors)+context_readout(neighbor message); separate shared HopfieldEncoder(192,384,128)',
        initialization='both residual readouts zero; adapter random initialized exactly as historical seed; no warm-start adapter',
        source_encoders='each prior: width->64 GELU LayerNorm->32 GELU; concat128->128 GELU LayerNorm->64 LayerNorm',
        learned_edges='e_ij=(Wq h_i).(Wk h_j)/sqrt(32); softmax only over original neighbors; message weighted h_j; one hop',
        identity_dimension=64,attention_dimension=32,output_normalization='none after ridge+residual',
        loss='original coefficient-neighborhood donor KL only',temperature=.041,teacher_temperature=.043,
        optimizer=dict(lr=2e-4,weight_decay=1e-3,clip=5,fused=True),checkpoints=base.EPOCHS,topks=base.TOPKS,regimes=base.REGIMES,
        raw_normalization='one-percent block RMS standard-deviation floor, FIT-only statistics; applies only to new residual prior inputs',
        frozen=['cached grouped-ridge identities','FIT response coordinates','teacher coefficients','full FIT donor values','predicted gene shifts'],
        graph_features='external priors only; no response or control values in messages; all 2057 catalog nodes with transductive features',
        negative_control='one within-split graph relabeling, seed 81173; no additional controls selected on HOLD',
        no_global_ppi_bonus=True,no_crossfit=True,no_additional_objective=True,hold_reporting='all five arms, all three seeds in same workflow',
        selection='checkpoint/policy per arm on deployment-routed TUNE; representation arm by three-seed mean TUNE',
        hold_status='repeated developmental benchmark, not untouched test',promotion=False,
        run_id=os.environ.get('GITHUB_RUN_ID'),commit=os.environ.get('GITHUB_SHA'))
    base.save_json(out/'experiment_spec.json',plan)
    base.save_json(out/'unit_checks.json',unit_checks())
    np.savez_compressed(out/'node_inputs.npz',**arr)
    np.savez_compressed(out/'hold_inputs.npz',**hold)
    base.log('RESIDUAL_PLAN',dict(arms=ARMS,seeds=SEEDS,node_count=info['node_count'],mean_degree=info['mean_degree'],max_degree=info['max_degree'],hold_reporting=plan['hold_reporting']))
    d=tensors(data,hold,arr,info['widths']); d['ids_np']=arr['ids']; records=[]
    for seed in SEEDS:
        for arm in ARMS: records.append(train_one(data,d,info['widths'],out,seed,arm))
        ss=[r for r in records if r['seed']==seed]
        if len({r['initial_hop_sha256'] for r in ss})!=1 or len({r['initial_identity_sha256'] for r in ss})!=1:
            raise RuntimeError('unpaired initialization')
        base.save_json(out/'partial_tune.json',records)
    means={a:float(np.mean([r['policy']['tune_pd'] for r in records if r['arm']==a])) for a in ARMS}
    eligible=ARMS[:-1]; selected=max(eligible,key=lambda a:means[a])
    hashes={str(p.relative_to(out)):base.sha(p) for p in out.rglob('*') if p.is_file() and p.suffix!='.log'}
    frozen=dict(status='frozen',code=code(),inputs=data['manifest'],construction=info,records=records,
         artifact_hashes=hashes,mean_tune=means,selected_arm=selected,hold_truth_arrays_decoded=0,
         elapsed_seconds=time.time()-start,peak_tensor_allocated_bytes=torch.cuda.max_memory_allocated(),
         python=platform.python_version(),torch=torch.__version__,device=torch.cuda.get_device_name(0),run_id=os.environ.get('GITHUB_RUN_ID'))
    base.save_json(out/'freeze.json',frozen)
    base.log('RESIDUAL_FROZEN',{k:frozen[k] for k in ('selected_arm','mean_tune','elapsed_seconds','peak_tensor_allocated_bytes','hold_truth_arrays_decoded')})


def check(out:Path)->tuple[dict,dict,dict,dict,dict]:
    frozen=prior.read(out/'freeze.json'); data=base.load_inputs()
    if frozen['code']!=code() or frozen['inputs']!=data['manifest']: raise RuntimeError('source/code drift')
    for rel,h in frozen['artifact_hashes'].items():
        if base.sha(out/rel)!=h: raise RuntimeError('frozen output drift: '+rel)
    hold=prior.load_hold_inputs(data); arr,info=array_inputs(data,hold)
    if info!=frozen['construction']: raise RuntimeError('graph/normalizer drift')
    with np.load(out/'node_inputs.npz',allow_pickle=False) as z:
        for k,v in arr.items(): np.testing.assert_array_equal(z[k],v)
    with np.load(out/'hold_inputs.npz',allow_pickle=False) as z:
        for k,v in hold.items(): np.testing.assert_array_equal(z[k],v)
    d=tensors(data,hold,arr,info['widths']); d['ids_np']=arr['ids']
    return frozen,data,hold,arr,d


def load_model(r:dict,widths:dict)->Model:
    if base.sha(Path(r['checkpoint_path']))!=r['checkpoint_sha256']: raise RuntimeError('checkpoint drift')
    payload=torch.load(r['checkpoint_path'],map_location='cpu',weights_only=False)
    if payload['policy']!=r['policy'] or base.state_sha(payload['state_dict'])!=r['state_sha256']:
        raise RuntimeError('checkpoint selection mismatch')
    base.configure_reproducible_torch(r['seed'],torch.device('cuda'),fast_cuda=True)
    model=Model(widths,r['arm']).cuda(); model.load_state_dict(payload['state_dict']); model.eval(); model.requires_grad_(False)
    return model


def predict(out:Path)->None:
    if (out/'prediction_manifest.json').exists(): raise FileExistsError('existing predictions')
    frozen,data,hold,arr,d=check(out); rows=[]
    for r in frozen['records']:
        model=load_model(r,frozen['construction']['widths'])
        v=base.correlation(prediction(model,d,'tune',r['policy']),d['truth']).cpu().numpy()
        with np.load(out/str(r['seed'])/(r['arm']+'_tune.npz'),allow_pickle=False) as z:
            np.testing.assert_allclose(v,z['scores'],rtol=0,atol=1e-7)
        p=prediction(model,d,'hold',r['policy']).cpu().numpy()
        fp=prediction(model,d,'hold',data['source_config']['retrieval_selection']).cpu().numpy()
        path=out/str(r['seed'])/(r['arm']+'_prediction.npz')
        np.savez_compressed(path,prediction=p,fixed_policy_prediction=fp,perts_hold=hold['axis'],response_gene_ids=hold['genes'])
        rows.append(dict(arm=r['arm'],seed=r['seed'],path=str(path),sha256=base.sha(path)))
    receipt=dict(status='predictions_frozen',freeze_sha256=base.sha(out/'freeze.json'),records=rows,
                 hold_truth_arrays_decoded=0,models=len(rows),matrices=2*len(rows))
    base.save_json(out/'prediction_manifest.json',receipt)
    base.log('RESIDUAL_PREDICTED',dict(models=len(rows),matrices=2*len(rows),hold_truth_arrays_decoded=0))


def check_predictions(out:Path)->None:
    p=prior.read(out/'prediction_manifest.json')
    if p['freeze_sha256']!=base.sha(out/'freeze.json'): raise RuntimeError('freeze changed')
    for r in p['records']:
        if base.sha(Path(r['path']))!=r['sha256']: raise RuntimeError('prediction changed')


def score(out:Path)->None:
    if (out/'summary.json').exists(): raise FileExistsError('scores exist')
    frozen,data,hold,arr,d=check(out); check_predictions(out)
    truth=prior.truth_hold(data,hold); rows=[]; vectors={}; fixed_vectors={}
    for r in frozen['records']:
        folder=out/str(r['seed']); name=r['arm']
        with np.load(folder/(name+'_prediction.npz'),allow_pickle=False) as z:
            p,fp=z['prediction'].copy(),z['fixed_policy_prediction'].copy()
        v=base.correlation(prior.tensor(p),prior.tensor(truth)).cpu().numpy()
        fv=base.correlation(prior.tensor(fp),prior.tensor(truth)).cpu().numpy()
        np.testing.assert_allclose(v,prior.corr64(p,truth),rtol=0,atol=5e-7)
        np.testing.assert_allclose(fv,prior.corr64(fp,truth),rtol=0,atol=5e-7)
        if name=='ridge' and r['seed']==SEEDS[0] and abs(float(v.mean())-.5707383155822754)>1e-7:
            raise RuntimeError('baseline HOLD parity failure')
        row=dict(arm=name,seed=r['seed'],tune_pd=r['policy']['tune_pd'],hold_pd=float(v.mean()),
                 fixed_policy_hold_pd=float(fv.mean()),policy=r['policy'])
        np.savez_compressed(folder/(name+'_hold_scores.npz'),scores=v,fixed_policy_scores=fv)
        rows.append(row); vectors.setdefault(name,[]).append(v.astype(float)); fixed_vectors.setdefault(name,[]).append(fv.astype(float))
        base.log('RESIDUAL_HOLD',row)
    aggregate=[]
    for arm in ARMS:
        rr=[r for r in rows if r['arm']==arm]
        aggregate.append(dict(arm=arm,canonical_tune=rr[0]['tune_pd'],mean_tune=float(np.mean([r['tune_pd'] for r in rr])),
            canonical_hold=rr[0]['hold_pd'],mean_hold=float(np.mean([r['hold_pd'] for r in rr])),
            per_seed_hold=[r['hold_pd'] for r in rr],epochs=[r['policy']['epoch'] for r in rr]))
    pairs=[('self_residual','ridge'),('ppi_mean','self_residual'),('ppi_learned','self_residual'),
           ('ppi_learned','ppi_mean'),('ppi_learned','shuffled_learned'),('ppi_learned','ridge')]
    indices=np.random.default_rng(718).integers(0,273,size=(10000,273)); contrasts=[]
    for a,b in pairs:
        delta=np.stack(vectors[a])-np.stack(vectors[b]); m=delta.mean(0)
        contrasts.append(dict(candidate=a,reference=b,mean_delta=float(m.mean()),per_seed_delta=delta.mean(1).tolist(),
          conditional_95pct=np.quantile(m[indices].mean(1),[.025,.975]).tolist(),
          fixed_policy_delta=float((np.stack(fixed_vectors[a])-np.stack(fixed_vectors[b])).mean())))
    result=dict(run_id=os.environ.get('GITHUB_RUN_ID'),selected_arm=frozen['selected_arm'],aggregate=aggregate,contrasts=contrasts,
       results=rows,hold_evaluated=True,promoted=False,optimizer_updates_after_freeze=0,
       freeze_sha256=base.sha(out/'freeze.json'),prediction_manifest_sha256=base.sha(out/'prediction_manifest.json'),
       qualification='TUNE-selected models; repeated developmental HOLD; bootstrap conditional on fixed models and seeds, not selection-adjusted.')
    base.save_json(out/'summary.json',result)
    base.log('RESIDUAL_SUMMARY',{k:v for k,v in result.items() if k!='results'})


def verify(out:Path)->None:
    frozen,data,hold,arr,d=check(out); check_predictions(out); truth=prior.truth_hold(data,hold)
    for r in frozen['records']:
        model=load_model(r,frozen['construction']['widths']); folder=out/str(r['seed']); name=r['arm']
        p=prediction(model,d,'hold',r['policy']).cpu().numpy()
        fp=prediction(model,d,'hold',data['source_config']['retrieval_selection']).cpu().numpy()
        with np.load(folder/(name+'_prediction.npz'),allow_pickle=False) as z:
            np.testing.assert_array_equal(p,z['prediction']); np.testing.assert_array_equal(fp,z['fixed_policy_prediction'])
        with np.load(folder/(name+'_hold_scores.npz'),allow_pickle=False) as z:
            np.testing.assert_allclose(prior.corr64(p,truth),z['scores'],rtol=0,atol=5e-7)
            np.testing.assert_allclose(prior.corr64(fp,truth),z['fixed_policy_scores'],rtol=0,atol=5e-7)
        v=base.correlation(prediction(model,d,'tune',r['policy']),d['truth']).cpu().numpy()
        with np.load(folder/(name+'_tune.npz'),allow_pickle=False) as z:
            np.testing.assert_allclose(v,z['scores'],rtol=0,atol=1e-7)
        with torch.no_grad(): zi=model.identities(d).cpu().numpy()
        with np.load(folder/(name+'_identity.npz'),allow_pickle=False) as z:
            np.testing.assert_array_equal(zi,z['identity']); np.testing.assert_array_equal(z['ids'],arr['ids'])
    receipt=dict(status='verified',run_id=os.environ.get('GITHUB_RUN_ID'),models_replayed=len(frozen['records']),
       hold_prediction_matrices_replayed=2*len(frozen['records']),identity_artifacts_replayed=len(frozen['records']),
       predictions_exact=True,independent_numpy_scores=True,graph_and_normalizer_rebuilt=True,inputs_checked=len(data['manifest']),
       hold_evaluated=True,promoted=False,summary_sha256=base.sha(out/'summary.json'),
       outputs={str(p.relative_to(out)):base.sha(p) for p in out.rglob('*') if p.is_file() and p.suffix!='.log'})
    base.save_json(out/'verified_receipt.json',receipt)
    base.log('RESIDUAL_VERIFIED',{k:v for k,v in receipt.items() if k!='outputs'})


def main()->None:
    p=argparse.ArgumentParser(); p.add_argument('phase',choices=('run','predict','score','verify'))
    p.add_argument('--output',type=Path,required=True); args=p.parse_args()
    {'run':run,'predict':predict,'score':score,'verify':verify}[args.phase](args.output)


if __name__=='__main__': main()
