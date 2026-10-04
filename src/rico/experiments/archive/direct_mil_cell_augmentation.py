"""Exact full-population cell cache and matched teacher augmentation experiments."""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import socket
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rico.experiments.archive import direct_mil_expanded_recovery as r

x,c,stage,recipe=r.x,r.c,r.stage,r.recipe
TEACHERS=stage.ROOT/'direct_mil_expanded_recovery/36568073820-1'
POLICY=dict(temperature_multiplier=.975,response_gain=2.,shift_ridge=100.)
MODES=('fixed192','fixed_train_all_keys','resample192','all','farthest192','diverse192')
BASE_RELIABILITY=r.reliability


class CellPool:
    def __init__(self,path,bags,seed=123460):
        self.data=c.load(path);self.values=x.tensor(self.data['values']);self.offsets=self.data['offsets']
        self.counts=np.diff(self.offsets);self.seed=seed;self.bags=bags;self.original=[]
        for i,(a,z) in enumerate(zip(self.offsets[:-1],self.offsets[1:])):
            lookup={v:j+a for j,v in enumerate(self.data['cell_ids'][a:z])}
            self.original.append(np.array([lookup[v] for v in bags['cell_ids'][i,bags['masks'][i]]]))
        self.seen=np.zeros(len(self.values),np.int32)
        self.geometry=None;self.farthest={};self.strata={}

    def use_full_statistics(self):
        # Undo only the old cell normalizer, preserving the frozen response frame.
        z=self.data['values'].astype(np.float64)*self.data['normalizer_std']+self.data['normalizer_mean']
        mean=z.mean(0,keepdims=True);std=z.std(0,keepdims=True).clip(1e-6)
        self.full_statistics=dict(normalizer_mean=mean,normalizer_std=std)
        self.values=x.tensor(((z-mean)/std).astype(np.float32))

    def indices(self,i,mode,epoch=0):
        a,z=self.offsets[i:i+2];n=z-a
        if n>192 and mode in ('farthest192','diverse192'):
            self.response_geometry(i)
            if mode=='farthest192':return self.farthest[i]
            groups=self.strata[i];quota=np.zeros(len(groups),np.int64)
            for _ in range(192):
                eligible=[j for j,g in enumerate(groups) if quota[j]<len(g)]
                j=min(eligible,key=lambda j:(quota[j],j));quota[j]+=1
            chosen=[]
            for j,(group,k) in enumerate(zip(groups,quota)):
                cycle=math.ceil(len(group)/int(k))
                rng=np.random.default_rng(np.random.SeedSequence([self.seed,i,j,epoch//cycle,859]))
                order=rng.permutation(group);start=(epoch%cycle)*int(k)
                chosen.append(order[(start+np.arange(k))%len(group)])
            return np.sort(np.concatenate(chosen))
        if mode=='fixed192':return self.original[i]
        if mode=='resample192' and n>192:
            cycle=math.ceil(n/192);g=np.random.default_rng(np.random.SeedSequence([self.seed,i,epoch//cycle,771]))
            order=g.permutation(n);start=(epoch%cycle)*192
            return np.sort(order[(start+np.arange(192))%n]+a)
        if mode in ('halfA','halfB'):
            assert n>=2
            order=np.random.default_rng(np.random.SeedSequence([self.seed,i,117])).permutation(n)
            return np.sort(order[::2] if mode=='halfA' else order[1::2])+a
        return np.arange(a,z)

    def response_geometry(self,i):
        if self.geometry is None:
            d=self.data
            raw=(d['values'].astype(np.float64)*d['normalizer_std']+d['normalizer_mean'])*d['new_std']+d['new_mean']
            # Matched control is the zero origin; axes use all-FIT cell SD.
            self.geometry=(raw/raw.std(0,keepdims=True).clip(1e-6)).astype(np.float32)
        if i in self.farthest:return
        a,z=self.offsets[i:i+2];values=self.geometry[a:z];n=len(values)
        radius=np.square(values-values.mean(0)).sum(1)
        self.farthest[i]=np.sort(np.argsort(-radius,kind='stable')[:min(192,n)]+a)
        magnitude=np.linalg.norm(values,axis=1);direction=values/magnitude[:,None].clip(1e-8)
        rank=np.empty(n,np.int64);rank[np.argsort(magnitude,kind='stable')]=np.arange(n)
        quartile=np.minimum(3,4*rank//n)
        # Four spherical clusters, deterministic seeded k-means++ initialization.
        rng=np.random.default_rng(np.random.SeedSequence([self.seed,i,1931]))
        centers=[direction[int(rng.integers(n))]]
        for _ in range(3):
            distance=np.maximum(0,1-(direction@np.array(centers).T).max(1))
            j=int(rng.choice(n,p=distance/distance.sum())) if distance.sum()>1e-8 else int(rng.integers(n))
            centers.append(direction[j])
        centers=np.array(centers)
        for _ in range(12):
            labels=(direction@centers.T).argmax(1)
            for j in range(4):
                if np.any(labels==j):
                    center=direction[labels==j].mean(0);centers[j]=center/max(float(np.linalg.norm(center)),1e-8)
        labels=(direction@centers.T).argmax(1)+4*quartile
        self.strata[i]=[np.flatnonzero(labels==j)+a for j in range(16) if np.any(labels==j)]

    def view(self,idx,mode,epoch=0,track=False):
        rows=[self.indices(int(i),mode,epoch) for i in idx];width=max(map(len,rows))
        gather=np.full((len(rows),width),-1,np.int64)
        for i,row in enumerate(rows):
            assert len(row)==len(np.unique(row))
            gather[i,:len(row)]=row
            if track:self.seen[row]+=1
        mask=x.tensor(gather>=0);value=self.values[x.tensor(gather.clip(0))]
        value=value*mask[:,:,None]
        return value,mask

    def chunks(self,idx,mode,epoch=0):
        # Split perturbations, never split a cell's attention context.
        group=[];width=0
        for i in idx:
            n=len(self.indices(int(i),mode,epoch));m=max(width,n)
            if group and (len(group)+1)*m*m>4_000_000:
                yield np.array(group);group=[];width=0
            group.append(int(i));width=max(width,n)
        if group:yield np.array(group)


@torch.no_grad()
def cell_bank(model,fit,pool,mode):
    keys=[];coeff=[]
    for block in pool.chunks(np.arange(len(fit['memory'])),mode):
        bag,mask=pool.view(block,mode);key,z=model(fit['identity'][x.tensor(block)],bag,mask)
        keys.append(key);coeff.append(z)
    return torch.cat(keys),torch.cat(coeff)


def teacher_terms(model,fit,bank,idx,bag,mask,coordinates,epoch):
    key,z=model(fit['identity'][idx],bag,mask)
    mem,mean,std=fit['memory'],fit['mean'],fit['std']
    logits=(key@bank.T/.1).scatter(1,idx[:,None],-torch.inf);pred=logits.softmax(1)@mem
    fade=1. if epoch<=5 else 1.-.9*(min(epoch,15)-5)/10
    parts=dict(direct_coefficient=(z-(mem[idx]-mean)/std).square().mean(),
        direct_gene=((z*std+mean)@fit['decoder'].T-fit['matched'][idx]).square().mean(),
        retrieval_coefficient=((pred-mem[idx])/std).square().mean(),
        retrieval_correlation=.2*(1-r.row_pd(pred@fit['decoder'].T+fit['shift'][idx],fit['global_truth'][idx])).mean(),
        anchor=fade*(1-F.cosine_similarity(key,coordinates[idx],dim=1)).mean(),
        direct_gene_correlation=.2*(1-r.row_pd((z*std+mean)@fit['decoder'].T+fit['shift'][idx],fit['global_truth'][idx])).mean())
    return parts


def execution_parity(model,fit,pool,keys,coordinates,folder):
    # Dense versus accumulated gradients must describe the same per-perturbation loss.
    ids=np.arange(8);named=list(model.named_parameters());params=[p for _,p in named];model.eval()
    bag,mask=pool.view(ids,'all');parts=teacher_terms(model,fit,keys,x.tensor(ids),bag,mask,coordinates,1)
    dense=torch.autograd.grad(sum(parts.values()),params,allow_unused=True)
    total=[torch.zeros_like(p) for p in params]
    for block in np.array_split(ids,4):
        bag,mask=pool.view(block,'all');terms=teacher_terms(model,fit,keys,x.tensor(block),bag,mask,coordinates,1)
        grad=torch.autograd.grad(sum(terms.values())*len(block)/len(ids),params,allow_unused=True)
        for dst,g in zip(total,grad):
            if g is not None:dst.add_(g)
    diff=sum((a-b).double().square().sum() for a,b in zip(total,dense) if b is not None).sqrt()
    norm=sum(b.double().square().sum() for b in dense if b is not None).sqrt()
    relative=float(diff/norm.clamp_min(1e-12));assert relative<1e-4,relative
    c.write(folder/'gradient_accumulation_parity.json',dict(relative_gradient_error=relative,threshold=1e-4,
        per_perturbation_weighting=True,attention_sees_all_cells=True))


@torch.no_grad()
def teacher_diagnostics(model,fit,pool,folder,mode):
    model.eval();allkeys,allz=cell_bank(model,fit,pool,'all');oldkeys,oldz=cell_bank(model,fit,pool,'fixed192')
    a,az=cell_bank(model,fit,pool,'halfA');b,bz=cell_bank(model,fit,pool,'halfB')
    idx=torch.arange(len(a),device='cuda');mem=fit['memory'];target=fit['global_truth']
    def retrieval(q,k):return (q@k.T/.1).scatter(1,idx[:,None],-torch.inf).softmax(1)@mem
    def head(z):return z*fit['std']+fit['mean']
    def metric(value):return dict(coefficient_MSE=float(((value-mem)/fit['std']).square().mean()),
        gene_PD=float(r.row_pd(value@fit['decoder'].T+fit['shift'],target).mean()))
    result=dict(mode=mode,all_head=metric(head(allz)),capped_head=metric(head(oldz)),
        all_retrieval=metric(retrieval(allkeys,allkeys)),capped_retrieval=metric(retrieval(oldkeys,oldkeys)),
        cross_half_retrieval=metric(retrieval(a,b)),
        cross_half_key_cosine=float(F.cosine_similarity(a,b,dim=1).mean()),
        all_vs_original_key_cosine=float(F.cosine_similarity(allkeys,oldkeys,dim=1).mean()),
        cross_half_head_standardized_RMSE=float((az-bz).square().mean().sqrt()),
        caveat='FIT diagnostics; disjoint cells share matched-control anchoring and a frozen response frame')
    c.save(folder/'teacher_per_perturbation.npz',perts=pool.data['perts'],
        all_vs_original_key_cosine=F.cosine_similarity(allkeys,oldkeys,dim=1).cpu().numpy(),
        cross_half_key_cosine=F.cosine_similarity(a,b,dim=1).cpu().numpy(),cell_counts=pool.counts)
    c.write(folder/'teacher_diagnostics.json',result);recipe.emit('TEACHER_CELL_DIAGNOSTIC',result)


def prepare(args):
    args.out.mkdir(parents=True,exist_ok=True)
    original=r.SOURCE
    assert c.panel.read_json(original.parent/'runner_verification.json')['verified']
    refs={}
    folder=args.out/'expanded';folder.mkdir()
    for relative in ('inputs.npz','teacher_inputs.npz','input_references.json'):
        path=x.cloud_file(original.parent,'expanded/'+relative,refs,'cloud_results.ref.json')
        if relative!='teacher_inputs.npz':shutil.copy2(path,folder/relative)
    c.write(args.out/'protocol.json',dict(source_commit=os.environ['GITHUB_SHA'],run_id=os.environ['GITHUB_RUN_ID'],
        parent=str(original),parent_snapshot=c.panel.read_json(original.parent/'cloud_results.ref.json')['snapshot'],
        population='Historical treated cells + current 5-MAD-QC controls',FIT=1703,TUNE=82,HOLD=272,
        purpose='Export every FIT cell in the exact frozen response64 frame; reproduce every original 192-cell input',
        normalization='Original valid-192 FIT moments retained, excluding padding; no frame or target refit',
        no_ensemble=True,production_pointer_changed=False))
    x.cells(argparse.Namespace(out=args.out,split='expanded',export_all_cells=True))
    old=c.load(original/'teacher_inputs.npz');rebuilt=c.load(folder/'teacher_inputs.npz')
    for key,value in old.items():np.testing.assert_array_equal(rebuilt[key],value,err_msg=key)
    full=c.load(folder/'all_cells.npz');offsets=full['offsets'];ids=full['cell_ids']
    np.testing.assert_array_equal(full['perts'],old['perts_fit'])
    np.testing.assert_array_equal(np.diff(offsets),old['counts'])
    assert len(set(ids))==len(ids) and offsets[-1]==len(full['values'])
    covered=0
    for i in range(len(offsets)-1):
        a,b=offsets[i:i+2];lookup={cid:j for j,cid in enumerate(ids[a:b])}
        index=np.array([lookup[cid] for cid in old['cell_ids'][i,old['masks'][i]]])
        np.testing.assert_array_equal(full['values'][a:b][index],old['new_bags'][i,old['masks'][i]])
        covered+=len(index)
    c.write(args.out/'input_references.json',dict(files=refs))
    result=dict(verified=True,FIT_cells=len(ids),original_sampled_cells=covered,added_cells=len(ids)-covered,
        max_cells_per_perturbation=int(np.diff(offsets).max()),counts_quantiles=np.quantile(np.diff(offsets),[0,.5,.9,.99,1]).tolist(),
        original_input_replay_max_error=0.,normalization_unchanged=True,axes_unchanged=True,
        all_cells_sha256=c.base.sha(folder/'all_cells.npz'),no_TUNE_HOLD_cells=True)
    c.write(args.out/'runner_verification.json',result);recipe.emit('ALL_CELL_CACHE_VERIFIED',result)


def train_teacher(args,fit,bags,mode,seed):
    kind=mode.removeprefix('cell_');folder=args.out/r.teacher_name(mode,seed);folder.mkdir()
    pool=ACTIVE_POOL;pool.seen[:]=0
    if args.cell_teacher_cache and (args.cell_teacher_cache/r.teacher_name(mode,seed)/'cell_contract.json').exists():
        parent=args.cell_teacher_cache
        assert c.panel.read_json(parent/'runner_verification.json')['verified']
        contract=c.panel.read_json(parent/r.teacher_name(mode,seed)/'cell_contract.json')
        assert contract['source_cell_sha256']==c.base.sha(args.cell_cache/'expanded/all_cells.npz')
        assert contract['teacher_seed']==seed and contract['training']==kind
        assert contract.get('full_cell_statistics',False)==args.full_cell_statistics
        refs={}
        for src in sorted((parent/r.teacher_name(mode,seed)).iterdir()):
            if src.is_file():
                checked=x.cloud_file(parent,str(src.relative_to(parent)),refs,'cloud_results.ref.json')
                shutil.copy2(checked,folder/src.name)
        c.write(folder/'reused_teacher_references.json',dict(files=refs,parent=str(parent)))
        recipe.emit('CELL_TEACHER_REUSED',dict(mode=kind,seed=seed,parent=str(parent)))
        return x.tensor(c.load(folder/'keys.npz')['keys'])
    c.base.seed_all(seed);model=recipe.FilmTeacher(bags,seed=seed)
    coords=recipe.anchor_targets(fit,folder)
    if kind in ('fixed192','fixed_train_all_keys'):
        refs={};src=x.cloud_file(TEACHERS,r.teacher_name('gene',seed)+'/teacher.pt',refs,'cloud_results.ref.json')
        saved=torch.load(src,map_location='cpu',weights_only=True);model.load_state_dict(saved['state_dict'])
        c.write(folder/'source_teacher.json',dict(files=refs,teacher_seed=seed))
        shutil.copy2(src,folder/'teacher.pt')
    else:
        assert kind in ('resample192','all','farthest192','diverse192')
        refs={};oldkeys=x.tensor(c.load(x.cloud_file(TEACHERS,r.teacher_name('gene',seed)+'/keys.npz',refs,'cloud_results.ref.json'))['keys'])
        execution_parity(model,fit,pool,oldkeys,coords,folder)
        opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001,fused=True)
        generator=torch.Generator(device='cuda').manual_seed(seed+91);history=[];diags=[]
        named=list(model.named_parameters());params=[p for _,p in named]
        for epoch in range(1,26):
            model.eval();bank,_=cell_bank(model,fit,pool,'all');model.train()
            order=torch.randperm(len(bank),device='cuda',generator=generator).cpu().numpy();sums={};norms=[]
            for start in range(0,len(bank),128):
                batch=order[start:start+128];opt.zero_grad(set_to_none=True)
                if start==0:before=[p.detach().clone() for p in params]
                for micro,ids in enumerate(pool.chunks(batch,kind,epoch-1)):
                    bag,mask=pool.view(ids,kind,epoch-1,track=True)
                    parts=teacher_terms(model,fit,bank,x.tensor(ids),bag,mask,coords,epoch)
                    if start==0 and micro==0 and epoch in (1,5,15,25):
                        probe={}
                        groups={'cell_encoder':[i for i,(name,p) in enumerate(named) if 'response_encoder' in name],
                                'conditioning':[i for i,(name,p) in enumerate(named) if 'gamma' in name or 'identity_query' in name],
                                'attention':[i for i,(name,p) in enumerate(named) if 'attn' in name],
                                'coefficient_head':[i for i,(name,p) in enumerate(named) if 'coeff_head' in name]}
                        for name,value in parts.items():
                            grad=torch.autograd.grad(value,params,retain_graph=True,allow_unused=True)
                            grad=[torch.zeros_like(p) if g is None else g for p,g in zip(params,grad)]
                            probe[name]=r.b.direct.group_stats(grad,named,groups)
                        diags.append(dict(epoch=epoch,perturbations=len(ids),gradient_groups=probe))
                    (sum(parts.values())*(len(ids)/len(batch))).backward()
                    for name,value in parts.items():sums[name]=sums.get(name,0.)+len(ids)*float(value.detach())
                norms.append(float(torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)));opt.step()
                if start==0:
                    updates=r.b.direct.group_stats([p.detach()-v for p,v in zip(params,before)],named,{'teacher_all':list(range(len(params)))})
            row=dict(epoch=epoch,losses={k:v/len(bank) for k,v in sums.items()},max_gradient_norm=max(norms),
                first_step_updates=updates,unique_training_cells=int((pool.seen>0).sum()),total_cells=len(pool.seen),
                coverage=float((pool.seen>0).mean()),maximum_exposures=int(pool.seen.max()))
            history.append(row);c.write(folder/'history.json',history);c.write(folder/'diagnostics.json',diags)
            if epoch in (1,5,15,25):recipe.emit('CELL_TEACHER_EPOCH',dict(mode=kind,**row))
        if kind in ('resample192','all'):
            assert np.all(pool.seen>0),'Some FIT cells never contributed to teacher training'
        c.save(folder/'training_cell_exposure.npz',cell_ids=pool.data['cell_ids'],exposures=pool.seen)
        torch.save(dict(state_dict=stage.cpu(model.state_dict()),optimizer=stage.cpu(opt.state_dict()),seed=seed,epoch=25,mode=mode),folder/'teacher.pt')
    model.eval();key_mode='fixed192' if kind=='fixed192' else 'all'
    if kind=='fixed192':
        # Preserve the baseline batching as well as its cell IDs for exact replay.
        keys=recipe.teacher_bank(model,fit)
        old=c.load(TEACHERS/r.teacher_name('gene',seed)/'keys.npz')['keys']
        np.testing.assert_array_equal(keys.cpu().numpy(),old)
    else:keys,_=cell_bank(model,fit,pool,'all')
    c.save(folder/'keys.npz',keys=keys.cpu().numpy())
    teacher_diagnostics(model,fit,pool,folder,kind)
    c.write(folder/'cell_contract.json',dict(training=kind,inference=key_mode,
        normalization='all FIT cell moments' if args.full_cell_statistics else 'frozen baseline valid-192 FIT moments',
        full_cell_statistics=args.full_cell_statistics,teacher_seed=seed,teacher_epochs=25,
        student_reliability_weights='all FIT cells' if args.full_cell_statistics else 'frozen baseline192 estimate',
        source_cell_cache=str(args.cell_cache),source_cell_sha256=c.base.sha(args.cell_cache/'expanded/all_cells.npz')))
    del model;gc.collect();torch.cuda.empty_cache()
    return keys


def register():
    for mode in MODES:r.ARMS['mean_cells_'+mode]=dict(r.MEAN_BASE,family_noise=.6,teacher='cell_'+mode)


def sampling_diagnostics(args,pool):
    affected=np.flatnonzero(pool.counts>192);records={}
    for arm in args.arms:
        mode=arm.removeprefix('mean_cells_');rows=[]
        for i in affected:
            pool.response_geometry(int(i));a,z=pool.offsets[i:i+2];full=pool.geometry[a:z]
            mean=full.mean(0);scatter=np.square(full-mean).sum(1).mean()
            groups=pool.strata[int(i)];counts=np.array([len(g) for g in groups]);proportion=counts/counts.sum()
            for epoch in (0,12,24):
                ids=pool.indices(int(i),mode,epoch);selected=pool.geometry[ids];mu=selected.mean(0)
                mag=np.linalg.norm(selected,axis=1);direction=selected/mag[:,None].clip(1e-8)
                sampled=np.array([np.isin(ids,g).sum() for g in groups],float)/len(ids)
                paircos=(np.square(direction.sum(0)).sum()-len(ids))/(len(ids)*(len(ids)-1))
                rows.append(dict(perturbation=str(pool.data['perts'][i]),epoch=epoch+1,N=int(pool.counts[i]),
                    mean_shift_over_cell_SD=float(np.linalg.norm(mu-mean)/max(float(np.sqrt(scatter)),1e-8)),
                    mean_response_cosine=float(np.dot(mu,mean)/max(float(np.linalg.norm(mu)*np.linalg.norm(mean)),1e-8)),
                    magnitude_ratio=float(mag.mean()/max(float(np.linalg.norm(full,axis=1).mean()),1e-8)),
                    response_dispersion_ratio=float(np.square(selected-mu).sum(1).mean()/max(float(scatter),1e-8)),
                    directional_diversity=float(1-paircos),
                    stratum_total_variation=float(abs(sampled-proportion).sum()/2)))
        summary={key:float(np.mean([row[key] for row in rows])) for key in rows[0] if key not in ('perturbation','epoch','N')}
        exposure=c.load(args.out/r.teacher_name('cell_'+mode)/'training_cell_exposure.npz')['exposures']
        summary.update(affected_perturbations=len(affected),training_cell_coverage=float((exposure>0).mean()),
            affected_cell_coverage=float(np.concatenate([exposure[pool.offsets[i]:pool.offsets[i+1]]>0 for i in affected]).mean()))
        records[mode]=summary;c.write(args.out/r.teacher_name('cell_'+mode)/'sampling_profiles.json',rows)
    c.write(args.out/'sampling_diagnostics.json',records);recipe.emit('SAMPLING_DIAGNOSTICS',records)


def load_pool(args):
    assert c.panel.read_json(args.cell_cache/'runner_verification.json')['verified']
    refs={};path=x.cloud_file(args.cell_cache,'expanded/all_cells.npz',refs,'cloud_results.ref.json')
    # Exact replay of the original capped arrays was a mandatory cache gate.
    bags=c.load(r.SOURCE/'teacher_inputs.npz')
    pool=CellPool(path,bags)
    if args.full_cell_statistics:pool.use_full_statistics()
    return pool,refs


def full_reliability(bags,fit,out):
    reference=out/'capped_stats_reference';reference.mkdir()
    BASE_RELIABILITY(bags,fit,reference);old=fit['reliability_raw'].clone()
    pool=ACTIVE_POOL;d=pool.data
    raw=(x.tensor(d['values']).double()*x.tensor(d['normalizer_std'])+x.tensor(d['normalizer_mean']))
    raw=raw*x.tensor(d['new_std'])+x.tensor(d['new_mean'])
    total=[];noise=[]
    for a,z in zip(pool.offsets[:-1],pool.offsets[1:]):
        block=raw[a:z];total.append(block.mean(0).square().sum())
        noise.append(block.var(0,unbiased=True).sum()/len(block))
    total=torch.stack(total);noise=torch.stack(noise)
    value=((total-noise).clamp_min(0)/total.clamp_min(1e-12)).float()
    fit['reliability_raw']=value;fit['reliability']=value/value.mean().clamp_min(1e-8)
    c.save(out/'FIT_reliability.npz',reliability=value.cpu().numpy(),normalized_weight=fit['reliability'].cpu().numpy(),
        mean_energy=total.cpu().numpy(),noise_energy=noise.cpu().numpy(),sampled_cells=pool.counts)
    c.save(out/'full_cell_normalization.npz',**pool.full_statistics)
    result=dict(estimator='max(||population cell mean||^2-tr(sample covariance)/N,0)/||population cell mean||^2',
        frame='De-normalized matched-response64 coordinates; every FIT cell',FIT_cells=len(raw),
        normalization='Divide weights by FIT mean; no clipping of cells or population changes',
        caveat='Shared control anchoring can correlate cells; reliability remains a measurement hypothesis',
        original733_mean=float(value[:733].mean()),added970_mean=float(value[733:].mean()),
        minimum=float(value.min()),maximum=float(value.max()),mean_absolute_change_from_capped=float((value-old).abs().mean()))
    c.write(out/'reliability_definition.json',result);recipe.emit('FULL_CELL_STATISTICS',result)


def current_predictions(model,ctx,keys,shift):
    saved=model.log_temperature.detach().clone()
    with torch.no_grad():
        model.log_temperature.add_(math.log(POLICY['temperature_multiplier']))
        result=recipe.predict(model,ctx,keys)
        model.log_temperature.copy_(saved)
    for split in ('tune','hold'):
        result[split]['gene_delta']=np.asarray(POLICY['response_gain']*(result[split]['coefficients']@ctx['decoder'].T)+shift[split],np.float32)
    return result


def run(args):
    global ACTIVE_POOL
    register();ACTIVE_POOL,refs=load_pool(args)
    args.teacher_cache=None;r.train_reliable_teacher=train_teacher
    if args.full_cell_statistics:
        assert all(a in ('mean_cells_all','mean_cells_resample192','mean_cells_farthest192','mean_cells_diverse192') for a in args.arms)
        r.reliability=full_reliability
    # Preserve the existing student loop, objective, seed ordering, diagnostics and hiding.
    r.run(args)
    if any(a in ('mean_cells_farthest192','mean_cells_diverse192') for a in args.arms):sampling_diagnostics(args,ACTIVE_POOL)
    c.write(args.out/'cell_source_references.json',refs)
    c.write(args.out/'cell_protocol.json',dict(cell_cache=str(args.cell_cache),arms=args.arms,student_seeds=args.seeds,teacher_seed=123460,
        teacher_epochs=25,student_epochs=16,policy=POLICY,Family64_noise=.6,
        sampling=dict(resample192='Rotating random windows; complete coverage within ceil(N/192) epochs',
            farthest192='192 greatest distances from own perturbation mean in all-FIT-SD scaled response64; fixed subset',
            diverse192='Four response magnitude rank-quartiles crossed with four spherical direction clusters; balanced without-duplicate rotating views',
            all='All eligible FIT cells'),
        augmentation='Real-cell resampling; no synthetic gene expression or Gaussian cell noise',
        attention='Full within-bag self-attention; memory management splits perturbations, not cells',
        inference='All FIT cells for all uncapped variants, a single forward teacher representation per perturbation',
        full_cell_statistics=args.full_cell_statistics,no_ensemble=True,
        refits='No response/prior/control refits; cell normalization and reliability use all FIT cells' if args.full_cell_statistics else 'No response/prior/control refits; normalizers and reliability weights fixed',HOLD_is_untouched=False))
    ctx,fit,_,_=x.load(r.SOURCE);shift=c.load(r.CALIBRATED/'shift_100.npz');definitions=r.family_definitions()
    rows=c.panel.read_json(args.out/'results.json')
    for row in rows:
        folder=args.out/row['arm']/f"s{row['seed']}";model=r.model_for(row['seed'],row['configuration'],fit)
        model.load_state_dict(torch.load(folder/'model.pt',map_location='cpu',weights_only=True)['state_dict']);model.eval()
        keys=x.tensor(c.load(r.keys_path(args.out,row['configuration']))['keys'])
        predictions=current_predictions(model,ctx,keys,shift);dst=folder/'current_policy';dst.mkdir()
        for s in ('tune','hold'):c.save(dst/f'{s}.npz',**predictions[s])
        row['current_policy']=dict(POLICY,**r.scores(dst,predictions,row['seed'],definitions))
        row['current_policy_prediction_sha256']={s:c.base.sha(dst/f'{s}.npz') for s in ('tune','hold')}
        c.write(folder/'result.json',row);recipe.emit('CURRENT_POLICY_RESULT',row)
        del model;gc.collect();torch.cuda.empty_cache()
    c.write(args.out/'results.json',rows)
    means={arm:{s:float(np.mean([row['current_policy'][s+'_PD'] for row in rows if row['arm']==arm])) for s in ('tune','hold')} for arm in args.arms}
    c.write(args.out/'summary.json',dict(means=means,rows=rows,teacher_fixed=True,policy=POLICY,prediction_averaging=False))
    recipe.emit('CELL_AUGMENTATION_SUMMARY',means)


@torch.no_grad()
def verify(args):
    pool,refs=load_pool(args);ctx,fit,bags,_=x.load(r.SOURCE);shift=c.load(r.CALIBRATED/'shift_100.npz')
    for path,sha in c.panel.read_json(args.out/'input_references.json')['files'].items():assert c.base.sha(Path(path))==sha,path
    for folder in sorted(args.out.glob('teacher_cell_*')):
        meta=c.panel.read_json(folder/'cell_contract.json');model=recipe.FilmTeacher(bags,seed=meta['teacher_seed'])
        assert meta.get('full_cell_statistics',False)==args.full_cell_statistics
        model.load_state_dict(torch.load(folder/'teacher.pt',map_location='cpu',weights_only=True)['state_dict']);model.eval()
        keys=recipe.teacher_bank(model,fit) if meta['inference']=='fixed192' else cell_bank(model,fit,pool,'all')[0]
        np.testing.assert_array_equal(keys.cpu().numpy(),c.load(folder/'keys.npz')['keys'])
        del model;gc.collect();torch.cuda.empty_cache()
    if args.full_cell_statistics:
        saved=c.load(args.out/'full_cell_normalization.npz')
        for key,value in pool.full_statistics.items():np.testing.assert_array_equal(saved[key],value)
    rows=c.panel.read_json(args.out/'results.json')
    for row in rows:
        folder=args.out/row['arm']/f"s{row['seed']}";assert c.base.sha(folder/'model.pt')==row['checkpoint_sha256']
        kp=r.keys_path(args.out,row['configuration']);assert c.base.sha(kp)==row['teacher_keys_sha256']
        keys=x.tensor(c.load(kp)['keys']);model=r.model_for(row['seed'],row['configuration'],fit)
        model.load_state_dict(torch.load(folder/'model.pt',map_location='cpu',weights_only=True)['state_dict']);model.eval()
        raw=recipe.predict(model,ctx,keys);cal=current_predictions(model,ctx,keys,shift)
        for s in ('tune','hold'):
            saved=c.load(folder/'current_policy'/f'{s}.npz');np.testing.assert_array_equal(cal[s]['gene_delta'],saved['gene_delta'])
            assert c.base.sha(folder/'current_policy'/f'{s}.npz')==row['current_policy_prediction_sha256'][s]
            np.testing.assert_array_equal(raw[s]['gene_delta'],c.load(folder/f'{s}.npz')['gene_delta'])
            score=float(c.panel.pearson_delta(saved['gene_delta'],c.load(r.SOURCE/'truth'/f'{s}.npz')['historical']))
            assert score==row['current_policy'][s+'_PD']
        if row['arm']=='mean_cells_fixed192':
            old=stage.ROOT/'direct_mil_recovery_freeze/36601060911-1/candidates/mean_task_family_noise06_individual_mean'
            for s in ('tune','hold'):
                np.testing.assert_array_equal(cal[s]['gene_delta'],c.load(old/f"mean_task_family_noise06_s{row['seed']}_{s}.npz")['gene_delta'])
        del model;gc.collect();torch.cuda.empty_cache()
    c.write(args.out/'runner_verification.json',dict(verified=True,students=len(rows),teacher_count=len(list(args.out.glob('teacher_cell_*'))),
        exact_prediction_replay_error=0.,original_fixed192_student_reproduced=any(row['arm']=='mean_cells_fixed192' for row in rows),
        full_cell_statistics=args.full_cell_statistics,all_cell_cache_sha256=next(iter(refs.values())),
        no_TUNE_HOLD_cells=True,no_ensemble=True))
    recipe.emit('CELL_REPLAY_VERIFIED',dict(students=len(rows),exact_prediction_replay_error=0.))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','run','verify'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--cell-cache',type=Path)
    p.add_argument('--cell-teacher-cache',type=Path)
    p.add_argument('--full-cell-statistics',action='store_true')
    p.add_argument('--arms',nargs='+',default=['mean_cells_'+m for m in MODES])
    p.add_argument('--seeds',nargs='+',type=int,default=[123460]);args=p.parse_args()
    assert os.environ.get('GITHUB_ACTIONS')=='true' and socket.gethostname()=='mantra-rico-l4'
    assert torch.cuda.is_available() and 'L4' in torch.cuda.get_device_name(0)
    c.base.seed_all(123460);stage.d.PRESERVE_QUERY_CORE=True;torch.backends.mha.set_fastpath_enabled(False)
    globals()[args.phase](args)


if __name__=='__main__':main()
