"""FIT-only rederivation of every response-basis dependent input.

The training driver uses alternating blocks: predictor updates, then exact
feature rederivation and teacher adaptation. Every scored checkpoint includes
the complete refreshed dependency state for its current expression basis.
"""
import copy
import gc
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from rico.experiments.archive import direct_mil_external_splits as x
from rico.experiments.archive import direct_mil_cell_augmentation as cells
from rico.domain.ctrl19_holdout import Ctrl19HoldoutConfig,_fit_distribution_mlp,_mean_cluster_targets_by_perturbation
from rico.priors.family64 import load_prior_build
from rico.identifiers import load_gene_catalog

ROOT=Path('/home/machina/rico-controlstate-stopping-experiment')
SOURCE=ROOT/'direct_mil_external_splits/36560927982-1/expanded'

def digest(t):
    if torch.is_tensor(t):t=t.detach().cpu().contiguous().numpy()
    return hashlib.sha256(np.ascontiguousarray(t).tobytes()).hexdigest()

def pad64(t):
    assert t.shape[1]<=64
    return F.pad(t,(0,64-t.shape[1]))

@torch.no_grad()
def svd_projection(memory,rank,*,center=False,whiten=False,previous=None):
    """FIT SVD with orthogonal alignment to the preceding refresh for continuity."""
    mean=memory.mean(0,keepdim=True) if center else memory.new_zeros(1,memory.shape[1])
    _,s,vh=torch.linalg.svd((memory-mean).double(),full_matrices=False)
    width=min(rank,memory.shape[1]);p=vh[:width].T.float()
    if whiten:p=p/s[:width].float().clamp_min(1e-6)[None]
    target=(memory-mean)@p
    if previous is not None:
        assert previous.shape==target.shape
        u,_,v=torch.linalg.svd(target.double().T@previous.double(),full_matrices=False)
        rotation=(u@v).float();p=p@rotation;target=target@rotation
    else:
        pivot=p.abs().argmax(0);sign=p[pivot,torch.arange(width,device=p.device)].sign()
        p=p*torch.where(sign==0,torch.ones_like(sign),sign)[None];target=(memory-mean)@p
    return target,dict(projection=p,mean=mean)

class RidgeSource:
    """Cache the response-independent dual ridge operator, then replace its targets."""
    def __init__(self,raw,fit_rows,widths,penalties):
        raw=np.asarray(raw,np.float32);nf=len(fit_rows)
        rest=np.array([i for i in range(len(raw)) if i not in set(fit_rows)],np.int64)
        a,b=x.prior.c.base._clean_standardize(raw[fit_rows],raw[rest],widths)
        allx=np.empty((len(raw),a.shape[1]-1),np.float32);allx[fit_rows]=a[:,:-1];allx[rest]=b[:,:-1]
        tx=x.tensor(allx);fit=tx[x.tensor(fit_rows)];mu=fit.mean(0);centered=fit-mu
        penalty=x.tensor(np.concatenate([np.full(w,100000.*penalties[n],np.float32) for n,w in widths.items()]))
        kernel=(centered/penalty)@centered.T;kernel=(kernel+kernel.T)*.5
        kernel.diagonal().add_(1.)
        chol=torch.linalg.cholesky(kernel)
        cross=((tx-mu)/penalty)@centered.T
        self.h=torch.cholesky_solve(cross.T,chol).T
        self.fit_rows=x.tensor(fit_rows);self.raw_sha256=digest(raw)
        self.operator_sha256=digest(self.h);self.widths=widths

    @torch.no_grad()
    def apply(self,targets,scale=1.):
        mean=targets.mean(0,keepdim=True);pred=self.h@(targets-mean)+mean
        support=pred[self.fit_rows];mu=support.mean(0);sd=support.std(0,unbiased=False).clamp_min(1e-6)
        return pad64(scale*(pred-mu)/sd)

def source_operators(z):
    refs={};family=x.c.load(x.source_file('parent/fixed/family.npz',refs))
    shared=x.c.load(x.source_file('shared_identity.npz',refs))
    primitive=x.c.load(x.source_file('external_sequence/primitive_features.npz',refs))
    np.testing.assert_array_equal(np.concatenate([shared['perts_'+s] for s in x.SPLITS]),z['catalog'])
    raw=family['source_selected_raw'];parts={};at=0
    for name,width in x.prior.WIDTHS.items():parts[name]=raw[:,at:at+width];at+=width
    assert at==raw.shape[1]
    rows=x.axis_rows(primitive['names'],z['catalog']);go=primitive['go'][rows].astype(np.float32)
    go/=np.maximum(np.linalg.norm(go,axis=1,keepdims=True),1e-8)
    parts['go257']=np.concatenate((go,primitive['go_mask'][rows,None].astype(np.float32)),1)
    names=('gene_family','corum','go257');widths={n:parts[n].shape[1] for n in names}
    main=RidgeSource(np.concatenate([parts[n] for n in names],1),z['rows_fit'],widths,{n:1. for n in names})
    # Preserve the control predictor's own original source recipe. Only its
    # fitted response targets, Family64, and predictor are replaced.
    base=x.prior.c.base
    paths={'gene_family':base.PROD/'inputs/regenerated/priors/gene_family.npz',
        'ppi_spectral':ROOT/'direct_mil_1500_clean_recovery/sources/ppi_spectral.npz',
        'grn_ppr_src':base.GRN_RECOVERY_ROOT/'features/ppi_joung_src.npz',
        'corum':base.PROD/'inputs/regenerated/priors/corum.npz'}
    catalog=load_gene_catalog(base.PROD/'inputs/regenerated/gene_catalog.json')
    canonical=tuple(g.hgnc_id for g in catalog.genes);lookup={v:i for i,v in enumerate(canonical)}
    axes=x.c.load(ROOT/'direct_mil_1500_clean_recovery/stack/family64.npz')
    original_perts=np.concatenate([axes['perts_'+s] for s in ('fit','tune','hold_proxy')])
    original_hgnc=np.concatenate([axes['hgnc_ids_'+s] for s in ('fit','tune','hold_proxy')])
    chosen=x.axis_rows(original_perts,z['catalog']);ix=np.array([lookup[str(h)] for h in original_hgnc[chosen]])
    cp={n:np.asarray(load_prior_build(p,catalog=catalog).matrix,np.float32)[ix] for n,p in paths.items()}
    cw={n:v.shape[1] for n,v in cp.items()}
    control=RidgeSource(np.concatenate(list(cp.values()),1),z['rows_fit'],cw,{n:.125 if n=='ppi_spectral' else 1. for n in cp})
    receipt=dict(main_sources=list(names),main_raw_sha256=main.raw_sha256,main_operator_sha256=main.operator_sha256,
        control_sources=list(cp),control_raw_sha256=control.raw_sha256,control_operator_sha256=control.operator_sha256,
        control_source_paths={n:str(p) for n,p in paths.items()},response_arrays_reused_from_source_files=False)
    return main,control,receipt

class DependencyBuilder:
    def __init__(self,env,out,stage):
        self.original=env;self.out=out;self.stage=stage;self.z=x.c.load(SOURCE/'inputs.npz')
        self.y=x.tensor(self.z['matched']);self.n=len(self.y);self.ep=env[4]
        self.main_source,self.control_source,self.source_receipt=source_operators(self.z)
        self.cell_axes=dict(np.load(out/'sources/cell_axes.npz'))
        self.raw_cells=np.load(out/'sources/fit_cell_residuals.npy',mmap_mode='r')
        self.offsets=self.cell_axes['offsets'];self.counts=np.diff(self.offsets)
        self.owner=torch.repeat_interleave(torch.arange(self.n,device='cuda'),x.tensor(self.counts))
        state=x.c.load(x.CONTROL['expanded']/'data/control_state.npz')
        self.ctrl=x.c.load(x.CONTROL['expanded']/'data/ctrl19.npz')
        self.control_targets={}
        for s in ('fit','tune'):
            names=state['perturbation_labels'][state['split_labels'].astype(str)==s]
            self.control_targets[s]=_mean_cluster_targets_by_perturbation(self.ctrl['cell_cluster_target_'+s],names,tuple(self.z['perts_'+s]))
        current=x.c.load(x.CONTROL['expanded']/'data/matched_targets.npz')
        ix=x.axis_rows(current['ids'],self.z['perts_fit'])
        self.current_y=x.tensor(current['values'][ix])
        self.shift_beta=x.readout.ridge_fit(self.ctrl['ctrl19_fit'],(env[7]['fit']-self.y).cpu().numpy(),100.)
        self.all_templates={s:dict(d, packs=[dict(p) for p in d['packs']]) for s,d in env[2]['graph'].items()}

    @torch.no_grad()
    def project_cells(self,mapping):
        projected=torch.empty(len(self.raw_cells),mapping.shape[1],device='cuda')
        for i in range(0,len(projected),4096):
            block=x.tensor(np.array(self.raw_cells[i:i+4096]));projected[i:i+len(block)]=block@mapping
        return projected

    @torch.no_grad()
    def materialize(self,basis,encoder,previous=None):
        memory=self.y@encoder
        family_target,family_frame=svd_projection(memory,64,center=True,whiten=True,previous=None if previous is None else previous['family_target'])
        family=self.main_source.apply(family_target)
        cmemory=self.current_y@encoder
        control_target,control_frame=svd_projection(cmemory,64,center=True,whiten=True,previous=None if previous is None else previous['control_target'])
        control_family=self.control_source.apply(control_target,scale=1.4)
        response,response_frame=svd_projection(memory,64,previous=None if previous is None else previous['response_target'])
        projected=self.project_cells(encoder@response_frame['projection'])
        mean=projected.mean(0);sd=projected.std(0,unbiased=False).clamp_min(1e-6)
        values=pad64((projected-mean)/sd)
        # Response-based sampling and reliability are rederived in this frame.
        sums=projected.new_zeros(self.n,projected.shape[1]).index_add_(0,self.owner,projected)
        squares=projected.new_zeros(sums.shape).index_add_(0,self.owner,projected.square())
        count=x.tensor(self.counts).float()[:,None];means=sums/count
        variance=((squares-count*means.square())/(count-1).clamp_min(1)).clamp_min(0)
        signal=means.square().sum(1);noise=(variance/count).sum(1)
        reliability=((signal-noise).clamp_min(0)/signal.clamp_min(1e-12)).float()
        geometry=(projected/sd).cpu().numpy();del projected
        pool=cells.CellPool.__new__(cells.CellPool)
        pool.values=values;pool.offsets=self.offsets;pool.counts=self.counts;pool.seed=123460
        pool.geometry=geometry;pool.farthest={};pool.strata={};pool.seen=np.zeros(len(values),np.int32)
        pool.data=dict(perts=self.z['perts_fit'],cell_ids=self.cell_axes['cell_ids'])
        for i in range(self.n):
            lo,hi=self.offsets[i:i+2];v=geometry[lo:hi];radius=np.square(v-v.mean(0)).sum(1)
            pool.farthest[i]=np.sort(np.argsort(-radius,kind='stable')[:min(192,len(v))]+lo)
        standardized=(memory-memory.mean(0))/memory.std(0,unbiased=False).clamp_min(1e-6)
        anchor,anchor_frame=svd_projection(standardized,128,previous=None if previous is None else previous['anchor_target'])
        anchors=F.normalize(F.pad(anchor,(0,128-anchor.shape[1])),dim=1)
        graph_values=pad64((response-response.mean(0))/response.std(0,unbiased=False).clamp_min(1e-6))
        state=dict(basis=basis.detach().clone(),encoder=encoder.detach().clone(),basis_sha256=digest(basis),
            family=family,control_family=control_family,memory=memory,graph_values=graph_values,
            family_target=family_target,control_target=control_target,response_target=response,anchor_target=anchor,
            family_frame=family_frame,control_frame=control_frame,response_frame=response_frame,anchor_frame=anchor_frame,
            cell_mean=mean,cell_std=sd,reliability_raw=reliability,reliability=reliability/reliability.mean().clamp_min(1e-8),anchors=anchors,
            memory_mean=memory.mean(0),memory_std=memory.std(0,unbiased=False).clamp_min(1e-6),
            farthest_sha256=digest(np.concatenate(list(pool.farthest.values()))))
        return state,pool

    def control_predictions(self,state):
        features={s:state['control_family'][x.tensor(self.z['rows_'+s])].cpu().numpy() for s in x.SPLITS}
        cfg=Ctrl19HoldoutConfig(device='cuda',refit_scope='fit_only')
        # Seed isolation keeps teacher/student stochastic streams independent.
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            probabilities,weights,epoch,loss=_fit_distribution_mlp(features,self.control_targets['fit'],self.control_targets['tune'],cfg)
        decoder=self.ctrl['cluster_decoder']
        shift={s:x.tensor(x.readout.ridge_apply(probabilities[s]@decoder,self.shift_beta)) for s in x.SPLITS}
        mean=probabilities['fit'].mean(0);std=np.maximum(probabilities['fit'].std(0),1e-6)
        control={s:x.tensor((probabilities[s]-mean)/std) for s in x.SPLITS}
        state.update(shift=shift,control=control,control_model=weights,control_selected_epoch=epoch,control_tune_KL=loss)

    def fit_view(self,state):
        fit=dict(self.original[3],memory=state['memory'],decoder=state['basis'],matched=self.y,
            mean=state['memory_mean'],std=state['memory_std'],shift=state['shift']['fit'],
            reliability=state['reliability'],reliability_raw=state['reliability_raw'])
        identity=torch.cat((state['family'][x.tensor(self.z['rows_fit'])],x.tensor(self.z['identity'][self.z['rows_fit'],64:]),state['control']['fit']),1)
        fit['identity']=identity
        return fit

    @torch.no_grad()
    def install_graph(self,state):
        ep=self.ep;family=state['family'].new_zeros(ep.gene_count,64)
        for s in x.SPLITS:family[ep.roots[s]]=state['family'][x.tensor(self.z['rows_'+s])]
        support=family[ep.roots['fit']]
        normalized=F.normalize((family-support.mean(0))/support.std(0,unbiased=False).clamp_min(1e-6),dim=1)
        ep.similarity=normalized@normalized[ep.roots['fit']].T;ep.ordinary_top=ep.similarity.topk(17,dim=-1)
        ep.values=state['graph_values'];ep.cache.clear()
        descriptors={}
        for split,template in self.all_templates.items():
            packs=[]
            for block,old in enumerate(template['packs']):
                roots=template['roots'][block*template['pack_chunk']:(block+1)*template['pack_chunk']]
                p=dict(old);nodes=p['nodes'];gp=torch.nonzero(nodes<ep.gene_count).flatten();gn=nodes[gp]
                qr=ep.row[roots][p['owner'][gp]];top=ep.ordinary_top
                candidates,scores=top.indices[gn],top.values[gn]
                valid=(candidates!=qr[:,None])|(qr[:,None]<0)
                position=torch.arange(17,device='cuda').expand_as(candidates)
                select=position.masked_fill(~valid,18).topk(16,largest=False,sorted=True).indices
                donors,logits=candidates.gather(1,select),scores.gather(1,select)
                assert not ((donors==qr[:,None])&(qr[:,None]>=0)).any()
                proxy=((logits/.18).softmax(-1)[...,None]*ep.values[donors]).sum(1)
                row=ep.row[gn];observed=(row>=0)&(row!=qr)
                seed=ep.values.new_zeros(len(nodes),64);seed[gp]=torch.where(observed[:,None],ep.values[row.clamp_min(0)],proxy)
                p['seed']=seed;p['text']=torch.zeros_like(seed);p['text'][gp]=ep.text[gn]*(~observed)[:,None]
                packs.append(p)
            descriptors[split]=dict(template,packs=packs)
        ep.fixed_descriptors=descriptors
        return descriptors

    def environment(self,state):
        env=list(self.original);ctx=dict(env[2]);ctx.update(memory=state['memory'],decoder=state['basis'],
            student_features={s:torch.cat((state['family'][x.tensor(self.z['rows_'+s])],x.tensor(self.z['identity'][self.z['rows_'+s],64:])),1) for s in x.SPLITS},graph=self.install_graph(state))
        env[2]=ctx;env[3]=self.fit_view(state);env[4]=self.ep;env[5]=state['keys'];env[6]=state['shift']
        return tuple(env)

    def teacher(self,k,seed):
        model=cells.recipe.FilmTeacher({'new_bags':np.empty((1,1,64),np.float32)},seed=seed)
        if k!=210:
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                torch.manual_seed(seed+419)
                old=model.encoder.coeff_head[-1];model.encoder.coeff_head[-1]=nn.Linear(old.in_features,k,device='cuda')
        opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001,fused=True)
        return model,opt

    def train_teacher(self,state,pool,model,opt,start,epochs,seed):
        fit=self.fit_view(state);history=[]
        for epoch in range(start+1,start+epochs+1):
            self.stage('teacher_epoch',epoch=epoch)
            torch.manual_seed(seed+501771+epoch);torch.cuda.manual_seed(seed+501771+epoch)
            model.eval();bank,_=cells.cell_bank(model,fit,pool,'all');model.train();sums={}
            order=torch.randperm(self.n,device='cuda',generator=torch.Generator(device='cuda').manual_seed(seed+91+epoch)).cpu().numpy()
            for at in range(0,self.n,128):
                batch=order[at:at+128];opt.zero_grad(set_to_none=True)
                for ids in pool.chunks(batch,'farthest192',epoch):
                    bag,mask=pool.view(ids,'farthest192',epoch)
                    parts=cells.teacher_terms(model,fit,bank,x.tensor(ids),bag,mask,state['anchors'],epoch)
                    (sum(parts.values())*(len(ids)/len(batch))).backward()
                    for name,v in parts.items():sums[name]=sums.get(name,0.)+len(ids)*float(v.detach())
                torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);opt.step()
            history.append(dict(epoch=epoch,losses={n:v/self.n for n,v in sums.items()}))
        model.eval();state['keys'],_=cells.cell_bank(model,self.fit_view(state),pool,'all')
        return history
