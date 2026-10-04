"""Bounded, matched student-objective recovery on the frozen expanded frame.

The historical response population, controls, axes, donor bank and preprocessing
stay fixed. Teacher changes are explicit registered arms. TUNE/HOLD are
development sets in these experiments.
"""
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

from rico.experiments.archive import direct_mil_external_splits as x

c, b, stage, recipe = x.c, x.b, x.stage, x.recipe
SOURCE = stage.ROOT/'direct_mil_external_splits/36560927982-1/expanded'
BASE = dict(mse=1., coef_corr=.2, gene_corr=0., alignment=1., ratio_rate=30., epochs=16)
ARMS = {
    'baseline': BASE,
    'coef_align02': dict(BASE, alignment=.2),
    'gene02_align1': dict(BASE, coef_corr=0., gene_corr=.2),
    'gene02_align02': dict(BASE, coef_corr=0., gene_corr=.2, alignment=.2),
    'gene1_align02': dict(BASE, coef_corr=0., gene_corr=1., alignment=.2),
    'gene1_mse01_align02': dict(BASE, mse=.1, coef_corr=0., gene_corr=1., alignment=.2),
    'gene1_mse01_align02_ratio10': dict(BASE, mse=.1, coef_corr=0., gene_corr=1., alignment=.2, ratio_rate=10.),
    'baseline_temp10': dict(BASE, temperature_rate=10.),
    'gene02_temp10': dict(BASE, coef_corr=0., gene_corr=.2, temperature_rate=10.),
    'gene02_temp3': dict(BASE, coef_corr=0., gene_corr=.2, temperature_rate=3.),
    'gene02_e32': dict(BASE, coef_corr=0., gene_corr=.2, epochs=32),
    'gene02_temp10_e32': dict(BASE, coef_corr=0., gene_corr=.2, temperature_rate=10., epochs=32),
    'gene02_kl1': dict(BASE, coef_corr=0., gene_corr=.2, alignment=0., relational=1.),
    'gene02_kl02_raw08': dict(BASE, coef_corr=0., gene_corr=.2, alignment=.8, relational=.2),
    'gene02_raw3': dict(BASE, coef_corr=0., gene_corr=.2, alignment=3.),
    'gene02_reliable_alignment': dict(BASE, coef_corr=0., gene_corr=.2, reliability='alignment'),
    'gene02_reliable_all': dict(BASE, coef_corr=0., gene_corr=.2, reliability='all'),
    'gene02_valuegain': dict(BASE, coef_corr=0., gene_corr=.2, value_calibration='gain'),
    'gene02_valuenorm': dict(BASE, coef_corr=0., gene_corr=.2, value_calibration='norm'),
    'gene02_mse01': dict(BASE, coef_corr=0., gene_corr=.2, mse=.1),
    'gene02_reliable_mse01': dict(BASE, coef_corr=0., gene_corr=.2, mse=.1, reliability='all'),
    'gene02_alltext': dict(BASE, coef_corr=0., gene_corr=.2, all_node_text=True),
    'gene02_reliable_alltext': dict(BASE, coef_corr=0., gene_corr=.2, reliability='all', all_node_text=True),
    'gene02_reliable_teacher': dict(BASE, coef_corr=0., gene_corr=.2, reliability='all', teacher='reliable'),
    'gene02_task_teacher': dict(BASE, coef_corr=0., gene_corr=.2, mse=.1, reliability='all', teacher='gene'),
    'gene02_reliable_task_teacher': dict(BASE, coef_corr=0., gene_corr=.2, mse=.1, reliability='all', teacher='reliable_gene'),
    'gene02_reliable_gram001': dict(BASE, coef_corr=0., gene_corr=.2, mse=.1, reliability='all', gram=.01),
    'gene02_reliable_metric1': dict(BASE, coef_corr=0., gene_corr=.2, mse=.1, reliability='all', matrix_rate=1.),
    'gene02_reliable_gram001_metric1': dict(BASE, coef_corr=0., gene_corr=.2, mse=.1, reliability='all', gram=.01, matrix_rate=1.),
    'gene02_gene1_teacher': dict(BASE, coef_corr=0., gene_corr=.2, mse=.1, reliability='all', teacher='gene1'),
    'gene02_taskprimary_teacher': dict(BASE, coef_corr=0., gene_corr=.2, mse=.1, reliability='all', teacher='gene_task'),
    'gene02_anchor_teacher': dict(BASE, coef_corr=0., gene_corr=.2, mse=.1, reliability='all', teacher='anchor_only'),
    'gene02_task_anchor_teacher': dict(BASE, coef_corr=0., gene_corr=.2, mse=.1, reliability='all', teacher='gene_anchor'),
    'gene02_projected_anchor_teacher': dict(BASE, coef_corr=0., gene_corr=.2, mse=.1, reliability='all', teacher='anchor_projected'),
    'gene02_task_projected_anchor_teacher': dict(BASE, coef_corr=0., gene_corr=.2, mse=.1, reliability='all', teacher='gene_anchor_projected'),
    'gene02_task_teacher_t123461': dict(BASE, coef_corr=0., gene_corr=.2, mse=.1, reliability='all', teacher='gene', teacher_seed=123461),
    'gene02_task_teacher_t123462': dict(BASE, coef_corr=0., gene_corr=.2, mse=.1, reliability='all', teacher='gene', teacher_seed=123462),
}

# Short single-model mean-recovery sprint; the teacher and input frame are reused.
MEAN_BASE=ARMS['gene02_task_teacher']
ARMS.update({
    'mean_task_e24':dict(MEAN_BASE,epochs=24),
    'mean_task_e32':dict(MEAN_BASE,epochs=32),
    'mean_task_mse0':dict(MEAN_BASE,mse=0.),
    'mean_task_readout':dict(MEAN_BASE,objective_readout='frozen_gain15_shift100'),
    'mean_task_recon_gene':dict(MEAN_BASE,reconstruction_frame='decoded_gene'),
    'mean_task_rel_floor25':dict(MEAN_BASE,reliability_floor=.25),
    'mean_task_width128':dict(MEAN_BASE,student_width=128),
    'mean_task_width512':dict(MEAN_BASE,student_width=512),
    'mean_task_residual':dict(MEAN_BASE,student_residual=True),
    'mean_task_family_noise02':dict(MEAN_BASE,family_noise=.2),
    'mean_task_family_noise04':dict(MEAN_BASE,family_noise=.4),
    'mean_task_family_noise06':dict(MEAN_BASE,family_noise=.6),
    'mean_task_width128_noise04':dict(MEAN_BASE,student_width=128,family_noise=.4),
    'mean_task_noise04_e24':dict(MEAN_BASE,family_noise=.4,epochs=24),
    'mean_task_family_noise08':dict(MEAN_BASE,family_noise=.8),
    'mean_task_family_noise10':dict(MEAN_BASE,family_noise=1.),
    'mean_task_noise06_encoder':dict(MEAN_BASE,family_noise=.6,noise_scope='encoder'),
    'mean_task_noise06_scorer':dict(MEAN_BASE,family_noise=.6,noise_scope='scorer'),
    'mean_task_noise06_align05':dict(MEAN_BASE,family_noise=.6,alignment=.5),
    'mean_task_noise06_align2':dict(MEAN_BASE,family_noise=.6,alignment=2.),
    'mean_task_noise06_hide10':dict(MEAN_BASE,family_noise=.6,withholding=.1),
    'mean_task_noise06_batch64':dict(MEAN_BASE,family_noise=.6,batch_size=64),
    'mean_task_response_gate3':dict(MEAN_BASE,response_balance_rate=3.),
    'mean_task_noise06_gate3':dict(MEAN_BASE,family_noise=.6,response_balance_rate=3.),
    'mean_task_noise06_gate03':dict(MEAN_BASE,family_noise=.6,response_balance_rate=.3),
    'mean_task_noise06_t123461':dict(MEAN_BASE,family_noise=.6,teacher_seed=123461),
    'mean_task_noise06_t123462':dict(MEAN_BASE,family_noise=.6,teacher_seed=123462),
    'mean_task_noise06_interaction01':dict(MEAN_BASE,family_noise=.6,interaction_noise=.1),
    'mean_task_noise06_interaction03':dict(MEAN_BASE,family_noise=.6,interaction_noise=.3),
    'mean_task_noise06_dropout01':dict(MEAN_BASE,family_noise=.6,student_dropout=.1),
    'mean_task_noise06_dropout02':dict(MEAN_BASE,family_noise=.6,student_dropout=.2),
})
CALIBRATED=stage.ROOT/'direct_mil_recovery_freeze/36568672547-1'


def weights_for(fit,cfg,idx):
    if not cfg.get('reliability_floor'):return fit['reliability'][idx]
    value=cfg['reliability_floor']+(1-cfg['reliability_floor'])*fit['reliability_raw']
    return (value/value.mean())[idx]


def hide_for(episode,idx,generator,cfg):
    fraction=cfg.get('withholding',.2)
    if fraction==.2:return episode.hide(idx,generator)
    hidden=torch.zeros(episode.n,dtype=torch.bool,device='cuda');hidden[idx]=True
    count=max(len(idx),math.ceil(fraction*episode.n));pool=torch.where(~hidden)[0]
    order=torch.randperm(len(pool),generator=generator,device='cuda')
    hidden[pool[order[:count-len(idx)]]]=True
    return hidden


class ValueCalibratedStudent(x.BalancedIdentityMetricStudent):
    """FIT-learned value strength; shared retrieval metric stays unchanged."""
    def __init__(self, core, fit, mode):
        super().__init__(core,'pre',.1)
        response=fit['memory']@fit['decoder'].T
        norm=(response-response.mean(1,keepdim=True)).norm(dim=1).clamp_min(1e-8)
        log_norm=norm.log();log_norm=log_norm-log_norm.mean()
        self.register_buffer('donor_log_norm',log_norm)
        self.log_value_gain=torch.nn.Parameter(self.matrix.new_zeros(()))
        self.value_exponent=torch.nn.Parameter(self.matrix.new_zeros(()),requires_grad=mode=='norm')

    def value_bank(self,memory):
        gain=(self.log_value_gain-self.value_exponent*self.donor_log_norm).clamp(-6,6).exp()
        return memory*gain[:,None]

    def retrieve(self,query,identity,fit_identity,keys,memory,idx=None,hidden=None):
        _,weights=super().retrieve(query,identity,fit_identity,keys,memory,idx,hidden)
        return weights@self.value_bank(memory),weights


def model_for(seed,cfg,fit):
    model=x.model_for(SOURCE,seed)
    if cfg.get('response_balance_rate'):model=ResponseBalancedStudent(model.core)
    if cfg.get('student_width'):
        width=cfg['student_width'];student=model.core.student
        scalar=c.panel.read_json(SOURCE/'active/identities/split_go_learned/metadata.json')['interaction_scalar']
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(seed)
            student.body=torch.nn.Sequential(torch.nn.Linear(176,width),torch.nn.SiLU(),torch.nn.LayerNorm(width),
                torch.nn.Linear(width,width),torch.nn.SiLU()).cuda()
            student.proto=torch.nn.Linear(width,128,device='cuda');student.weight=torch.nn.Linear(width,1,device='cuda')
            model.core.graph_input=torch.nn.Linear(64,width,bias=False,device='cuda')
        with torch.no_grad():
            student.body[0].weight[:,64:].div_(scalar);model.core.graph_input.weight.zero_()
    if cfg.get('student_residual'):
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(seed+331)
            model.core.student.body.append(ResidualStudentBlock(256).cuda())
    if cfg.get('student_dropout'):
        model.core.student.body.append(torch.nn.Dropout(cfg['student_dropout']))
    if cfg.get('value_calibration'):
        model=ValueCalibratedStudent(model.core,fit,cfg['value_calibration'])
    model.core.text_on_observed=cfg.get('all_node_text',False)
    model.gram_coefficient=cfg.get('gram',.1)
    return model


class ResidualStudentBlock(torch.nn.Module):
    def __init__(self,width):
        super().__init__()
        self.norm=torch.nn.LayerNorm(width)
        self.up=torch.nn.Linear(width,width*2)
        self.down=torch.nn.Linear(width*2,width)
        torch.nn.init.zeros_(self.down.weight);torch.nn.init.zeros_(self.down.bias)

    def forward(self,value):
        return value+self.down(F.silu(self.up(self.norm(value))))


class ResponseBalancedStudent(x.BalancedIdentityMetricStudent):
    """Learn response/biology scale without penalizing it as metric distortion."""
    def __init__(self,core):
        super().__init__(core,'pre',.1)
        self.log_response_biology_ratio=torch.nn.Parameter(self.matrix.new_zeros(()))

    def embed(self,response,identity):
        gain=(self.log_response_biology_ratio/2).exp()
        value=torch.cat((gain*F.normalize(response,dim=1),self.biology(identity)/gain),1)
        return F.normalize(F.linear(value,self.matrix),dim=1)


def parameter_groups(named):
    groups=b.direct.parameter_groups(named)
    ids=[i for i,(name,_) in enumerate(named) if name=='log_response_biology_ratio']
    if ids:groups['log_response_biology_ratio']=ids
    return groups


def reliability(bags,fit,out):
    mask=x.tensor(bags['masks']);n=mask.sum(1).clamp_min(2)
    raw=(x.tensor(bags['new_bags'])*x.tensor(bags['normalizer_std'])+x.tensor(bags['normalizer_mean']))
    raw=raw*x.tensor(bags['new_std'])+x.tensor(bags['new_mean'])
    mean=(raw*mask[:,:,None]).sum(1)/n[:,None]
    variance=((raw-mean[:,None]).square()*mask[:,:,None]).sum(1)/(n[:,None]-1)
    noise=variance.sum(1)/n;total=mean.square().sum(1)
    value=((total-noise).clamp_min(0)/total.clamp_min(1e-12)).float()
    fit['reliability_raw']=value
    fit['reliability']=value/value.mean().clamp_min(1e-8)
    c.save(out/'FIT_reliability.npz',reliability=value.cpu().numpy(),normalized_weight=fit['reliability'].cpu().numpy(),
        mean_energy=total.cpu().numpy(),noise_energy=noise.cpu().numpy(),sampled_cells=n.cpu().numpy())
    c.write(out/'reliability_definition.json',dict(estimator='max(||bag mean||^2-tr(sample covariance)/n,0)/||bag mean||^2',
        frame='De-normalized matched-response64 coordinates; sampled teacher cells only',
        normalization='Divide weights by FIT mean; no clipping of cells or population changes',
        caveat='Shared control anchoring can correlate cells; this is a measurement-reliability hypothesis, not independent biological replication',
        original733_mean=float(value[:733].mean()),added970_mean=float(value[733:].mean()),minimum=float(value.min()),maximum=float(value.max())))


def gene_anchor(fit,folder,projected=False):
    # Pearson geometry in measured matched-gene space, preserving all FIT rows.
    recipe.emit('GENE_ANCHOR_START',dict(FIT=len(fit['memory']),genes=fit['matched'].shape[1]))
    y=(fit['memory'].double()@fit['decoder'].double().T) if projected else fit['matched'].double()
    y=y-y.mean(1,keepdim=True)
    y=F.normalize(y,dim=1)
    gram=y@y.T;values,vectors=torch.linalg.eigh(gram)
    values=values[-128:].flip(0).clamp_min(1e-12);vectors=vectors[:,-128:].flip(1)
    basis=(y.T@vectors)/values.sqrt()[None]
    signs=torch.sign(basis[basis.abs().argmax(0),torch.arange(128,device='cuda')]);signs[signs==0]=1.
    basis=basis*signs;coordinates=F.normalize(y@basis,dim=1)
    c.save(folder/'anchor_projection.npz',basis=basis.cpu().numpy(),coordinates=coordinates.cpu().numpy(),singular=values.sqrt().cpu().numpy())
    c.write(folder/'anchor_definition.json',dict(frame='Measured historical matched-gene residual; per-row gene centering and L2 normalization; FIT-only rank128',
        no_axis_whitening=True,decoded_existing_response210=projected,energy_fraction=float(values.sum()/gram.trace()),
        mean_pairwise_cosine_error=float((coordinates@coordinates.T-gram).abs().mean()),
        prior_anchor='Standardized 210-coefficient SVD128',HOLD_TUNE_used=False))
    return coordinates.float()


def teacher_name(mode,seed=123460):
    return 'teacher_'+mode+(f'_s{seed}' if seed!=123460 else '')


def train_reliable_teacher(args,fit,bags,mode='reliable',seed=123460):
    folder=args.out/teacher_name(mode,seed);folder.mkdir()
    c.base.seed_all(seed);model=recipe.FilmTeacher(bags,seed=seed)
    coordinates=gene_anchor(fit,folder,'projected' in mode) if 'anchor' in mode else recipe.anchor_targets(fit,folder)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001,fused=True)
    generator=torch.Generator(device='cuda').manual_seed(seed+91)
    history=[];diagnostics=[]
    def losses(bank,idx,epoch):
        key,z=model(fit['identity'][idx],fit['bag'][idx],fit['mask'][idx])
        mem,mean,std=fit['memory'],fit['mean'],fit['std']
        w=fit['reliability'][idx] if mode.startswith('reliable') else 1.
        logits=(key@bank.T/.1).scatter(1,idx[:,None],-torch.inf);pred=logits.softmax(1)@mem
        fade=1. if epoch<=5 else 1.-.9*(min(epoch,15)-5)/10
        per_row=dict(direct_coefficient=(z-(mem[idx]-mean)/std).square().mean(1),
            direct_gene=((z*std+mean)@fit['decoder'].T-fit['matched'][idx]).square().mean(1),
            retrieval_coefficient=((pred-mem[idx])/std).square().mean(1),
            retrieval_correlation=.2*(1-c.base.rowcorr_t(pred,mem[idx])),
            anchor=fade*(1-F.cosine_similarity(key,coordinates[idx],dim=1)))
        if 'gene' in mode:
            global_head=(z*std+mean)@fit['decoder'].T+fit['shift'][idx]
            global_retrieval=pred@fit['decoder'].T+fit['shift'][idx]
            pd_weight=1. if mode in ('gene1','gene_task') else .2
            per_row['direct_gene_correlation']=pd_weight*(1-row_pd(global_head,fit['global_truth'][idx]))
            per_row['retrieval_correlation']=pd_weight*(1-row_pd(global_retrieval,fit['global_truth'][idx]))
            if mode=='gene_task':
                per_row['direct_coefficient']=.1*per_row['direct_coefficient']
                per_row['retrieval_coefficient']=.1*per_row['retrieval_coefficient']
        parts={n:(w*v).mean() for n,v in per_row.items()}
        return sum(parts.values()),parts
    for epoch in range(1,26):
        model.eval();bank=recipe.teacher_bank(model,fit);model.train()
        order=torch.randperm(len(bank),device='cuda',generator=generator);sums={};norms=[]
        for step,start in enumerate(range(0,len(bank),128)):
            idx=order[start:start+128];loss,parts=losses(bank,idx,epoch)
            if step==0 and epoch in (1,5,15,25):
                named=list(model.named_parameters());params=[p for _,p in named]
                record={}
                for n,v in parts.items():
                    gs=torch.autograd.grad(v,params,retain_graph=True,allow_unused=True)
                    gs=[torch.zeros_like(p) if g is None else g for p,g in zip(params,gs)]
                    record[n]=b.direct.group_stats(gs,named,{'teacher_all':list(range(len(params)))})
                diagnostics.append(dict(epoch=epoch,gradients=record));c.write(folder/'diagnostics.json',diagnostics)
            opt.zero_grad(set_to_none=True);loss.backward()
            norms.append(float(torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)));opt.step()
            for n,v in parts.items():sums[n]=sums.get(n,0.)+len(idx)*float(v.detach())
        history.append(dict(epoch=epoch,losses={n:v/len(bank) for n,v in sums.items()},max_gradient_norm=max(norms)))
        c.write(folder/'history.json',history)
        if epoch in (1,5,15,25):recipe.emit('RELIABLE_TEACHER',dict(mode=mode,teacher_seed=seed,**history[-1]))
    model.eval();keys=recipe.teacher_bank(model,fit)
    torch.save(dict(state_dict=stage.cpu(model.state_dict()),optimizer=stage.cpu(opt.state_dict()),seed=seed,epoch=25,mode=mode),folder/'teacher.pt')
    c.save(folder/'keys.npz',keys=keys.cpu().numpy())
    return keys


def keys_path(out,cfg):
    if cfg.get('teacher_keys_relative'):return out/cfg['teacher_keys_relative']
    return (out/teacher_name(cfg['teacher'],cfg.get('teacher_seed',123460))/'keys.npz') if cfg.get('teacher') else SOURCE/'teacher25/keys.npz'


def row_pd(p, y):
    p = p-p.mean(1, keepdim=True)
    y = y-y.mean(1, keepdim=True)
    return (p*y).sum(1)/(p.norm(dim=1)*y.norm(dim=1)+1e-8)


def prediction_terms(pred, fit, idx, cfg):
    weight=weights_for(fit,cfg,idx) if cfg.get('reliability')=='all' else 1.
    terms = dict(coefficient=cfg['mse']*(weight*(pred-fit['memory'][idx]).square().mean(1)).mean())
    if not cfg.get('reliability'):
        terms['coefficient']=cfg['mse']*F.mse_loss(pred,fit['memory'][idx])
    if cfg['coef_corr']:
        terms['correlation'] = cfg['coef_corr']*(1-c.base.rowcorr_t(pred, fit['memory'][idx]).mean())
    if cfg['gene_corr']:
        if cfg.get('objective_readout'):
            gene = 1.5*(pred@fit['decoder'].T)+fit['calibrated_shift'][idx]
        else:gene = pred@fit['decoder'].T+fit['shift'][idx]
        terms['gene_correlation'] = cfg['gene_corr']*(weight*(1-row_pd(gene, fit['global_truth'][idx]))).mean()
        if not cfg.get('reliability'):
            terms['gene_correlation']=cfg['gene_corr']*(1-row_pd(gene,fit['global_truth'][idx]).mean())
    return terms


def relational_loss(model, query, features, keys, idx, hidden):
    # Match donor relationships, allowing task-irrelevant latent differences.
    # Distillation reaches the student only; retrieval still trains W/gate/temp.
    matrix=model.matrix.detach();scale=model.scales().detach()
    def embed(response, identity):
        value=torch.cat((F.normalize(response,dim=1),F.normalize(identity*scale,dim=1)),1)
        return F.normalize(F.linear(value,matrix),dim=1)
    donors=embed(keys[~hidden],features[~hidden]).detach()
    temperature=model.log_temperature.detach().exp()*1.4
    predicted=(embed(query,features[idx])@donors.T/temperature).log_softmax(1)
    with torch.no_grad():target=(embed(keys[idx],features[idx])@donors.T/temperature).softmax(1)
    return F.kl_div(predicted,target,reduction='batchmean')


def objective(model, ctx, fit, keys, idx, episode, hidden, cfg):
    features = ctx['student_features']['fit']
    query_identity=features[idx]
    if model.training and cfg.get('family_noise'):
        noise=torch.randn_like(query_identity[:,:64])*features[:,:64].std(0,unbiased=False)*cfg['family_noise']
        query_identity=torch.cat((query_identity[:,:64]+noise,query_identity[:,64:]),1)
    if model.training and cfg.get('interaction_noise'):
        noise=torch.randn_like(query_identity[:,64:])*features[:,64:].std(0,unbiased=False)*cfg['interaction_noise']
        query_identity=torch.cat((query_identity[:,:64],query_identity[:,64:]+noise),1)
    encoder_identity=features[idx] if cfg.get('noise_scope')=='scorer' else query_identity
    scorer_identity=features[idx] if cfg.get('noise_scope')=='encoder' else query_identity
    query = model.query(encoder_identity, episode.build(idx, hidden))
    pred, weights = model.retrieve(query, scorer_identity, features, keys, fit['memory'], idx, hidden)
    # Check on-device without a dynamic boolean gather or scalar GPU sync.
    torch._assert_async(weights.detach().masked_fill(~hidden[None], 0).abs().amax() == 0,
                        'Withheld donors received retrieval weight')
    parts = prediction_terms(pred, fit, idx, cfg)
    parts['metric_regularization'] = model.penalty()
    parts['alignment'] = cfg['alignment']*(1-F.cosine_similarity(query, keys[idx].detach(), dim=1).mean())
    if cfg.get('reliability'):
        parts['alignment']=cfg['alignment']*(weights_for(fit,cfg,idx)*(1-F.cosine_similarity(query,keys[idx].detach(),dim=1))).mean()
    if cfg.get('relational'):
        parts['relational']=cfg['relational']*cfg['relational_scale']*relational_loss(model,query,features,keys,idx,hidden)
    full = model.query(features, ctx['graph']['fit'])
    reconstruction=(fit['memory']-fit['mean'])/fit['std']
    if cfg.get('reconstruction_frame')=='decoded_gene':reconstruction=fit['gene_reconstruction']
    parts['reconstruction'] = .1*recipe.varpro(full, reconstruction)
    return sum(parts.values()), parts, query, weights


def diagnostic(model, ctx, fit, keys, episode, idx, epoch, cfg):
    model.eval()
    hidden = hide_for(episode,idx,torch.Generator(device='cuda').manual_seed(x.SEEDS[0]+8871),cfg)
    _, parts, q, weights = objective(model, ctx, fit, keys, idx, episode, hidden, cfg)
    named = [(n,p) for n,p in model.named_parameters() if p.requires_grad]
    params = [p for _,p in named]; groups = parameter_groups(named)
    grads = {}
    for name, term in parts.items():
        values = torch.autograd.grad(term, params, retain_graph=True, allow_unused=True)
        grads[name] = [torch.zeros_like(p) if g is None else g.detach() for p,g in zip(params,values)]
    retrieval_names = [n for n in parts if n in ('coefficient','correlation','gene_correlation')]
    grads['retrieval'] = [sum(grads[n][i] for n in retrieval_names) for i in range(len(params))]
    wi = next(i for i,(n,_) in enumerate(named) if n=='matrix')
    gi = next(i for i,(n,_) in enumerate(named) if n=='log_family_interaction_ratio')
    ti = next(i for i,(n,_) in enumerate(named) if n=='log_temperature')
    result = dict(epoch=epoch, losses={n:float(v.detach()) for n,v in parts.items()},
        gradient_groups={n:b.direct.group_stats(v,named,groups) for n,v in grads.items()},
        W_column_gradients={n:b.direct.matrix_stats(v[wi],model) for n,v in grads.items()},
        signed_log_ratio_gradients={n:float(v[gi]) for n,v in grads.items()},
        signed_log_temperature_gradients={n:float(v[ti]) for n,v in grads.items()},
        retrieval_gradient_cosines={g:{n:b.direct.cosine(grads['retrieval'],grads[n],groups[g])
            for n in parts if n not in retrieval_names} for g in ('student','matrix')})
    for term, blocks in result['W_column_gradients'].items():
        for name, values in blocks.items():
            pn=float(model.matrix[:,b.direct.blocks(model)[name]].detach().norm())
            values['parameter_norm']=pn; values['relative_norm']=values['norm']/pn if pn>1e-12 else None
    features = ctx['student_features']['fit']
    qr = q.detach().requires_grad_(); xr = features[idx].detach().clone().requires_grad_()
    pred,_ = model.retrieve(qr,xr,features,keys,fit['memory'],idx,hidden)
    target = sum(prediction_terms(pred,fit,idx,cfg).values())
    dq,dx = torch.autograd.grad(target,(qr,xr))
    result['scorer_input_gradient_rms'] = dict(response=float(dq.square().mean().sqrt()),
        family=float(dx[:,:64].square().mean().sqrt()),interaction=float(dx[:,64:].square().mean().sqrt()))
    with torch.no_grad():
        singular=torch.linalg.svdvals(model.matrix.double())
        result['geometry']=dict(family_interaction_ratio=float(model.scales()[0]/model.scales()[64]),
            temperature=float(model.log_temperature.exp()),W_condition=float(singular.max()/singular.min()),
            W_change_norm=float((model.matrix-model.eye).norm()))
        if hasattr(model,'log_response_biology_ratio'):
            result['geometry']['response_biology_amplitude_ratio']=float(model.log_response_biology_ratio.exp())
        if hasattr(model,'value_exponent'):
            result['geometry']['value_exponent']=float(model.value_exponent)
            result['geometry']['value_gain']=float(model.log_value_gain.exp())
        entropy=-(weights*weights.clamp_min(1e-30).log()).sum(1)
        result['donors']=dict(effective_count=float(entropy.exp().mean()),top1_mass=float(weights.max(1).values.mean()),
            added970_mass=float(weights[:,733:].sum(1).mean()),hidden_max=float(weights[:,hidden].abs().max()))
        result['raw_teacher_cosine']=float(F.cosine_similarity(q,keys[idx],dim=1).mean())
    return result


def family_definitions():
    from rico.experiments.archive.direct_mil_error_profiles import HGNC_SHA
    root=stage.ROOT/'graph_context_cloud_features/fixed_intrinsics_v1'
    rec=c.panel.read_json(root/'source_manifest.json')['download_hgnc_complete_set/source']
    path=Path(rec.get('materialized_path') or rec['local'])
    assert c.base.sha(path)==HGNC_SHA==rec['identity']['sha256']
    docs={r['hgnc_id']:r for r in json.loads(path.read_text())['response']['docs']}
    definitions={}
    for row in c.panel.read_json(root/'full_catalog.json')['genes']:
        value=docs.get(row['hgnc_id'],{}).get('gene_group',[])
        for name in [row['symbol'],*row['aliases'],row['hgnc_id']]: definitions[name.upper()]=value
    return definitions


def scores(folder, predictions, seed, definitions):
    result={};profiles={}
    for s in ('tune','hold'):
        truth=c.load(SOURCE/'truth'/f'{s}.npz'); pred=predictions[s]
        np.testing.assert_array_equal(pred['perts'],truth['perts'])
        p=pred['gene_delta'].astype(np.float64);y=truth['historical'].astype(np.float64)
        result[s+'_PD']=float(c.panel.pearson_delta(p,y))
        a=p-p.mean(1,keepdims=True);d=y-y.mean(1,keepdims=True)
        pd=(a*d).sum(1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(d,axis=1)+1e-8)
        ref=c.load(SOURCE/'students'/f's{seed}'/f'{s}.npz')['gene_delta'].astype(np.float64)
        ref-=ref.mean(1,keepdims=True)
        refpd=(ref*d).sum(1)/(np.linalg.norm(ref,axis=1)*np.linalg.norm(d,axis=1)+1e-8)
        magnitude=np.sqrt(np.mean(y*y,axis=1)); bins=np.searchsorted(np.quantile(magnitude,[.25,.5,.75]),magnitude,side='right')
        rows=[]
        masks={f'response_Q{i+1}':bins==i for i in range(4)}
        groups={}
        for i,pert in enumerate(pred['perts']):
            for g in definitions.get(str(pert).upper(),[]):groups.setdefault(g,[]).append(i)
        for g,indices in groups.items():
            mask=np.zeros(len(pd),bool);mask[indices]=True;masks['HGNC: '+g]=mask
        for name,mask in masks.items():
            rows.append(dict(group=name,n=int(mask.sum()),mean_PD=float(pd[mask].mean()),
                delta_baseline=float((pd-refpd)[mask].mean()),truth_RMS=float(magnitude[mask].mean()),
                predicted_RMS=float(np.sqrt(np.mean(p[mask]**2,axis=1)).mean()),small_group=int(mask.sum())<10))
        profiles[s]=rows
        c.save(folder/f'errors_{s}.npz',perts=pred['perts'],pearson_delta=pd,baseline_PD=refpd,
            truth_RMS=magnitude,predicted_RMS=np.sqrt(np.mean(p*p,axis=1)))
    c.write(folder/'error_profiles.json',profiles)
    return result


def prepare(args):
    args.out.mkdir(parents=True,exist_ok=True)
    assert c.panel.read_json(SOURCE.parent/'runner_verification.json')['verified']
    refs={}
    for relative in ('inputs.npz','teacher_inputs.npz','graph.pt','teacher25/keys.npz',
                     'active/identities/split_go_learned/metadata.json',
                     'truth/fit.npz','truth/tune.npz','truth/hold.npz'):
        x.cloud_file(SOURCE.parent,'expanded/'+relative,refs,'cloud_results.ref.json')
    c.write(args.out/'input_references.json',dict(files=refs,source_snapshot=c.panel.read_json(SOURCE.parent/'cloud_results.ref.json')['snapshot']))
    c.write(args.out/'protocol.json',dict(source_commit=os.environ['GITHUB_SHA'],run_id=os.environ['GITHUB_RUN_ID'],
        authoritative_population='Historical treated cells + current 5-MAD-QC controls',
        source=str(SOURCE),FIT=1703,TUNE=82,HOLD=272,arms={k:ARMS[k] for k in args.arms},seeds=args.seeds,
        fixed='All preprocessing, full240 teacher architecture and 25-epoch budget, observed graph, donor bank, full176 C304 learned scorer, 20% coherent donor withholding; teacher weights and task losses vary only in registered teacher arms',
        gene_objective='Per-perturbation Pearson delta of decoded prediction plus fixed predicted control shift against FIT historical global-control truth',
        training='Fixed budget from each arm configuration; seeded ordering and hiding streams; LR .001 epochs1-8,.0003 epochs9-16,.0001 afterward; no per-epoch checkpoint selection',
        selection='TUNE primary; HOLD may decide near ties as requested; all screen results disclosed; HOLD is development, not untouched test',
        target='Expanded mean HOLD PD >=0.619 over independent single models; no ensembles',
        production_pointer_changed=False))


def run(args):
    prepare(args)
    ctx,fit,bags,episode=x.load(SOURCE)
    reliability(bags,fit,args.out)
    keys=x.tensor(c.load(SOURCE/'teacher25/keys.npz')['keys'])
    base_keys=keys
    fit['shift']=x.tensor(ctx['shifts']['fit'])
    ft=c.load(SOURCE/'truth/fit.npz');np.testing.assert_array_equal(ft['perts'],ctx['perts']['fit'])
    fit['global_truth']=x.tensor(ft['historical'].astype(np.float32))
    if any(arm.startswith('mean_') for arm in args.arms):
        refs=c.panel.read_json(args.out/'input_references.json')
        fixed=x.cloud_file(CALIBRATED,'shift_100.npz',refs['files'],'cloud_results.ref.json')
        c.write(args.out/'input_references.json',refs)
        calibrated=c.load(fixed);fit['calibrated_shift']=x.tensor(calibrated['fit'])
        gram=fit['decoder'].double().T@fit['decoder'].double()/fit['decoder'].shape[0]
        values,vectors=torch.linalg.eigh(gram)
        target=fit['memory'].double()@(vectors*values.clamp_min(0).sqrt()[None])
        target=target-target.mean(0)
        fit['gene_reconstruction']=(target/target.square().mean().sqrt().clamp_min(1e-8)).float()
    definitions=family_definitions()
    idx=torch.randperm(len(keys),device='cuda',generator=torch.Generator(device='cuda').manual_seed(x.SEEDS[0]+8701))[:128]
    probe=x.model_for(SOURCE,x.SEEDS[0]); hidden=episode.hide(idx,torch.Generator(device='cuda').manual_seed(77))
    a,ap,_,_=b.objective(probe,ctx,fit,keys,idx,episode,hidden,joint=True)
    z,zp,_,_=objective(probe,ctx,fit,keys,idx,episode,hidden,BASE)
    assert torch.equal(a,z) and list(ap)==list(zp)
    for k in ap:assert torch.equal(ap[k],zp[k]),k
    test=(fit['memory'][idx]@fit['decoder'].T+fit['shift'][idx]).detach()
    expected=c.panel.pearson_delta(test.cpu().numpy(),fit['global_truth'][idx].cpu().numpy())
    assert abs(float(row_pd(test,fit['global_truth'][idx]).mean())-expected)<1e-6
    del probe,a,ap,z,zp;gc.collect()
    teacher_ids=sorted({(ARMS[a]['teacher'],ARMS[a].get('teacher_seed',123460)) for a in args.arms if ARMS[a].get('teacher')})
    teachers={}
    for key in teacher_ids:
        if args.teacher_cache:
            refs=c.panel.read_json(args.out/'input_references.json')
            parent_refs=c.panel.read_json(args.teacher_cache/'input_references.json')['files']
            for path,sha in parent_refs.items():
                if path in refs['files']:assert refs['files'][path]==sha,(path,'teacher input mismatch')
            assert c.panel.read_json(args.teacher_cache/'runner_verification.json')['verified']
            name=teacher_name(*key);dst=args.out/name;dst.mkdir()
            for file in ('teacher.pt','keys.npz'):
                src=x.cloud_file(args.teacher_cache,name+'/'+file,refs['files'],'cloud_results.ref.json')
                shutil.copy2(src,dst/file)
                assert c.base.sha(dst/file)==c.base.sha(src)
            c.write(args.out/'input_references.json',refs)
            teachers[key]=x.tensor(c.load(dst/'keys.npz')['keys'])
            recipe.emit('TEACHER_REUSED',dict(mode=key[0],seed=key[1],source=str(args.teacher_cache)))
        else:teachers[key]=train_reliable_teacher(args,fit,bags,*key)
    rows=[]
    for arm in args.arms:
        cfg=ARMS[arm].copy()
        keys=teachers[(cfg['teacher'],cfg.get('teacher_seed',123460))] if cfg.get('teacher') else base_keys
        for seed in args.seeds:
            folder=args.out/arm/f's{seed}';folder.mkdir(parents=True,exist_ok=False)
            model=model_for(seed,cfg,fit);opt=b.optimizer(model,True)
            if cfg.get('response_balance_rate'):
                with torch.no_grad():
                    identity=ctx['student_features']['fit'][:64]
                    expected=x.BalancedIdentityMetricStudent.embed(model,keys[:64],identity)
                    assert torch.equal(model.embed(keys[:64],identity),expected),'Initial scorer drift'
            opt.param_groups[-1]['multiplier']=cfg['ratio_rate'];opt.param_groups[-1]['lr']=.001*cfg['ratio_rate']
            opt.param_groups[2]['multiplier']=cfg.get('temperature_rate',.1)
            opt.param_groups[2]['lr']=.001*opt.param_groups[2]['multiplier']
            opt.param_groups[1]['multiplier']=cfg.get('matrix_rate',.3)
            opt.param_groups[1]['lr']=.001*opt.param_groups[1]['multiplier']
            if cfg.get('value_calibration'):
                opt.add_param_group(dict(params=[p for p in (model.log_value_gain,model.value_exponent) if p.requires_grad],
                    lr=.01,multiplier=10.,weight_decay=0.))
            if cfg.get('response_balance_rate'):
                rate=cfg['response_balance_rate']
                opt.add_param_group(dict(params=[model.log_response_biology_ratio],lr=.001*rate,multiplier=rate,weight_decay=0.))
            order_gen=torch.Generator(device='cuda').manual_seed(seed+29)
            hide_gen=torch.Generator(device='cuda').manual_seed(seed+7441)
            named=[(n,p) for n,p in model.named_parameters() if p.requires_grad];groups=parameter_groups(named)
            if cfg.get('relational'):
                hidden=episode.hide(idx,torch.Generator(device='cuda').manual_seed(x.SEEDS[0]+8871))
                q=model.query(ctx['student_features']['fit'][idx],episode.build(idx,hidden))
                raw=1-F.cosine_similarity(q,keys[idx],dim=1).mean()
                kl=relational_loss(model,q,ctx['student_features']['fit'],keys,idx,hidden)
                params=[p for n,p in named if n.startswith('core.student.')]
                raw_grad=torch.autograd.grad(raw,params,retain_graph=True)
                kl_grad=torch.autograd.grad(kl,params,retain_graph=True)
                rn=b.direct.scalar_norm(raw_grad);kn=b.direct.scalar_norm(kl_grad)
                cfg['relational_scale']=rn/kn
                assert np.isfinite(cfg['relational_scale']) and 0<cfg['relational_scale']<1e4
                forbidden=torch.autograd.grad(kl,(model.matrix,model.log_temperature,model.log_family_interaction_ratio),allow_unused=True)
                assert forbidden==(None,None,None)
                c.write(folder/'relational_calibration.json',dict(FIT_only=True,raw_gradient_norm=rn,
                    relational_gradient_norm=kn,scale=cfg['relational_scale'],relative_initial_weight=cfg['relational'],
                    metric_temperature_balance_gradients_absent=True,teacher_temperature_multiplier=1.4))
            diags=[diagnostic(model,ctx,fit,keys,episode,idx,0,cfg)];history=[]
            for epoch in range(1,cfg['epochs']+1):
                lr=.001 if epoch<=8 else (.0003 if epoch<=16 else .0001)
                for group in opt.param_groups:group['lr']=lr*group['multiplier']
                model.train();order=torch.randperm(len(keys),device='cuda',generator=order_gen);sums={};norms=[]
                batch_size=cfg.get('batch_size',128)
                for step,start in enumerate(range(0,len(keys),batch_size)):
                    ix=order[start:start+batch_size];hidden=hide_for(episode,ix,hide_gen,cfg)
                    loss,parts,_,_=objective(model,ctx,fit,keys,ix,episode,hidden,cfg)
                    opt.zero_grad(set_to_none=True);loss.backward()
                    norms.append(float(torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)))
                    if step==0:before=[p.detach().clone() for _,p in named]
                    opt.step()
                    if step==0:updates=b.direct.group_stats([p.detach()-v for (_,p),v in zip(named,before)],named,groups)
                    for k,v in parts.items():sums[k]=sums.get(k,0.)+len(ix)*float(v.detach())
                history.append(dict(epoch=epoch,lr=lr,losses={k:v/len(keys) for k,v in sums.items()},max_gradient_norm=max(norms),first_step_updates=updates))
                if epoch in (1,8,16,24,32):
                    diags.append(diagnostic(model,ctx,fit,keys,episode,idx,epoch,cfg))
                    recipe.emit('EPOCH',dict(arm=arm,seed=seed,epoch=epoch,losses=history[-1]['losses']))
                c.write(folder/'history.json',history);c.write(folder/'diagnostics.json',diags)
            if arm=='baseline':
                reference=torch.load(SOURCE/'students'/f's{seed}'/'model.pt',map_location='cuda',weights_only=True)['state_dict']
                for k,v in model.state_dict().items():assert torch.equal(v,reference[k]),('baseline training drift',k)
            torch.save(dict(state_dict=stage.cpu(model.state_dict()),optimizer=stage.cpu(opt.state_dict()),seed=seed,epoch=cfg['epochs'],config=cfg),folder/'model.pt')
            predictions=recipe.predict(model,ctx,keys)
            for s in x.SPLITS:c.save(folder/f'{s}.npz',**predictions[s])
            row=dict(arm=arm,seed=seed,configuration=cfg,checkpoint_sha256=c.base.sha(folder/'model.pt'),
                teacher_keys_sha256=c.base.sha(keys_path(args.out,cfg)),
                prediction_sha256={s:c.base.sha(folder/f'{s}.npz') for s in x.SPLITS},**scores(folder,predictions,seed,definitions))
            if arm.startswith('mean_'):
                row['fixed_policy']=dict(response_gain=1.5,shift_ridge=100.,temperature_multiplier=1.,
                    **{s+'_PD':float(c.panel.pearson_delta(np.asarray(1.5*(predictions[s]['coefficients']@ctx['decoder'].T)+calibrated[s],np.float32),
                        c.load(SOURCE/'truth'/f'{s}.npz')['historical'])) for s in ('tune','hold')})
            c.write(folder/'result.json',row);rows.append(row);c.write(args.out/'results.json',rows)
            recipe.emit('RESULT',row)
            del model,opt,predictions;gc.collect();torch.cuda.empty_cache()


@torch.no_grad()
def calibrate(args):
    ctx,fit,_,_=x.load(SOURCE);keys=x.tensor(c.load(SOURCE/'teacher25/keys.npz')['keys'])
    folders=[args.out/r['arm']/f"s{r['seed']}" for r in c.panel.read_json(args.out/'results.json')]
    parent=stage.ROOT/'direct_mil_expanded_recovery/36563952561-1'
    folders += [parent/name/'s123460' for name in ('baseline','gene02_align1')]
    temperature_multipliers=(.5,.75,1.,1.25,1.5,2.)
    gains=(.5,.75,1.,1.25,1.5,2.,3.)
    rows=[];head_rows=[];policies=[]
    truths={s:x.tensor(c.load(SOURCE/'truth'/f'{s}.npz')['historical'].astype(np.float32)) for s in ('tune','hold')}
    shifts={s:x.tensor(ctx['shifts'][s]) for s in ('tune','hold')}
    decoder=x.tensor(ctx['decoder'])
    for folder in folders:
        ref=c.panel.read_json(folder/'result.json');assert c.base.sha(folder/'model.pt')==ref['checkpoint_sha256']
        keys=x.tensor(c.load(keys_path(args.out,ref['configuration']))['keys'])
        model=model_for(ref['seed'],ref['configuration'],fit)
        model.load_state_dict(torch.load(folder/'model.pt',map_location='cpu',weights_only=True)['state_dict']);model.eval()
        preds=recipe.predict(model,ctx,keys)
        for s in ('tune','hold'):np.testing.assert_array_equal(preds[s]['gene_delta'],c.load(folder/f'{s}.npz')['gene_delta'])
        bank=model.embed(keys,ctx['student_features']['fit'])
        similarities={s:model.embed(x.tensor(preds[s]['student_query']),ctx['student_features'][s])@bank.T for s in ('tune','hold')}
        base_temperature=float(model.log_temperature.exp())
        memory=model.value_bank(fit['memory']) if hasattr(model,'value_bank') else fit['memory']
        local=[]
        for mult in temperature_multipliers:
            effect={s:(sim/(base_temperature*mult)).softmax(1)@memory@decoder.T for s,sim in similarities.items()}
            for gain in gains:
                row=dict(arm=ref['arm'],seed=ref['seed'],source_folder=str(folder),temperature_multiplier=mult,response_gain=gain,
                    **{s+'_PD':float(row_pd(gain*effect[s]+shifts[s],truths[s]).mean()) for s in ('tune','hold')})
                local.append(row)
        best=max(local,key=lambda r:r['tune_PD']);policies.append(best);rows.extend(local)
        # Probe the already-trained reconstruction coordinates as an optional
        # readout. Its affine ridge .01 is fitted on FIT only, identical to VarPro.
        q=x.tensor(preds['fit']['student_query']).double();t=((fit['memory']-fit['mean'])/fit['std']).double()
        qm,tm=q.mean(0),t.mean(0);xx,yy=q-qm,t-tm
        w=torch.linalg.solve(xx.T@xx/len(xx)+.01*torch.eye(128,device='cuda',dtype=torch.float64),xx.T@yy/len(xx))
        linear={s:(((x.tensor(preds[s]['student_query']).double()-qm)@w+tm).float()*fit['std']+fit['mean'])@decoder.T for s in ('tune','hold')}
        effect={s:(sim/(base_temperature*best['temperature_multiplier'])).softmax(1)@memory@decoder.T for s,sim in similarities.items()}
        for alpha in (0.,.25,.5,1.):
            head_rows.append(dict(arm=ref['arm'],seed=ref['seed'],linear_fraction=alpha,
                **{s+'_PD':float(row_pd(best['response_gain']*((1-alpha)*effect[s]+alpha*linear[s])+shifts[s],truths[s]).mean()) for s in ('tune','hold')}))
        recipe.emit('CALIBRATION',dict(best_validation=best,linear_probe=[r for r in head_rows if r['arm']==ref['arm'] and r['seed']==ref['seed']]))
        del model;gc.collect();torch.cuda.empty_cache()
    c.write(args.out/'calibration_probe.json',dict(policies=policies,grid=rows,linear_readout_probe=head_rows,
        selection='Highest TUNE per checkpoint; HOLD reported, no HOLD optimization',
        numerical='GPU float32 diagnostic scores; any selected policy requires canonical NumPy evaluation and replay',
        production_change=False,linear_probe_is_not_a_trained_gate=True))


def verify(args):
    ctx,fit,_,_=x.load(SOURCE);keys=x.tensor(c.load(SOURCE/'teacher25/keys.npz')['keys'])
    refs=c.panel.read_json(args.out/'input_references.json')['files']
    for path,sha in refs.items():assert c.base.sha(Path(path))==sha,path
    rows=c.panel.read_json(args.out/'results.json')
    for teacher_folder in sorted(args.out.glob('teacher_*')):
        if not (teacher_folder/'teacher.pt').exists():continue
        _,tf,tb,_=x.load(SOURCE);teacher=recipe.FilmTeacher(tb)
        teacher.load_state_dict(torch.load(teacher_folder/'teacher.pt',map_location='cpu',weights_only=True)['state_dict']);teacher.eval()
        np.testing.assert_array_equal(recipe.teacher_bank(teacher,tf).cpu().numpy(),c.load(teacher_folder/'keys.npz')['keys'])
        del teacher,tf,tb;gc.collect();torch.cuda.empty_cache()
    for row in rows:
        folder=args.out/row['arm']/f"s{row['seed']}"
        assert c.base.sha(folder/'model.pt')==row['checkpoint_sha256']
        kp=keys_path(args.out,row['configuration']);assert c.base.sha(kp)==row['teacher_keys_sha256']
        keys=x.tensor(c.load(kp)['keys'])
        model=model_for(row['seed'],row['configuration'],fit)
        model.load_state_dict(torch.load(folder/'model.pt',map_location='cpu',weights_only=True)['state_dict'])
        predictions=recipe.predict(model,ctx,keys)
        for s in x.SPLITS:
            assert c.base.sha(folder/f'{s}.npz')==row['prediction_sha256'][s]
            saved=c.load(folder/f'{s}.npz')
            for k,v in saved.items():np.testing.assert_array_equal(predictions[s][k],v)
        del model;gc.collect();torch.cuda.empty_cache()
    aggregate={arm:{s:dict(mean=float(np.mean([r[s+'_PD'] for r in rows if r['arm']==arm])),
        values=[r[s+'_PD'] for r in rows if r['arm']==arm]) for s in ('tune','hold')} for arm in args.arms}
    teacher_conditions=sorted({(row['configuration'].get('teacher','original'),
        row['configuration'].get('teacher_seed',123460)) for row in rows})
    c.write(args.out/'summary.json',dict(aggregate=aggregate,rows=rows,
        teacher_fixed=len(teacher_conditions)==1,teacher_conditions=teacher_conditions,HOLD_is_untouched=False))
    c.write(args.out/'runner_verification.json',dict(verified=True,checkpoints_replayed=len(rows),prediction_max_error=0.,source_hashes_unchanged=True))
    recipe.emit('VERIFIED',aggregate)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('run','verify','calibrate'));p.add_argument('--out',type=Path,required=True)
    p.add_argument('--arms',nargs='+',choices=list(ARMS),default=list(ARMS))
    p.add_argument('--seeds',nargs='+',type=int,choices=x.SEEDS,default=[123460])
    p.add_argument('--teacher-cache',type=Path,help='Verified input-compatible teacher run; weights are copied and authenticated')
    args=p.parse_args()
    assert os.environ.get('GITHUB_ACTIONS')=='true' and socket.gethostname()=='mantra-rico-l4'
    assert torch.cuda.is_available() and 'L4' in torch.cuda.get_device_name(0)
    c.base.seed_all(x.SEEDS[0]);stage.d.PRESERVE_QUERY_CORE=True;torch.backends.mha.set_fastpath_enabled(False)
    globals()[args.phase](args)


if __name__=='__main__':main()
