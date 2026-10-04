"""Retain novel PPI geometry in one orthogonalized identity; learn ridge weights on FIT LOO."""
from __future__ import annotations
import argparse,math,os
from pathlib import Path
import numpy as np
import torch
from rico.experiments.archive import direct_mil_ppi_dedup as d
c,s=d.c,d.s
MODES=('physical_loo64','physical_residual176_025','physical_residual176_050')
NAMES=('gene_family','physical_ppi112','corum')
ORIGINAL_PENALTIES={n:d.PENALTIES[n]*100000. for n in NAMES}
ORIGINAL_BUILD=d.build_identities


def loo_fit(out,parts,frame,coeff):
    widths={n:parts[n].shape[1] for n in NAMES};raw=np.concatenate([parts[n] for n in NAMES],1)
    xf,_=c.base._clean_standardize(raw[:d.NF],raw[d.NF:],widths)
    x=torch.as_tensor(xf[:,:-1],device='cuda',dtype=torch.float64);x=x-x.mean(0,keepdim=True);kernels=[];start=0
    for n,w in widths.items():
        z=x[:,start:start+w];kernels.append(z@z.T);start+=w
    kernels=torch.stack(kernels);del x
    target=np.asarray(((coeff-frame['rebuilt_target_mean'])@frame['rebuilt_target_basis'])/frame['rebuilt_target_scale'],np.float32)
    y=torch.as_tensor(target,device='cuda',dtype=torch.float64);yc=y-y.mean(0,keepdim=True);ystd=yc.std(0,unbiased=False).clamp_min(1e-6)
    logs=torch.nn.Parameter(torch.tensor([math.log(ORIGINAL_PENALTIES[n]) for n in NAMES],device='cuda',dtype=torch.float64));opt=torch.optim.Adam([logs],lr=.10)
    eye=torch.eye(d.NF,device='cuda',dtype=torch.float64);best=None;history=[]
    def forward():
        k=(kernels/logs.exp()[:,None,None]).sum(0);k=.5*(k+k.T)
        inverse=torch.cholesky_inverse(torch.linalg.cholesky(k+eye));dual=inverse@yc
        denom=(inverse.diagonal()-1/d.NF).clamp_min(1e-8)
        errors=dual/denom[:,None]
        return (errors/ystd).square().mean(),k,y-errors
    for step in range(81):
        loss,k,pred=forward();assert torch.isfinite(loss)
        row={'step':step,'FIT_LOO_normalized_MSE':float(loss),'penalties':dict(zip(NAMES,logs.exp().detach().cpu().tolist()))};history.append(row)
        if best is None or row['FIT_LOO_normalized_MSE']<best['loss']:best={'loss':row['FIT_LOO_normalized_MSE'],'step':step,'logs':logs.detach().clone()}
        if step%20==0:print('DEDUP_FIT_LOO',row,flush=True)
        if step==80:break
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_([logs],10.);opt.step()
        with torch.no_grad():logs.clamp_(math.log(100.),math.log(1e7))
    with torch.no_grad():logs.copy_(best['logs']);loss,k,pred=forward()
    checks=[]
    # Independent direct leave-one-row solves verify the PRESS identity,
    # including its unpenalized intercept, on actual FIT source matrices.
    for i in (0,713,1426):
        keep=torch.arange(d.NF,device='cuda')!=i;kf=k[keep][:,keep];km=kf.mean(0);grand=kf.mean();centered=kf-km[None,:]-km[:,None]+grand
        cross=k[i,keep];cross=cross-cross.mean()-km+grand;yo=y[keep];ym=yo.mean(0)
        direct=ym+cross@torch.cholesky_solve(yo-ym,torch.linalg.cholesky(centered+eye[:d.NF-1,:d.NF-1]))
        error=float((direct-pred[i]).abs().max());assert error<1e-7,error;checks.append({'FIT_row':i,'direct_LOO_max_abs_error':error})
    report={'source_order':NAMES,'penalties':dict(zip(NAMES,logs.exp().detach().cpu().tolist())),'selected_FIT_LOO_step':best['step'],'FIT_LOO_normalized_MSE':float(loss),'history':history,'direct_deletion_checks':checks,
        'FIT_only':True,'TUNE_or_HOLD_targets_used':False,'parameter_count':3,'selection':'Minimum FIT leave-one-perturbation-out response64 prediction error.',
        'scope':'Exact fixed-design ridge LOO; source scaling and response SVD frame remain fitted on all FIT. No held-out split responses enter any fitted quantity.'}
    c.write(out/'fit_loo_fusion.json',report);return report['penalties']


def fit_identity(parts,frame,coeff,penalties):
    saved=dict(d.PENALTIES)
    try:
        for n,p in penalties.items():d.PENALTIES[n]=p/100000.
        return d.ridge_identity(parts,frame,coeff,NAMES)
    finally:d.PENALTIES.clear();d.PENALTIES.update(saved)


def residual_identity(family,parts,scale):
    f=np.concatenate([family[v] for v in d.SPLITS]).astype(np.float64);p=parts['physical_ppi112'].astype(np.float64)
    x=np.concatenate([f,np.ones((len(f),1),np.float64)],1)
    beta,_,rank,_=np.linalg.lstsq(x[:d.NF],p[:d.NF],rcond=1e-10);assert rank==65
    residual=p-x@beta
    cross=(f[:d.NF]-f[:d.NF].mean(0)).T@residual[:d.NF]/d.NF
    orthogonality=float(np.abs(cross).max());assert orthogonality<1e-8
    rms=float(np.sqrt(np.mean(residual[:d.NF]**2)));assert rms>1e-6
    r=(scale*residual/rms).astype(np.float32);joined=np.concatenate([f.astype(np.float32),r],1)
    ident=dict(zip(d.SPLITS,(joined[:d.NF],joined[d.NF:d.NF+d.NT],joined[d.NF+d.NT:])))
    return ident,{'FIT_PPI_projection_beta':beta,'residual_RMS':rms,'FIT_cross_covariance_max':orthogonality,'residual_scale':scale,'FIT_remaining_PPI_energy_fraction':float(np.sum(residual[:d.NF]**2)/np.sum((p[:d.NF]-p[:d.NF].mean(0))**2))}


def build_identities(out,write=True):
    parts,frame=d.primitive_blocks(out);coeff=c.load(out/'parent/fixed/response_targets.npz')['rebuilt_fit']
    if write:penalties=loo_fit(out,parts,frame,coeff)
    else:penalties=c.panel.read_json(out/'fit_loo_fusion.json')['penalties']
    ordinary,base_cfg=fit_identity(parts,frame,coeff,ORIGINAL_PENALTIES);learned,learned_cfg=fit_identity(parts,frame,coeff,penalties)
    identities={'physical_loo64':learned};metas={};residuals={}
    for mode,scale in zip(MODES[1:],(.25,.5)):identities[mode],residuals[mode]=residual_identity(ordinary,parts,scale)
    for mode,ident in identities.items():
        residual=residuals.get(mode);meta={'mode':mode,'source_blocks':NAMES,'width':ident['fit'].shape[1],'PPI_deduplicated':True,
            'PPI_entry_points':['physical_ppi112'],'mixed_PPI_Joung_removed':True,'PPI_outside_common_identity':False,'same_identity_all_three_heads':True,
            'source_array_sha256':{n:s.array_sha(parts[n]) for n in NAMES},'array_sha256':{v:s.array_sha(ident[v]) for v in d.SPLITS},
            'ridge':learned_cfg if mode=='physical_loo64' else base_cfg,
            'common_encoder':'One physical-PPI source enters the joint encoder once. Its response-predictive component is retained in Family64; only the orthogonal FIT residual occupies the other112 coordinates. No original PPI append is passed separately to any model.' if residual else 'Three source ridge penalties learned by FIT-only fixed-design LOO.',
            'residual':None if residual is None else {k:v for k,v in residual.items() if k!='FIT_PPI_projection_beta'},'teacher_input_expansion':'Preserve original random64-query weights and every cell-tower tensor; appended query weights start at zero and are trainable.'}
        metas[mode]=meta
        if write:
            folder=out/'identities'/mode;folder.mkdir(parents=True);c.save(folder/'identity.npz',**{'identity_'+v:ident[v] for v in d.SPLITS},**{'perts_'+v:c.load(out/'shared_identity.npz')['perts_'+v] for v in d.SPLITS});c.write(folder/'metadata.json',meta)
            if residual:c.save(folder/'residual_transform.npz',**residual)
    if write:
        c.write(out/'source_registry.json',{'variants':metas,'primitive_provenance':c.panel.read_json(out/'family_build_original.json'),'scope':'Direct-MIL biological identity; controls and response preprocessing remain fixed.','physical_PPI_source_count_per_identity':1,'old_biological_model_predictions_used_as_targets':False})
        c.write(out/'family_builder_replay.json',{'source_inputs_reused':True,'fresh_fit_fusion':True,'exact_fresh_process_identity_replay_required':True})
    return identities


def prepare(args):
    d.prepare(args);protocol=c.panel.read_json(args.out/'protocol.json')
    protocol.update(first_dedup_run='36367284609',first_dedup_viper_revision='f2d321fc9f5a8fedcf51cdcd090817b267f18fcd1defb9c1c935b765cc7ce264',
        new_probes=['FIT-only leave-one-perturbation-out fusion weight learning','Fixed ridge predictive64 plus FIT-orthogonal PPI residual112, scales0.25/0.50'],
        initialization='Original seeded student blueprint. Teacher176 preserves original random query first64 and all non-query initial parameters; only added112 columns initialize to zero and learn freely.',
        orthogonality_scope='FIT inner product after removing intercept; OOS follows the identical fitted linear transformation. Not a claim of statistical independence or guaranteed OOS orthogonality.',
        no_legacy_output_distillation=True)
    c.write(args.out/'protocol.json',protocol)


def verify(args):
    d.verify(args);r=c.panel.read_json(args.out/'runner_verification.json');r['scope']='Pinned primitive sources -> saved FIT-LOO penalties / fresh orthogonal decomposition -> every common identity, teacher FIT keys and all9 student predictions, exact replay.'
    extra={}
    for mode in MODES[1:]:
        ck=torch.load(args.out/'teachers'/mode/'teacher.pt',map_location='cpu',weights_only=False)['state_dict'];extra[mode]=float(ck['identity_query.0.weight'][:,64:].norm())
    r['learned_teacher_extra_query_weight_norm']=extra;c.write(args.out/'runner_verification.json',r)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','train','evaluate','verify'));p.add_argument('--out',type=Path,required=True);args=p.parse_args();c.base.seed_all(d.SEED)
    d.VARIANTS=MODES;d.build_identities=build_identities;d.PRESERVE_QUERY_CORE=True
    {'prepare':prepare,'train':d.train,'evaluate':d.evaluate,'verify':verify}[args.phase](args)
if __name__=='__main__':main()
