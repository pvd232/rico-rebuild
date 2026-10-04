"""FIT-only signed loss derivatives and fixed checkpoint gain interventions."""
import argparse
import copy
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from diagnose_decoder_pressure import load_environment,load_model,coefficient_query,j,mechanisms,prepare,PreparedEpisodes
from rico.domain.archive.mechanism_channel_audit import decode_hidden

GAINS=(-1.,-.25,0.,.25,1.)


def pressure(head,co,activity,offset,target,weight,permutation):
    """Only virtual channel gains/target substitutions require gradients.

    Positive dL/dgain means descent decreases the channel gain. The derivative
    at all-off gives the preferred infinitesimal direction from zero. These
    scalars are diagnostic coordinates, not extra trained model parameters.
    """
    out={}
    for label,initial in [('full',1.),('off',0.)]:
        gain=activity.new_full((activity.shape[-1],),initial,requires_grad=True)
        pred=head(co,activity*gain)+offset
        loss=(weight*(1-j.r.row_pd(pred,target))).mean()
        grad=torch.autograd.grad(loss,gain)[0]
        out[label]=dict(loss=float(loss),dL_dgain=grad.detach().cpu().tolist())
    mix=activity.new_zeros((activity.shape[-1],),requires_grad=True)
    pred=head(co,activity+mix*(activity[:,permutation]-activity))+offset
    loss=(weight*(1-j.r.row_pd(pred,target))).mean()
    out['toward_shuffled_dL']=torch.autograd.grad(loss,mix)[0].detach().cpu().tolist()
    # Central differences at zero are more informative about sign than a norm.
    finite=[];eps=.01
    with torch.no_grad():
        for c in range(activity.shape[-1]):
            direction=torch.zeros_like(activity);direction[:,:,c]=activity[:,:,c]*eps
            lp=(weight*(1-j.r.row_pd(head(co,direction)+offset,target))).mean()
            lm=(weight*(1-j.r.row_pd(head(co,-direction)+offset,target))).mean()
            finite.append(float((lp-lm)/(2*eps)))
    out['off_finite_difference']=finite
    error=np.max(np.abs(np.array(finite)-np.array(out['off']['dL_dgain'])))
    out['finite_difference_max_error']=float(error)
    assert error<2e-5,error
    return out


def main():
    p=argparse.ArgumentParser()
    for k in ('run','graph-run','regulatory-assets','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
    env=load_environment(a,'training_probe.json');training,graph,ctx,fit,ep,keys,shift,truth,offsets=env
    model,cfg,saved=load_model(a,env,checkpoint_suffix='_probe');model.eval()
    for parameter in model.parameters():parameter.requires_grad_(False)
    head=model.shared_decoder;channels=model.activity.outputs;permutation=model.activity.null_output_permutation
    idx=torch.randperm(len(keys),device='cuda',generator=torch.Generator(device='cuda').manual_seed(142161))[:128]
    hidden=j.r.hide_for(ep,idx,torch.Generator(device='cuda').manual_seed(130901),cfg)
    prepared=PreparedEpisodes(ep,[(idx,hidden)])
    with torch.no_grad():activity=mechanisms(model,idx)
    result=dict(status='in_progress',execution={k:os.environ.get(k) for k in ('GITHUB_SHA','GITHUB_RUN_ID','GITHUB_RUN_ATTEMPT')},
        checkpoint_sha256=training['arms']['real']['checkpoint_sha256'],graph_sha256=training['graph_sha256'],channels=list(channels),gains=GAINS,
        protocol=dict(training_updates=0,derivatives='Fixed 128-query FIT monitor only; actual gene-loss reliability and gene_corr weighting; exact training wrapper supplies hidden/noisy coefficients',
            curves='All 1703 FIT, 82 TUNE, 272 HOLD; clean deployed readout; fixed gains -1,-.25,0,.25,1, each channel alone with correct or permuted targets',
            selection='No fitted gain or model selected; TUNE/HOLD descriptive only; HOLD development evidence',
            scope='Terminal inputs only; full AG backbone and upstream activity states fixed; no residual fitting',
            interpretation='Virtual gain derivatives identify local loss pressure, not actual Adam update directions. Other losses do not depend directly on terminal activity inputs.',
            normalization='Post-bound gains change strength/sign while holding target pattern and existing calibration fixed. This does not by itself isolate the raw normalization rule.'),
        config={k:cfg.get(k) for k in ('gene_corr','reliability','family_noise','alignment','noise_scope')},pressure={},curves={},parity={})
    for condition in ('clean_LOO','clean_hidden_train','noisy_hidden_train'):
        with torch.no_grad():
            if condition=='clean_LOO':
                model.eval();co,_=coefficient_query(model,ctx,ep,keys,idx)
            else:
                model.train();config=copy.deepcopy(cfg)
                if condition=='clean_hidden_train':config['family_noise']=0.
                torch.cuda.manual_seed(818277)
                _,_,_,weights=j.r.objective(model,ctx,fit,keys,idx,prepared,hidden,config)
                weights=weights.pow(1./j.a.POLICY['temperature_multiplier']);weights/=weights.sum(1,keepdim=True)
                co=weights@fit['memory']
            weight=j.r.weights_for(fit,cfg,idx) if cfg.get('reliability')=='all' else 1.
            # FP64 target stabilizes finite differences; values are the same FIT targets.
            target=fit['global_truth'][idx].double()
        result['pressure'][condition]=pressure(head,co,activity,shift['fit'][idx],target,cfg['gene_corr']*weight,permutation)
    model.eval()
    print('ACTIVITY_PRESSURE_PROGRESS '+json.dumps(dict(phase='FIT_derivatives',seconds=time.perf_counter()-start)),flush=True)
    arrays={};names=['full','off']+[f'{c}_{kind}_{gain:g}' for c in range(len(channels)) for kind in ('real','shuffled') for gain in GAINS]
    with torch.no_grad():
        for split in j.x.SPLITS:
            n=len(ctx['perts'][split]);genes=len(graph['output_genes']);scores=torch.empty((len(names),n),device='cuda',dtype=torch.float64)
            for ix in torch.arange(n,device='cuda').split(128):
                if split=='fit':co,_=coefficient_query(model,ctx,ep,keys,ix)
                else:
                    identity=ctx['student_features'][split][ix];desc=prepare(ep,ep.roots[split][ix]);query=model.query(identity,desc)
                    old=model.log_temperature.clone();model.log_temperature.add_(np.log(j.a.POLICY['temperature_multiplier']))
                    try:co,_=model.retrieve(query,identity,ctx['student_features']['fit'],keys,ctx['memory'])
                    finally:model.log_temperature.copy_(old)
                ac=mechanisms(model,ix+offsets[split])
                for local in torch.arange(len(ix),device='cuda').split(24):
                    rows=ix[local];target=truth[split][rows];offset=shift[split][rows]
                    nf=head.basis.shape[1]
                    base=F.linear(2*co[local,None,:]*head.basis[None]*head.factor_scale,head.input.weight[:,:nf])
                    values=ac[local]*head.activity_scale
                    full=base+F.linear(values,head.input.weight[:,nf:])
                    def score(h):
                        pred=decode_hidden(head,h)+offset
                        return j.r.row_pd(pred.reshape(-1,genes),target.expand(pred.shape).reshape(-1,genes)).reshape(pred.shape[:2])
                    scores[:2,rows]=score(torch.stack((full,base)))
                    alpha=values.new_tensor(GAINS)[:,None,None,None]
                    for c in range(len(channels)):
                        column=head.input.weight[:,nf+c]
                        for k,kind in enumerate(('real','shuffled')):
                            value=values[:,:,c,None] if kind=='real' else values[:,permutation,c,None]
                            h=base+alpha*(value*column)
                            begin=2+c*10+k*5
                            scores[begin:begin+5,rows]=score(h)
                del co,ac
            assert torch.isfinite(scores).all()
            ref=scores[:2,idx].mean(1) if split=='fit' else scores[:2].mean(1)
            expected=[training['arms']['real']['after'][split+'_PD'],training['arms']['real']['mechanism_disabled'][split+'_PD']]
            errors=[abs(float(v)-e) for v,e in zip(ref,expected)];assert max(errors)<3e-7,errors
            result['parity'][split]=errors
            values=scores.cpu().numpy();arrays[split]=values
            result['curves'][split]=dict(queries=n,full=float(values[0].mean()),off=float(values[1].mean()),channels={})
            for c,name in enumerate(channels):
                result['curves'][split]['channels'][name]={kind:[dict(gain=g,PD=float(values[2+c*10+k*5+i].mean()),
                    delta_off=float((values[2+c*10+k*5+i]-values[1]).mean())) for i,g in enumerate(GAINS)] for k,kind in enumerate(('real','shuffled'))}
            print('ACTIVITY_PRESSURE_PROGRESS '+json.dumps(dict(phase=split,seconds=time.perf_counter()-start)),flush=True)
    result.update(status='complete',seconds=time.perf_counter()-start,peak_cuda_bytes=torch.cuda.max_memory_allocated())
    (a.out/'activity_pressure.json').write_text(json.dumps(result,indent=2)+'\n')
    np.savez_compressed(a.out/'activity_pressure_scores.npz',interventions=np.array(names),**arrays)
    print('ACTIVITY_PRESSURE_RESULT '+json.dumps(result),flush=True)


if __name__=='__main__':main()
