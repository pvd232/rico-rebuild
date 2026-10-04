"""One joint update with population-averaged gradients for 13 shared gains."""
import argparse
import copy
import gc
import json
import os
from pathlib import Path
import time

import torch

from diagnose_decoder_pressure import load_environment,load_model
from train_ag_context_probe import optimizer_for
from check_shared_mechanism_decoder import j,objective,evaluate
from probe_joint_process_activity import prepare,PreparedEpisodes,sha
from rico.domain.regulatory_gain_control import evidence_maps,project_spectral_ball_


def main():
    p=argparse.ArgumentParser()
    for k in ('run','graph-run','regulatory-assets','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
    env=load_environment(a,'training.json');training,graph,ctx,fit,ep,keys,shift,truth,offsets=env
    model,cfg,saved=load_model(a,env,'real','')
    inherited=optimizer_for(model,cfg,{},3e-5);inherited.load_state_dict(saved['optimizer'])
    states={n:copy.deepcopy(inherited.state[p]) for n,p in model.named_parameters() if p in inherited.state};del inherited
    initial=copy.deepcopy(model.state_dict());gain=model.shared_decoder.activity_gain
    gradients={k:torch.zeros_like(gain) for k in ('real','shuffled')}
    order=torch.randperm(len(keys),device='cuda',generator=torch.Generator(device='cuda').manual_seed(424817))
    hiding=torch.Generator(device='cuda').manual_seed(427701);torch.cuda.manual_seed(454545);model.train()
    # Detached FIT forwards estimate the same deployed-readout gene loss under
    # the existing training noise and donor withholding. Only the 13 shared
    # gains need a population gradient; all other parameters still train jointly.
    for batch in order.split(64):
        with torch.no_grad():
            hidden=j.r.hide_for(ep,batch,hiding,cfg);prepared=PreparedEpisodes(ep,[(batch,hidden)])
            _,_,_,weights=j.r.objective(model,ctx,fit,keys,batch,prepared,hidden,cfg)
            weights=weights.pow(1./j.a.POLICY['temperature_multiplier']);weights/=weights.sum(1,keepdim=True)
            coeff=weights@fit['memory'];activity=model.activity(batch)
        for label,value in (('real',activity),('shuffled',activity[:,model.activity.null_output_permutation])):
            prediction=model.shared_decoder(coeff,value)+shift['fit'][batch]
            reliability=j.r.weights_for(fit,cfg,batch) if cfg.get('reliability')=='all' else 1.
            loss=cfg['gene_corr']*(reliability*(1-j.r.row_pd(prediction,truth['fit'][batch]))).mean()
            gradients[label]+=len(batch)*torch.autograd.grad(loss,gain)[0].detach()/len(keys)
            del prediction,loss
        del coeff,activity,weights,prepared
    result=dict(status='in_progress',execution={k:os.environ.get(k) for k in ('GITHUB_SHA','GITHUB_RUN_ID')},
        parent_checkpoint_sha256=training['arms']['real']['checkpoint_sha256'],graph_sha256=training['graph_sha256'],
        protocol=dict(role='Diagnostic continuation, one matched joint update per arm; not fresh training',
            gain_estimator='All 1703 FIT identities, same training family noise and random donor withholding, actual shared-readout gene objective. No TUNE/HOLD outcomes used.',
            gain_update='Full-FIT arms use one SGD direction of fixed L2 length .01 for the 13 gains, retaining relative gradient magnitudes. No inherited gain moments. Standard real keeps inherited minibatch Adam.',
            unchanged='Joint backbone/activity/directions/AG context optimization, inputs, loss weights, calibration and bounds. Other optimizer rates/moments retained.',
            controls='Common real-trained parent and batch, hiding/noise; activity-disabled, standard real, full-FIT real, full-FIT shuffled terminal targets. This is a continuation null, not an independent fresh null.',
            FIT_calibration_gradients={k:v.cpu().tolist() for k,v in gradients.items()},
            FIT_gradient_dot_current_gain={k:float(v@gain.detach()) for k,v in gradients.items()}),arms={})
    idx=torch.randperm(len(keys),device='cuda',generator=torch.Generator(device='cuda').manual_seed(142161))[:128]
    monitor=(idx,prepare(ep,ep.roots['fit'][idx]));batch=order[:32]
    for label in ('activity_disabled','standard_real','full_FIT_real','full_FIT_shuffled'):
        model.load_state_dict(initial,strict=True);model.core.active=[True]*12
        model.activity.enabled=label!='activity_disabled';model.activity.shuffled=label=='full_FIT_shuffled'
        opt=optimizer_for(model,cfg,states,3e-5);gain_opt=None
        if label.startswith('full_FIT'):
            for group in opt.param_groups:group['params']=[p for p in group['params'] if p is not gain]
            opt.state.pop(gain,None)
            gradient=gradients['shuffled' if model.activity.shuffled else 'real']
            gain_opt=torch.optim.SGD([gain],lr=.01/max(float(gradient.norm()),1e-12))
        covered=[id(p) for optimizer in (opt,gain_opt) if optimizer is not None for group in optimizer.param_groups for p in group['params']]
        assert len(covered)==len(set(covered)) and set(covered)=={id(p) for p in model.parameters() if p.requires_grad}
        arm=result['arms'][label]={};arm['initial'],_=evaluate(model,ctx,keys,shift,truth,monitor,offsets)
        model.train();torch.cuda.manual_seed(464646)
        hidden=j.r.hide_for(ep,batch,torch.Generator(device='cuda').manual_seed(438801),cfg)
        prepared=PreparedEpisodes(ep,[(batch,hidden)])
        before=gain.detach().clone();loss,parts=objective(model,ctx,fit,keys,batch,prepared,hidden,cfg,shift)
        opt.zero_grad(set_to_none=True)
        if gain_opt:gain_opt.zero_grad(set_to_none=True)
        loss.backward()
        if gain_opt:gain.grad=gradient.clone()
        arm['gradient_norm']=float(torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True))
        arm['losses']={k:float(v.detach()) for k,v in parts.items()}
        opt.step()
        if gain_opt:gain_opt.step()
        model.core.constrain();project_spectral_ball_(evidence_maps(model.core),1.);model.shared_decoder.constrain()
        arm['gain_displacement']=(gain.detach()-before).cpu().tolist()
        arm['after'],arrays=evaluate(model,ctx,keys,shift,truth,monitor,offsets)
        if label in ('standard_real','full_FIT_real'):
            model.activity.enabled=False;arm['activity_disabled'],off=evaluate(model,ctx,keys,shift,truth,monitor,offsets);model.activity.enabled=True
            arm['activity_prediction_RMS']={s:float((arrays[s]['prediction']-off[s]['prediction']).square().mean().sqrt()) for s in truth}
        path=a.out/(label+'.pt')
        torch.save(dict(state_dict=j.stage.cpu(model.state_dict()),optimizer=j.stage.cpu(opt.state_dict()),
            gain_optimizer=gain_opt.state_dict() if gain_opt else None,gain_optimizer_mode='full_FIT_normalized_SGD' if gain_opt else 'inherited_Adam',
            config=cfg,graph_sha256=training['graph_sha256'],ag_route='context_modulation',context_cap=.1,
            core_active=model.core.active,activity_enabled=model.activity.enabled,activity_shuffled=model.activity.shuffled,
            decoder_mode='signed_activity_unit_directions',fresh_predictor_initialization=False,steps=1),path)
        arm['checkpoint_sha256']=sha(path)
        model.load_state_dict(torch.load(path,map_location='cuda',weights_only=True)['state_dict'],strict=True)
        replay,_=evaluate(model,ctx,keys,shift,truth,monitor,offsets)
        assert max(abs(replay[k]-arm['after'][k]) for k in replay)<3e-7
        arm['checkpoint_replay_verified']=True
        (a.out/'training.json').write_text(json.dumps(result,indent=2)+'\n');print('FULL_FIT_GAIN_ARM',label,json.dumps(arm),flush=True)
        del opt,gain_opt,loss,parts,arrays;gc.collect();torch.cuda.empty_cache()
    result.update(status='complete',seconds=time.perf_counter()-start,peak_cuda_bytes=torch.cuda.max_memory_allocated())
    (a.out/'training.json').write_text(json.dumps(result,indent=2)+'\n')
    print('FULL_FIT_GAIN_RESULT '+json.dumps(result),flush=True)


if __name__=='__main__':main()
