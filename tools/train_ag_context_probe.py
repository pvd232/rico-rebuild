"""Capped joint tests of AG context and signed process activity, on CUDA."""
import argparse
import copy
import gc
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from diagnose_decoder_pressure import load_environment,coefficient_query
from diagnose_ag_context_route import load_warm
from preserve_mechanism_warmstart import source_optimizer,mechanism_hash
from check_shared_mechanism_decoder import j,rg,MechanismActivity,objective,evaluate
from probe_joint_process_activity import prepare,PreparedEpisodes,sha
from rico.domain.ag_context_route import configure_ag_route
from rico.domain.archive.shared_mechanism_decoder import SignedActivitySharedDecoder
from rico.domain.regulatory_gain_control import evidence_maps,project_spectral_ball_


def optimizer_for(model,cfg,states,backbone_rate):
    activity,decoder=model.activity,model.shared_decoder
    del model.activity,model.shared_decoder
    try:opt=j.optimizer(model,cfg)
    finally:model.activity,model.shared_decoder=activity,decoder
    context=[p for n,p in model.named_parameters() if n.endswith('.context_weight')]
    ids={id(p) for p in context}
    for group in opt.param_groups:
        group['params']=[p for p in group['params'] if p.requires_grad and id(p) not in ids]
        group['lr']=backbone_rate*group['multiplier']
    opt.add_param_group(dict(params=list(activity.parameters())+[p for n,p in decoder.named_parameters() if n!='activity_gain'],lr=.0001,multiplier=1.,weight_decay=0.))
    opt.add_param_group(dict(params=[decoder.activity_gain],lr=.01,multiplier=1.,weight_decay=0.))
    opt.add_param_group(dict(params=context,lr=.001,multiplier=1.,weight_decay=0.))
    for n,p in model.named_parameters():
        if p.requires_grad and n in states:opt.state[p]=copy.deepcopy(states[n])
    actual=[id(p) for g in opt.param_groups for p in g['params']]
    assert len(actual)==len(set(actual)) and set(actual)=={id(p) for p in model.parameters() if p.requires_grad}
    return opt


def norm_for(model,prefix,grad=False):
    items=[p.grad if grad else p for n,p in model.named_parameters() if n.startswith(prefix)]
    items=[v for v in items if v is not None]
    return float(sum(v.detach().square().sum() for v in items).sqrt()) if items else 0.


def main():
    p=argparse.ArgumentParser()
    for k in ('run','warm-run','graph-run','regulatory-assets','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--fresh',action='store_true');p.add_argument('--steps',type=int,default=3)
    p.add_argument('--backbone-rate',type=float,default=3e-5)
    p.add_argument('--arms',nargs='+',default=['baseline_control','activity_disabled','real','target_shuffled'])
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
    env=load_environment(a,'integration.json');training,graph,ctx,fit,ep,keys,shift,truth,offsets=env
    idx=torch.randperm(len(keys),device='cuda',generator=torch.Generator(device='cuda').manual_seed(142161))[:128]
    monitor=(idx,prepare(ep,ep.roots['fit'][idx]))
    if a.fresh:
        model,cfg=rg.model_for(123460,'regulatory',fit,ep,64,architecture='typed',distillation_weight=1.,initial_regulatory_share=.05,execution='resident')
        configure_ag_route(model.core,'context_modulation')
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(718181);torch.cuda.manual_seed(718181)
            model.activity=MechanismActivity(graph);model.activity.calibrate(idx)
            model.shared_decoder=SignedActivitySharedDecoder(ctx['decoder'],len(model.activity.outputs))
        model.eval()
        with torch.no_grad():
            coeff,_=coefficient_query(model,ctx,ep,keys,idx)
            model.shared_decoder.calibrate(coeff,model.activity(idx))
        states={};parent=None
    else:
        model,cfg,saved,receipt=load_warm(a,env)
        old_opt=source_optimizer(model,cfg,saved)
        states={n:copy.deepcopy(old_opt.state[p]) for n,p in model.named_parameters() if p in old_opt.state}
        del old_opt
        configure_ag_route(model.core,'context_modulation');parent=receipt['checkpoint_sha256']
    initial=copy.deepcopy(model.state_dict());initial_hash=j.state_hash(model.named_parameters())
    result=dict(status='in_progress',execution={k:os.environ.get(k) for k in ('GITHUB_SHA','GITHUB_RUN_ID')},
        experiment_role='fresh_predictor_integration' if a.fresh else 'diagnostic_joint_continuation',
        parent_checkpoint_sha256=parent,graph_sha256=training['graph_sha256'],
        protocol=dict(fresh_predictor_initialization=a.fresh,prior_predictor_weights_loaded=not a.fresh,
            upstream_inputs='Pinned FIT-derived teacher keys, Family64, response basis, donor bank and control shift; fixed AG assay and process graph assets reused',
            eligibility='Short integration only; full fresh matched training still required',
            AG_route='Coordinate-wise bounded context multiplier on established gene state; zero head gives identity; cap .1 per layer; region computation retained',
            loss='Unchanged full objective, with deployed shared-decoder gene-Pearson term; alignment weight 1',
            steps=a.steps,batch_size=32,backbone_rate=a.backbone_rate,activity_decoder_rate=.0001,signed_gain_rate=.01,context_rate=.001,
            all_intended_components_jointly_trainable=True,new_order_seed=223489,initial_parameters_sha256=initial_hash,
            controls='Same initial model including learned mechanism when warm; same FIT order, hiding and noise; baseline disables old AG context and activity, activity-disabled retains context, null permutes terminal activity targets'),arms={})
    def write():
        (a.out/'training.json').write_text(json.dumps(result,indent=2)+'\n')
    for label in a.arms:
        model.load_state_dict(initial,strict=True)
        model.core.active=[True]*8+[label!='baseline_control']*4
        model.activity.enabled=label in ('real','target_shuffled');model.activity.shuffled=label=='target_shuffled'
        opt=optimizer_for(model,cfg,states,a.backbone_rate)
        arm=result['arms'][label]={};arm['initial'],_=evaluate(model,ctx,keys,shift,truth,monitor,offsets)
        order=torch.randperm(len(keys),device='cuda',generator=torch.Generator(device='cuda').manual_seed(223489))[:32*a.steps]
        hiding=torch.Generator(device='cuda').manual_seed(230901);torch.cuda.manual_seed(343434)
        stream=hashlib.sha256(order.cpu().numpy().tobytes());arm['steps']=[]
        before={n:v.detach().clone() for n,v in model.named_parameters()}
        for step,batch in enumerate(order.split(32)):
            model.train();hidden=j.r.hide_for(ep,batch,hiding,cfg)
            prepared=PreparedEpisodes(ep,[(batch,hidden)]);stream.update(hidden.cpu().numpy().tobytes())
            loss,parts=objective(model,ctx,fit,keys,batch,prepared,hidden,cfg,shift)
            opt.zero_grad(set_to_none=True);loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            row=dict(step=step+1,losses={k:float(v.detach()) for k,v in parts.items()},gradient_norm=float(norm),
                graph_layer_gradient_norm=norm_for(model,'core.layers.',True),
                AG_encoder_gradient_norm=norm_for(model,'core.region_encoder.',True),
                occupancy_encoder_gradient_norm=norm_for(model,'core.occupancy_encoder.',True),
                activity_gradient_norm=norm_for(model,'activity.',True),signed_gain_gradient=model.shared_decoder.activity_gain.grad.detach().cpu().tolist() if model.shared_decoder.activity_gain.grad is not None else None)
            row['context_head_gradient_norms']=[float(l.context_weight.grad.norm()) if l.context_weight.grad is not None else 0. for l in model.core.layers]
            opt.step();model.core.constrain();project_spectral_ball_(evidence_maps(model.core),1.);model.shared_decoder.constrain()
            arm['steps'].append(row);del loss,parts
        arm['after'],arrays=evaluate(model,ctx,keys,shift,truth,monitor,offsets)
        arm['training_stream_sha256']=stream.hexdigest()
        arm['update_norms']={prefix:float(sum((v.detach()-before[n]).square().sum() for n,v in model.named_parameters() if n.startswith(prefix)).sqrt()) for prefix in ('core.','activity.','shared_decoder.')}
        arm['context_head_norms']=[float(l.context_weight.norm()) for l in model.core.layers]
        arm['decoder_geometry']=model.shared_decoder.geometry()
        if label=='real':
            assert arm['update_norms']['core.']>0 and arm['update_norms']['activity.']>0
            assert any(max(s['context_head_gradient_norms'])>0 for s in arm['steps'])
            model.activity.enabled=False;arm['activity_disabled'],off=evaluate(model,ctx,keys,shift,truth,monitor,offsets);model.activity.enabled=True
            arm['activity_prediction_RMS']={s:float((arrays[s]['prediction']-off[s]['prediction']).square().mean().sqrt()) for s in truth}
            model.core.active[8:]=[False]*4;arm['AG_context_disabled'],off=evaluate(model,ctx,keys,shift,truth,monitor,offsets);model.core.active[8:]=[True]*4
            arm['AG_context_prediction_RMS']={s:float((arrays[s]['prediction']-off[s]['prediction']).square().mean().sqrt()) for s in truth}
        path=a.out/(label+'.pt')
        torch.save(dict(state_dict=j.stage.cpu(model.state_dict()),optimizer=j.stage.cpu(opt.state_dict()),config=cfg,
            graph_sha256=training['graph_sha256'],ag_route='context_modulation',context_cap=.1,
            core_active=model.core.active,activity_enabled=model.activity.enabled,activity_shuffled=model.activity.shuffled,
            decoder_mode='signed_activity_unit_directions',fresh_predictor_initialization=a.fresh,steps=a.steps),path)
        arm['checkpoint_sha256']=sha(path)
        model.load_state_dict(torch.load(path,map_location='cuda',weights_only=True)['state_dict'],strict=True)
        replay,_=evaluate(model,ctx,keys,shift,truth,monitor,offsets)
        assert max(abs(replay[k]-arm['after'][k]) for k in replay)<3e-7
        arm['checkpoint_replay_verified']=True
        write();print('CONTEXT_ARM',label,json.dumps(arm),flush=True)
        del opt,before,arrays;gc.collect();torch.cuda.empty_cache()
    assert len({v['training_stream_sha256'] for v in result['arms'].values()})==1
    result.update(status='complete',seconds=time.perf_counter()-start,peak_cuda_bytes=torch.cuda.max_memory_allocated())
    write();print('AG_CONTEXT_TRAINING_RESULT '+json.dumps(result),flush=True)


if __name__=='__main__':main()
