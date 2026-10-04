"""Capped, checkpoint-continuation test of learned shared process programs."""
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
from check_shared_mechanism_decoder import j,rg,MechanismActivity,objective,evaluate,mechanisms
from probe_joint_process_activity import prepare,PreparedEpisodes,sha
from probe_process_information_gpu import rewire,pd
from train_fresh_unified import optimizers,constrain,BasisSum
from rico.domain.ag_context_route import configure_ag_route
from rico.domain.archive.shared_mechanism_decoder import SignedActivitySharedDecoder
from rico.domain.archive.shared_process_programs import ProcessPrograms, ProgramSharedDecoder, replace_optimizer_parameter

ARMS=('terminal_control','program_real','program_rewired','heterogeneous_baseline')
EXPECTED={'real':'8e8d375a8a543979e3fecb7b45d89707025539810e00c1cbc8e89d3cbc764339',
          'heterogeneous_baseline':'10cd7b264ecb303e9b5f9be5ef221320d87f929d2c4bde38f2fd6541c5d60dd4'}

@torch.no_grad()
def rewired_table(base,graph):
    nodes=base.seed_node_table.clone();receipt={}
    for role in range(7):
        for split in ('fit','tune','hold'):
            splitmask=torch.as_tensor(graph['splits']==split,device=nodes.device)
            q,slot=torch.where((base.seed_role_table==role)&(base.seed_value_table!=0)&splitmask[:,None])
            if not len(q):continue
            target=nodes[q,slot];unique=torch.unique(target);compact=torch.searchsorted(unique,target)
            assert torch.unique(q*len(unique)+compact).numel()==len(q),'Duplicate membership edge'
            qr,nr,record=rewire(q,compact,base.n_queries,len(unique),90171+113*role+1009*('fit','tune','hold').index(split))
            assert torch.equal(qr,q)
            nodes[q,slot]=unique[nr]
            receipt[f'{role}_{split}']=record
    receipt['semantics']='Role and split-specific degree-preserving edge swaps; query and process degrees, zero coverage and per-query seed weights exactly preserved. Weighted process totals need not match. Old terminal routes and AG are unchanged.'
    return nodes,receipt

@torch.no_grad()
def all_activities(program,rows):
    return torch.cat([program.activities(ix) for ix in rows.split(128)])

@torch.no_grad()
def response_basis(y,rank):
    y=y.float()
    values,left=torch.linalg.eigh(y@y.T)
    left=left[:,-rank:];values=values[-rank:].clamp_min(1e-10)
    return (y.T@left)/values.sqrt()[None]

@torch.no_grad()
def ridge(x,y):
    y=y.to(x.dtype)
    k=x@x.T
    chol=torch.linalg.cholesky(k+.01*len(x)*torch.eye(len(x),device=x.device))
    return torch.cholesky_solve(y,chol)

@torch.no_grad()
def capacity_check(graph,y,rows):
    y=y.float()
    # Untrained activity means the FIT validation identities have not influenced
    # the representation. The response basis is also fitted inside training.
    fresh=MechanismActivity(graph);fresh.execution='fused'
    p=ProcessPrograms(fresh,graph,1)
    x=all_activities(p,rows)
    order=torch.randperm(len(rows),device='cuda',generator=torch.Generator(device='cuda').manual_seed(829711))
    train,test=order[:int(.8*len(order))],order[int(.8*len(order)):]
    uncompressed=(x[test]@x[train].T)@ridge(x[train],y[train])
    basis=response_basis(y[train],128)
    ref=float(pd(uncompressed,y[test]).mean());scores={};chosen=128
    for rank in (16,64,128):
        v=basis[:,-rank:];pred=(uncompressed@v)@v.T
        err=float((pred-uncompressed).square().mean().sqrt()/uncompressed.square().mean().sqrt())
        score=float(pd(pred,y[test]).mean());scores[str(rank)]={'PD':score,'prediction_relative_RMS_error':err}
        if chosen==128 and ref-score<=.001 and err<=.1:chosen=rank;break
    result=dict(rank=chosen,uncompressed_PD=ref,candidates=scores,
        policy='Smallest of 16/64/128 with validation PD within .001 and prediction RMS error <=.1 of uncompressed grouped-state ridge; otherwise 128, with shortfall reported.',
        selection_passed=ref-scores[str(chosen)]['PD']<=.001 and scores[str(chosen)]['prediction_relative_RMS_error']<=.1,
        train=len(train),validation=len(test),process_states=len(p.process_nodes),shared_groups=len(p.pool_count),
        scope='Single fixed 80/20 identity split inside FIT; untrained activity, training-only response basis; no TUNE/HOLD selection. This is a capacity check, not comparison with the full heterograph.')
    del p,fresh,x
    return result

@torch.no_grad()
def fit_program(program,rows,y,basis):
    y=y.to(basis.dtype)
    x=all_activities(program,rows)
    u=x.T@ridge(x,y@basis)
    norm=torch.linalg.eigvalsh(u.T@u)[-1].clamp_min(1e-20).sqrt()
    program.U.copy_(u/norm);program.V.copy_(basis)
    raw=(x@program.U)@program.V.T
    rms=raw.square().mean(1).sqrt();active=rms>1e-12
    program.field_scale.copy_(rms[active].median().clamp_min(1e-12))
    return dict(FIT_direct_program_PD=float(pd(raw,y).mean()),FIT_nonzero=int(active.sum()),
        groups=program.U.shape[0],rank=program.U.shape[1],operator_norm_before_normalizing=float(norm),field_scale=float(program.field_scale),
        target='Direct FIT response, not backbone errors; supervised FIT initialization. No held-out outcomes or fitted intercept.',
        zero_rule='No seeded process activity gives zero added field; supported process groups share a low-rank expression basis.')

def load_arm(a,env,label,training):
    _,graph,ctx,fit,ep,*_=env
    source='heterogeneous_baseline' if label=='heterogeneous_baseline' else 'real'
    checkpoint=a.checkpoints/(source+'_latest.pt')
    assert sha(checkpoint)==EXPECTED[source]==training['arms'][source]['checkpoint_sha256']
    saved=torch.load(checkpoint,map_location='cuda',weights_only=True)
    model,cfg=rg.model_for(123460,'regulatory',fit,ep,64,architecture='typed',distillation_weight=1.,initial_regulatory_share=.05,execution='resident')
    configure_ag_route(model.core,'context_modulation',.1)
    model.activity=MechanismActivity(graph);model.activity.execution='fused'
    model.shared_decoder=BasisSum(ctx['decoder']) if source=='heterogeneous_baseline' else SignedActivitySharedDecoder(ctx['decoder'],len(model.activity.outputs))
    model.load_state_dict(saved['state_dict'],strict=True)
    model.core.active=saved['core_active'];model.activity.enabled=saved['activity_enabled'];model.activity.shuffled=False
    if source=='heterogeneous_baseline':
        model.activity.requires_grad_(False)
        for encoder in (model.core.region_encoder,model.core.occupancy_encoder,model.core.cis_encoder):encoder.requires_grad_(False)
        for layer in model.core.layers:
            for value in (layer.context_weight,layer.region_self_projection,layer.region_mix_logit):value.requires_grad_(False)
            for operator in list(layer.messages.values())[8:]:operator.requires_grad_(False)
    else:model.shared_decoder.execution='contracted'
    opt,gain_opt=optimizers(model,cfg,source)
    opt.load_state_dict(saved['optimizer'])
    if gain_opt is not None:gain_opt.load_state_dict(saved['gain_optimizer'])
    return model,cfg,opt,gain_opt,source

@torch.no_grad()
def calibrate_gain(model,coeff,activity):
    head=model.shared_decoder
    head.activity_gain[-1]=0;off=head(coeff,activity)
    target=.05
    lo,hi=0.,1.
    for _ in range(16):
        mid=(lo+hi)/2;head.activity_gain[-1]=mid
        rms=float((head(coeff,activity)-off).square().mean().sqrt()/head.response_rms)
        if rms<target:lo=mid
        else:hi=mid
    head.activity_gain[-1]=(lo+hi)/2
    head.constrain()
    current=float((head(coeff,activity)-off).square().mean().sqrt()/head.response_rms)
    assert .04<=current<=.06,f'New field is silent or too strong: {current}'
    return dict(target_relative_FIT_RMS=target,achieved_relative_FIT_RMS=current,gain=float(head.activity_gain[-1]))


def main():
    ap=argparse.ArgumentParser()
    for name in ('run','graph-run','regulatory-assets','checkpoints','out'):ap.add_argument('--'+name,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=6)
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True);started=time.perf_counter()
    env=load_environment(a,'integration.json');record,graph,ctx,fit,ep,keys,shift,truth,offsets=env
    training=json.loads((a.checkpoints/'fresh_training.json').read_text())
    rows=torch.arange(len(keys),device='cuda')
    idx=torch.randperm(len(keys),device='cuda',generator=torch.Generator(device='cuda').manual_seed(142161))[:128]
    monitor=(idx,prepare(ep,ep.roots['fit'][idx]))
    result=dict(status='running',revision=os.environ['GITHUB_SHA'],run_id=os.environ['GITHUB_RUN_ID'],
        parent_checkpoints=EXPECTED,graph_sha256=record['graph_sha256'],AG_sha256=sha(a.regulatory_assets/'regulatory_features.npz'),
        protocol=dict(steps=a.steps,batch=128,full_FIT_reconstruction_each_step=True,teacher_alignment=1.,
            scope='Short diagnostic continuation from verified fresh-training epoch16 checkpoints; not a from-input rebuild or completed accuracy training.',
            architecture='Existing trainable AG context, activity and 13 terminal channels retained; grouped process activities now also reach every output gene through jointly learned U,V and the same shared nonlinear decoder.',
            null='Rewire only the new program membership seeds by role and split; train its U,V from FIT identically; old mechanism and AG remain correct in both arms.',
            optimizer='Inherited Adam moments retained and padded for new decoder columns; new U,V AdamW .001; old parameters continue .0003, old/new gain vector one mean-gradient Adam update after six minibatches at .015.',
            scale='New program calibrated to 5% FIT reference RMS, own <=25% per-query bound; old terminal budget retained separately. Combined upper bound <=50%, not a residual-error fit.',
            endpoints='Fixed updates; TUNE/HOLD reported, neither selects rank, scale, stopping or checkpoints. HOLD is development evidence.',
            AG='AG region encoders and occupancy/cis context remain jointly trainable. Mechanism also retains compiled AG terminal edges; no new dynamic AG conditioning in this isolated test.'),arms={})
    def write():
        (a.out/'program_probe.json').write_text(json.dumps(result,indent=2)+'\n')
    result['capacity']=capacity_check(graph,truth['fit'],rows)
    basis=response_basis(truth['fit'],result['capacity']['rank'])
    write();print('CAPACITY',json.dumps(result['capacity']),flush=True)
    arrays_out={};scores_gpu={};null_table=None
    for label in ARMS:
        tick=time.perf_counter();model,cfg,opt,gain_opt,source=load_arm(a,env,label,training)
        arm=result['arms'][label]={};cache={}
        arm['parent_replay'],_=evaluate(model,ctx,keys,shift,truth,monitor,offsets,cache=cache)
        expected=training['arms'][source]['history'][-1]['scores']
        assert max(abs(arm['parent_replay'][s]-expected[s]) for s in expected)<4e-7
        arm['parent_replay_verified']=True
        is_program=label.startswith('program_')
        if is_program:
            if null_table is None:null_table,result['rewiring']=rewired_table(model.activity,graph)
            old=model.shared_decoder;new=ProgramSharedDecoder.expand(old)
            for name,p in old.named_parameters():
                replacement=dict(new.named_parameters())[name]
                replace_optimizer_parameter(gain_opt if name=='activity_gain' else opt,p,replacement)
            model.shared_decoder=new
            model.activity=ProcessPrograms(model.activity,graph,result['capacity']['rank'],null_table if label=='program_rewired' else None)
            opt.add_param_group(dict(params=[model.activity.U,model.activity.V],lr=.001,multiplier=1.,weight_decay=0.,role='program'))
            arm['FIT_initialization']=fit_program(model.activity,rows,truth['fit'],basis)
            model.activity.program_enabled=False
            offscore,_=evaluate(model,ctx,keys,shift,truth,monitor,offsets,cache=cache)
            assert max(abs(offscore[s]-arm['parent_replay'][s]) for s in offscore)<4e-7
            arm['expanded_program_off_parity']=True;model.activity.program_enabled=True
            with torch.no_grad():
                activity=mechanisms(model,idx);coeff=cache['fit']
                arm['calibration']=calibrate_gain(model,coeff,activity)
            del activity,coeff,old
        arm['initial'],_=evaluate(model,ctx,keys,shift,truth,monitor,offsets,cache=cache)
        before={n:p.detach().clone() for n,p in model.named_parameters() if n.startswith(('activity.U','activity.V')) or n.endswith('.context_weight')}
        ids=[id(p) for optimizer in (opt,gain_opt) if optimizer is not None for group in optimizer.param_groups for p in group['params']]
        assert len(ids)==len(set(ids)) and set(ids)=={id(p) for p in model.parameters() if p.requires_grad}
        assert all(p.is_cuda for p in model.parameters()) and all(b.is_cuda for b in model.activity.buffers())
        for group in opt.param_groups:group['lr']=(.001 if group.get('role')=='program' else .0003)*group.get('multiplier',1.)
        if gain_opt is not None:gain_opt.param_groups[0]['lr']=.015
        order=torch.randperm(len(keys),device='cuda',generator=torch.Generator(device='cuda').manual_seed(123507))[:128*a.steps]
        hiding=torch.Generator(device='cuda').manual_seed(130918);torch.cuda.manual_seed(343451)
        streams=[];norms=[];losses=[];gain_sum=torch.zeros_like(model.shared_decoder.activity_gain) if gain_opt else None
        model.train();train_started=time.perf_counter()
        for step,batch in enumerate(order.split(128)):
            hidden=j.r.hide_for(ep,batch,hiding,cfg);streams.append((batch,hidden));prepared=PreparedEpisodes(ep,[(batch,hidden)])
            with model.core.reuse_evidence():total,parts=objective(model,ctx,fit,keys,batch,prepared,hidden,cfg,shift)
            if step==0 and is_program:
                parameters=[model.activity.U,model.activity.V,model.shared_decoder.activity_gain]
                grad=torch.autograd.grad(parts['gene_correlation'],parameters,retain_graph=True)
                arm['prediction_loss_gradients']=dict(U=float(grad[0].norm()),V=float(grad[1].norm()),program_gain=float(grad[2][-1]),
                    gain_descent_direction='increase' if grad[2][-1]<0 else 'decrease')
                assert min(arm['prediction_loss_gradients'][s] for s in ('U','V'))>0
            opt.zero_grad(set_to_none=True)
            if gain_opt:gain_opt.zero_grad(set_to_none=True)
            total.backward()
            if gain_opt:gain_sum.add_(model.shared_decoder.activity_gain.grad.detach(),alpha=len(batch))
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=False)
            torch._assert_async(torch.isfinite(norm),'Nonfinite gradient')
            norms.append(norm.detach());losses.append(torch.stack([total.detach(),parts['gene_correlation'].detach()]))
            opt.step();constrain(model,source)
            if is_program:model.activity.constrain()
            del total,parts,prepared
        if gain_opt:
            model.shared_decoder.activity_gain.grad=gain_sum/len(order);gain_opt.step();constrain(model,source)
        torch.cuda.synchronize()
        arm['training_seconds']=time.perf_counter()-train_started
        norm=torch.stack(norms);arm['max_gradient_norm']=float(norm.max());arm['clipped_steps']=int((norm>5).sum())
        arm['loss_curve']=torch.stack(losses).cpu().tolist()
        stream=hashlib.sha256()
        for batch,hidden in streams:stream.update(batch.cpu().numpy().tobytes());stream.update(hidden.cpu().numpy().tobytes())
        arm['stream_sha256']=stream.hexdigest();cache={}
        arm['after'],after=evaluate(model,ctx,keys,shift,truth,monitor,offsets,cache=cache)
        if is_program:
            model.activity.program_enabled=False
            arm['program_disabled'],off=evaluate(model,ctx,keys,shift,truth,monitor,offsets,cache=cache)
            model.activity.program_enabled=True
            arm['program_RMS_in_FIT_reference_units']={s:float((after[s]['prediction']-off[s]['prediction']).square().mean().sqrt()/model.shared_decoder.response_rms) for s in truth}
            arm['max_per_query_program_RMS']={s:float((after[s]['prediction']-off[s]['prediction']).square().mean(1).sqrt().max()/model.shared_decoder.response_rms) for s in truth}
            assert max(arm['max_per_query_program_RMS'].values())<=.2501
            del off
        arm['parameter_update_norms']={n:float((p-before[n]).norm()) for n,p in model.named_parameters() if n in before}
        if is_program:assert arm['parameter_update_norms']['activity.U']>0 and arm['parameter_update_norms']['activity.V']>0
        if source!='heterogeneous_baseline':arm['geometry']=model.shared_decoder.geometry()
        path=a.out/(label+'.pt')
        torch.save(dict(state_dict=j.stage.cpu(model.state_dict()),optimizer=j.stage.cpu(opt.state_dict()),
            gain_optimizer=j.stage.cpu(gain_opt.state_dict()) if gain_opt else None,config=cfg,rank=result['capacity']['rank'],
            arm=label,parent_sha256=EXPECTED[source],graph_sha256=record['graph_sha256'],code_revision=os.environ['GITHUB_SHA'],
            initialization_scope='checkpoint continuation plus FIT-supervised program initialization',steps=a.steps),path)
        arm['checkpoint_sha256']=sha(path)
        model.load_state_dict(torch.load(path,map_location='cuda',weights_only=True)['state_dict'],strict=True)
        replay,_=evaluate(model,ctx,keys,shift,truth,monitor,offsets,cache=cache)
        assert max(abs(replay[s]-arm['after'][s]) for s in replay)<3e-7
        arm['checkpoint_replay_verified']=True
        for split in truth:
            scores_gpu[label+'_'+split]=after[split]['pd'].detach().clone()
            arrays_out[label+'_'+split]=after[split]['pd'].cpu().numpy()
        arm['seconds']=time.perf_counter()-tick
        write();print('PROGRAM_ARM',label,json.dumps(arm),flush=True)
        del model,opt,gain_opt,cache,after,before,streams
        gc.collect();torch.cuda.empty_cache()
    assert len({arm['stream_sha256'] for arm in result['arms'].values()})==1
    result['paired_differences']={}
    for control in ('terminal_control','program_rewired','heterogeneous_baseline'):
        result['paired_differences'][control]={}
        for split in ('tune','hold'):
            d=scores_gpu['program_real_'+split]-scores_gpu[control+'_'+split]
            ix=torch.randint(len(d),(2000,len(d)),device='cuda',generator=torch.Generator(device='cuda').manual_seed(889101))
            ci=torch.quantile(d[ix].mean(1),d.new_tensor([.025,.975]))
            result['paired_differences'][control][split]=dict(mean=float(d.mean()),conditional_identity_bootstrap_CI95=ci.cpu().tolist())
    result.update(status='complete',seconds=time.perf_counter()-started,peak_cuda_bytes=torch.cuda.max_memory_allocated(),
        interpretation='Fixed short diagnostic; initialization already learns from all FIT. The sampled FIT score is in-sample for program initialization. Paired intervals are conditional on one seed and checkpoint, not across-training uncertainty.')
    np.savez_compressed(a.out/'program_scores.npz',**arrays_out);write()
    print('PROGRAM_RESULT',json.dumps(result),flush=True)

if __name__=='__main__':main()
