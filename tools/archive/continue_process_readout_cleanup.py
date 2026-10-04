"""Matched six-update continuation with the legacy terminal readout disabled."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from probe_shared_process_programs import load_environment,load_arm,evaluate,prepare,sha,ProgramSharedDecoder,ProcessPrograms
from rico.domain.archive.shared_process_programs import replace_optimizer_parameter
from check_shared_mechanism_decoder import objective,j
from probe_joint_process_activity import PreparedEpisodes
from train_fresh_unified import constrain

def main():
    ap=argparse.ArgumentParser()
    for name in ('run','graph-run','regulatory-assets','checkpoints','completed-run','out'):ap.add_argument('--'+name,type=Path,required=True)
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True);started=time.perf_counter()
    env=load_environment(a,'integration.json');record,graph,ctx,fit,ep,keys,shift,truth,offsets=env
    parent=json.loads((a.completed_run/'program_probe.json').read_text());training=json.loads((a.checkpoints/'fresh_training.json').read_text())
    path=a.completed_run/'program_real.pt';assert sha(path)==parent['arms']['program_real']['checkpoint_sha256']
    saved=torch.load(path,map_location='cuda',weights_only=True)
    idx=torch.randperm(len(keys),device='cuda',generator=torch.Generator(device='cuda').manual_seed(142161))[:128]
    monitor=(idx,prepare(ep,ep.roots['fit'][idx]))
    result=dict(status='running',revision=os.environ['GITHUB_SHA'],run_id=os.environ['GITHUB_RUN_ID'],parent_sha256=sha(path),
        protocol=dict(steps=6,batch_size=128,loss='Same complete objective, deployed gene readout, full FIT reconstruction each step; teacher alignment 1.',
            intervention='Disable the original 13 terminal channels and their separate intervention-seeded propagation pass. Keep membership-seeded propagated programs, AG context, heterogeneous backbone, and all shared decoder parameters.',
            scope='Diagnostic continuation from the successful program checkpoint with inherited Adam history; same data/RNG/update budget. The old channel slots remain for checkpoint compatibility; this is a route-disable experiment before structural pruning.',
            execution='Separate activity passes retained: batching was numerically equivalent but slower in the measured branch benchmark.',
            selection='Fixed endpoint; no gain/rank sweep or TUNE/HOLD-selected checkpoint. HOLD remains development evidence.'),arms={})
    def write():
        (a.out/'continuation.json').write_text(json.dumps(result,indent=2)+'\n')
    scores={};arrays={}
    for label in ('reference','terminals_disabled'):
        model,cfg,opt,gain_opt,_=load_arm(a,env,'program_real',training)
        old=model.shared_decoder;new=ProgramSharedDecoder.expand(old)
        for name,p in old.named_parameters():replace_optimizer_parameter(gain_opt if name=='activity_gain' else opt,p,dict(new.named_parameters())[name])
        model.shared_decoder=new;model.activity=ProcessPrograms(model.activity,graph,parent['capacity']['rank'])
        opt.add_param_group(dict(params=[model.activity.U,model.activity.V],lr=.001,multiplier=1.,weight_decay=0.,role='program'))
        model.load_state_dict(saved['state_dict'],strict=True);opt.load_state_dict(saved['optimizer']);gain_opt.load_state_dict(saved['gain_optimizer'])
        model.activity.base.enabled=label=='reference'
        arm=result['arms'][label]={};arm['initial'],_=evaluate(model,ctx,keys,shift,truth,monitor,offsets)
        if label=='reference':assert max(abs(arm['initial'][k]-parent['arms']['program_real']['after'][k]) for k in arm['initial'])<3e-7
        for group in opt.param_groups:group['lr']=(.001 if group.get('role')=='program' else .0003)*group.get('multiplier',1.)
        gain_opt.param_groups[0]['lr']=.015
        order=torch.randperm(len(keys),device='cuda',generator=torch.Generator(device='cuda').manual_seed(123508))[:768]
        hiding=torch.Generator(device='cuda').manual_seed(130919);torch.cuda.manual_seed(343452)
        stream=[];losses=[];norms=[];gain_sum=torch.zeros_like(model.shared_decoder.activity_gain)
        updates={n:p.detach().clone() for n,p in model.named_parameters() if n in ('activity.U','activity.V','activity.base.output_logits') or n.endswith('.context_weight')}
        model.train();torch.cuda.reset_peak_memory_stats();tick=time.perf_counter()
        for batch in order.split(128):
            hidden=j.r.hide_for(ep,batch,hiding,cfg);stream.append((batch,hidden));prepared=PreparedEpisodes(ep,[(batch,hidden)])
            with model.core.reuse_evidence():total,parts=objective(model,ctx,fit,keys,batch,prepared,hidden,cfg,shift)
            opt.zero_grad(set_to_none=True);gain_opt.zero_grad(set_to_none=True);total.backward()
            if label=='terminals_disabled':
                assert model.activity.base.output_logits.grad is None
                torch._assert_async((model.shared_decoder.activity_gain.grad[:-1]==0).all(),'Disabled terminal gains still receive prediction gradients')
            gain_sum.add_(model.shared_decoder.activity_gain.grad.detach(),alpha=len(batch))
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=False);torch._assert_async(torch.isfinite(norm),'Nonfinite gradient')
            norms.append(norm.detach());losses.append(torch.stack([total.detach(),parts['gene_correlation'].detach()]))
            opt.step();constrain(model,'real');model.activity.constrain();del total,parts,prepared
        model.shared_decoder.activity_gain.grad=gain_sum/len(order);gain_opt.step();constrain(model,'real');torch.cuda.synchronize()
        arm['training_seconds']=time.perf_counter()-tick;arm['training_peak_allocated_bytes']=torch.cuda.max_memory_allocated()
        arm['loss_curve']=torch.stack(losses).cpu().tolist();norms=torch.stack(norms)
        arm['max_gradient_norm']=float(norms.max());arm['clipped_steps']=int((norms>5).sum())
        digest=hashlib.sha256()
        for batch,hidden in stream:digest.update(batch.cpu().numpy().tobytes());digest.update(hidden.cpu().numpy().tobytes())
        arm['stream_sha256']=digest.hexdigest();cache={}
        arm['after'],after=evaluate(model,ctx,keys,shift,truth,monitor,offsets,cache=cache)
        model.activity.program_enabled=False;arm['program_disabled'],_=evaluate(model,ctx,keys,shift,truth,monitor,offsets,cache=cache);model.activity.program_enabled=True
        arm['parameter_update_norms']={n:float((p-updates[n]).norm()) for n,p in model.named_parameters() if n in updates}
        assert arm['parameter_update_norms']['activity.U']>0 and arm['parameter_update_norms']['activity.V']>0
        if label=='terminals_disabled':assert arm['parameter_update_norms']['activity.base.output_logits']==0
        arm['decoder_geometry']=model.shared_decoder.geometry()
        cp=a.out/(label+'.pt')
        torch.save(dict(state_dict=j.stage.cpu(model.state_dict()),optimizer=j.stage.cpu(opt.state_dict()),gain_optimizer=j.stage.cpu(gain_opt.state_dict()),
            config=cfg,rank=parent['capacity']['rank'],terminal_enabled=model.activity.base.enabled,program_depth=model.activity.program_depth,
            execution=model.activity.execution,parent_sha256=result['parent_sha256'],revision=result['revision'],steps=6),cp)
        arm['checkpoint_sha256']=sha(cp)
        model.load_state_dict(torch.load(cp,map_location='cuda',weights_only=True)['state_dict'],strict=True)
        replay,_=evaluate(model,ctx,keys,shift,truth,monitor,offsets,cache=cache)
        assert max(abs(replay[k]-arm['after'][k]) for k in replay)<3e-7;arm['checkpoint_replay']=True
        for split in truth:
            scores[label+'_'+split]=after[split]['pd'].detach().clone();arrays[label+'_'+split]=after[split]['pd'].cpu().numpy()
        write();print('CLEANUP_CONTINUATION_ARM',label,json.dumps(arm),flush=True)
        del model,opt,gain_opt,old,new,updates,after,cache,stream;gc.collect();torch.cuda.empty_cache()
    assert len({v['stream_sha256'] for v in result['arms'].values()})==1
    result['disabled_minus_reference']={}
    for split in ('tune','hold'):
        d=scores['terminals_disabled_'+split]-scores['reference_'+split]
        ix=torch.randint(len(d),(2000,len(d)),device='cuda',generator=torch.Generator(device='cuda').manual_seed(77812))
        result['disabled_minus_reference'][split]=dict(mean=float(d.mean()),conditional_CI95=torch.quantile(d[ix].mean(1),d.new_tensor([.025,.975])).cpu().tolist())
    result.update(status='complete',seconds=time.perf_counter()-started)
    np.savez_compressed(a.out/'continuation_scores.npz',**arrays);write();print('CLEANUP_CONTINUATION_RESULT',json.dumps(result),flush=True)

if __name__=='__main__':main()
