"""Same-state reference/optimized L4 parity and throughput check."""
import argparse
import contextlib
import importlib.util
import json
import os
from pathlib import Path
import time
import torch
from torch.profiler import profile, ProfilerActivity
from train_fresh_unified import initialize,optimizers,constrain,SEED
from diagnose_decoder_pressure import load_environment
from check_shared_mechanism_decoder import j,objective
from probe_joint_process_activity import prepare,PreparedEpisodes

ROOT=Path('/home/machina/rico-controlstate-stopping-experiment')

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--reference',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    a.run=ROOT/'direct_mil_signed_activity_check/36753890153-1'
    a.graph_run=ROOT/'direct_mil_mechanisms/36715056818-1'
    a.regulatory_assets=ROOT/'direct_mil_regulatory_graph/36673106677-1/regulatory_assets'
    started=time.perf_counter();env=load_environment(a,'integration.json')
    _,graph,ctx,fit,ep,keys,shift,truth,offsets=env
    idx=torch.randperm(len(keys),device='cuda',generator=torch.Generator(device='cuda').manual_seed(142161))[:128]
    monitor=(idx,prepare(ep,ep.roots['fit'][idx]))
    model,cfg,initial=initialize(env,monitor,'real')
    current=(type(model.core),type(model.activity),type(model.shared_decoder))
    oldcore=module('old_resident',a.reference/'resident_regulatory_graph.py')
    oldjoint=module('old_joint',a.reference/'joint_response_graph.py')
    oldcore.incoming_softmax=oldjoint.incoming_softmax
    oldactivity=module('old_activity',a.reference/'mechanism_activity.py')
    olddecoder=module('old_decoder',a.reference/'shared_mechanism_decoder.py')
    reference=(oldcore.ResidentTypedRegulatoryCore,oldactivity.MechanismActivity,olddecoder.SignedActivitySharedDecoder)
    initial_state={k:v.detach().clone() for k,v in model.state_dict().items()}
    hidden=j.r.hide_for(ep,idx,torch.Generator(device='cuda').manual_seed(SEED+7442),cfg)
    prepared=PreparedEpisodes(ep,[(idx,hidden)])
    out=dict(revision=os.environ['GITHUB_SHA'],run_id=os.environ['GITHUB_RUN_ID'],device=torch.cuda.get_device_name(),
        setup_seconds=time.perf_counter()-started,arms={},protocol='Identical initialization, RNG, masks, complete FIT reconstruction and full objective. Reference files pinned at 0b7ab61. Three matched updates plus one warmup per implementation; no TUNE/HOLD selection.')
    saved_grad=None;saved_after=None;saved_loss=None
    for label,classes in [('reference',reference),('optimized',current)]:
        for obj,cls in zip((model.core,model.activity,model.shared_decoder),classes):obj.__class__=cls
        model.activity.execution='vectorized' if label=='reference' else 'fused'
        model.shared_decoder.execution='reference' if label=='reference' else 'contracted'
        model.load_state_dict(initial_state,strict=True)
        opt,gopt=optimizers(model,cfg,'real');model.train()
        torch.cuda.manual_seed(343435);torch.cuda.reset_peak_memory_stats()
        records=[]
        for step in range(4):
            torch.cuda.synchronize();tick=time.perf_counter()
            cache=model.core.reuse_evidence() if label=='optimized' else contextlib.nullcontext()
            with cache:total,parts=objective(model,ctx,fit,keys,idx,prepared,hidden,cfg,shift)
            opt.zero_grad(set_to_none=True);gopt.zero_grad(set_to_none=True);total.backward()
            if step==0:
                grads={n:p.grad.detach().clone() for n,p in model.named_parameters() if p.grad is not None}
                losses=torch.stack([v.detach().float() for v in parts.values()])
                if label=='reference':saved_grad=grads;saved_loss=losses
                else:
                    assert set(grads)==set(saved_grad)
                    errors={}
                    for n,g in grads.items():
                        torch.testing.assert_close(g,saved_grad[n],rtol=3e-4,atol=2e-6,msg=n)
                        errors[n]=float((g-saved_grad[n]).abs().max())
                    torch.testing.assert_close(losses,saved_loss,rtol=2e-5,atol=2e-6)
                    out['parity']=dict(max_gradient_absolute_error=max(errors.values()),worst_gradient=max(errors,key=errors.get),
                        max_loss_absolute_error=float((losses-saved_loss).abs().max()),gradients_checked=len(errors))
                del grads,losses
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=False)
            torch._assert_async(torch.isfinite(norm),'Nonfinite gradient')
            opt.step();constrain(model,'real')
            torch.cuda.synchronize()
            records.append(dict(seconds=time.perf_counter()-tick,loss=float(total.detach()),gradient_norm=float(norm)))
            if step==0:
                after={n:p.detach().clone() for n,p in model.named_parameters()}
                if label=='reference':saved_after=after
                else:
                    errors={}
                    for n,v in after.items():
                        torch.testing.assert_close(v,saved_after[n],rtol=3e-4,atol=3e-5,msg=n)
                        errors[n]=float((v-saved_after[n]).abs().max())
                    out['parity']['max_update_absolute_error']=max(errors.values())
                    out['parity']['worst_update']=max(errors,key=errors.get)
                del after
            del total,parts
        out['arms'][label]=dict(steps=records,median_seconds=sorted(x['seconds'] for x in records[1:])[1],
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
        print('GPU_COMPARE_ARM',label,json.dumps(out['arms'][label]),flush=True)
        del opt,gopt
    with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA],record_shapes=True) as prof:
        with model.core.reuse_evidence():total,parts=objective(model,ctx,fit,keys,idx,prepared,hidden,cfg,shift)
        opt,gopt=optimizers(model,cfg,'real');opt.zero_grad(set_to_none=True);total.backward();torch.cuda.synchronize()
    rows=[dict(name=x.key,shapes=x.input_shapes,calls=x.count,device_ms=x.self_device_time_total/1000) for x in prof.key_averages(group_by_input_shape=True)]
    out['optimized_hotspots']=sorted(rows,key=lambda x:-x['device_ms'])[:35]
    out['deterministic_algorithms']=torch.are_deterministic_algorithms_enabled()
    out['speedup']=out['arms']['reference']['median_seconds']/out['arms']['optimized']['median_seconds']
    out['seconds']=time.perf_counter()-started
    out['status']='passed'
    (a.out/'comparison.json').write_text(json.dumps(out,indent=2)+'\n')
    print('GPU_COMPARE_RESULT',json.dumps(out),flush=True)

if __name__=='__main__':main()

