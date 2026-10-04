"""Capped, same-data L4 training profile; no accuracy experiment."""
import argparse
import json
import os
from pathlib import Path
import time

import torch
from torch.profiler import profile, ProfilerActivity, record_function

from train_fresh_unified import initialize, optimizers, constrain, SEED
from diagnose_decoder_pressure import load_environment
from check_shared_mechanism_decoder import j, objective
from probe_joint_process_activity import prepare, PreparedEpisodes

ROOT = Path('/home/machina/rico-controlstate-stopping-experiment')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    a.run=ROOT/'direct_mil_signed_activity_check/36753890153-1'
    a.graph_run=ROOT/'direct_mil_mechanisms/36715056818-1'
    a.regulatory_assets=ROOT/'direct_mil_regulatory_graph/36673106677-1/regulatory_assets'
    started=time.perf_counter()
    env=load_environment(a,'integration.json')
    _,graph,ctx,fit,ep,keys,shift,truth,offsets=env
    idx=torch.randperm(len(keys),device='cuda',generator=torch.Generator(device='cuda').manual_seed(142161))[:128]
    monitor=(idx,prepare(ep,ep.roots['fit'][idx]))
    model,cfg,initial=initialize(env,monitor,'real')
    opt,gopt=optimizers(model,cfg,'real')
    result=dict(code_revision=os.environ['GITHUB_SHA'],run_id=os.environ['GITHUB_RUN_ID'],
        device=torch.cuda.get_device_name(),torch_version=torch.__version__,
        setup_seconds=time.perf_counter()-started,
        protocol='Fresh real model, exact full objective/full FIT reconstruction, 128 queries; one warmup and three measured steps, one extra profiler step. No accuracy comparison.',
        input_shapes={k:list(v.shape) for k,v in fit.items() if torch.is_tensor(v)},
        core_class=type(model.core).__name__,chunk=model.core.chunk,
        parameters_cuda=all(p.is_cuda for p in model.parameters()),
        steps=[])
    hidden=j.r.hide_for(ep,idx,torch.Generator(device='cuda').manual_seed(SEED+7442),cfg)
    model.train()
    def step():
        events={};wall=time.perf_counter()
        def start(name):
            events[name]=[torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)]
            events[name][0].record()
        def end(name):events[name][1].record()
        start('prepare')
        with record_function('phase_prepare'):
            prepared=PreparedEpisodes(ep,[(idx,hidden)])
        end('prepare');start('objective')
        with record_function('phase_objective'):
            total,parts=objective(model,ctx,fit,keys,idx,prepared,hidden,cfg,shift)
        end('objective');start('backward')
        with record_function('phase_backward'):
            opt.zero_grad(set_to_none=True);gopt.zero_grad(set_to_none=True)
            total.backward()
        end('backward');start('clip_and_diagnostics')
        with record_function('phase_clip_and_diagnostics'):
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            value=float(norm)
            for prefix in ('core.graph_input.','core.region_encoder.','core.occupancy_encoder.','activity.','shared_decoder.'):
                squared=[v.grad.detach().square().sum() for n,v in model.named_parameters() if n.startswith(prefix) and v.grad is not None]
                if squared:float(torch.stack(squared).sum().sqrt())
            losses={k:float(v.detach()) for k,v in parts.items()}
            idx.cpu().numpy().tobytes();hidden.cpu().numpy().tobytes()
        end('clip_and_diagnostics');start('optimizer')
        with record_function('phase_optimizer'):opt.step()
        end('optimizer');start('constraints')
        with record_function('phase_constraints'):constrain(model,'real')
        end('constraints');torch.cuda.synchronize()
        return dict(wall_seconds=time.perf_counter()-wall,
            cuda_ms={k:x.elapsed_time(y) for k,(x,y) in events.items()},
            max_gradient_norm=value,losses=losses)
    step()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(3):
        row=step();result['steps'].append(row);print('BENCH_STEP',json.dumps(row),flush=True)
    with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA],record_shapes=False,profile_memory=False) as prof:
        step()
    av=prof.key_averages()
    def entry(x):
        return dict(name=x.key,calls=x.count,cpu_ms=x.self_cpu_time_total/1000,
            device_ms=getattr(x,'self_device_time_total',getattr(x,'self_cuda_time_total',0))/1000)
    rows=[entry(x) for x in av]
    result['top_device']=sorted(rows,key=lambda x:-x['device_ms'])[:25]
    result['top_cpu']=sorted(rows,key=lambda x:-x['cpu_ms'])[:25]
    result['phases']=[x for x in rows if x['name'].startswith('phase_')]
    result['peak_allocated_bytes']=torch.cuda.max_memory_allocated()
    result['peak_reserved_bytes']=torch.cuda.max_memory_reserved()
    result['seconds']=time.perf_counter()-started
    (a.out/'profile.json').write_text(json.dumps(result,indent=2)+'\n')
    print('GPU_PROFILE_RESULT',json.dumps(result),flush=True)

if __name__=='__main__':main()
