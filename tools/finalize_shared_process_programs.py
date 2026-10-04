"""Replay completed program checkpoints and finalize statistics without training."""
import argparse
import gc
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from probe_shared_process_programs import load_environment,load_arm,ARMS,evaluate,prepare,sha,ProgramSharedDecoder,ProcessPrograms

def main():
    ap=argparse.ArgumentParser()
    for name in ('run','graph-run','regulatory-assets','checkpoints','completed-run','out'):ap.add_argument('--'+name,type=Path,required=True)
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True);started=time.perf_counter()
    result=json.loads((a.completed_run/'program_probe.json').read_text())
    assert len(result['arms'])==4 and all(v['checkpoint_replay_verified'] for v in result['arms'].values())
    env=load_environment(a,'integration.json');_,graph,ctx,fit,ep,keys,shift,truth,offsets=env
    training=json.loads((a.checkpoints/'fresh_training.json').read_text())
    idx=torch.randperm(len(keys),device='cuda',generator=torch.Generator(device='cuda').manual_seed(142161))[:128]
    monitor=(idx,prepare(ep,ep.roots['fit'][idx]));scores={};arrays={};predictions={}
    for label in ARMS:
        model,cfg,opt,gain_opt,source=load_arm(a,env,label,training)
        if label.startswith('program_'):
            model.shared_decoder=ProgramSharedDecoder.expand(model.shared_decoder)
            model.activity=ProcessPrograms(model.activity,graph,result['capacity']['rank'])
        path=a.completed_run/(label+'.pt')
        assert sha(path)==result['arms'][label]['checkpoint_sha256']
        model.load_state_dict(torch.load(path,map_location='cuda',weights_only=True)['state_dict'],strict=True)
        current,data=evaluate(model,ctx,keys,shift,truth,monitor,offsets)
        assert max(abs(current[s]-result['arms'][label]['after'][s]) for s in current)<3e-7
        result['arms'][label]['independent_reload_verified']=True
        for split in truth:
            scores[label+'_'+split]=data[split]['pd'].clone()
            arrays[label+'_'+split]=data[split]['pd'].cpu().numpy()
            if split!='fit':predictions[label+'_'+split]=data[split]['prediction'].cpu().numpy()
        if label.startswith('program_'):
            with torch.no_grad():
                result['arms'][label]['program_coverage']={}
                for split in truth:
                    rows=torch.arange(len(ctx['perts'][split]),device='cuda')+offsets[split]
                    covered=torch.cat([model.activity.field(q).abs().amax(1)>1e-12 for q in rows.split(128)])
                    result['arms'][label]['program_coverage'][split]=dict(nonzero=int(covered.sum()),total=len(covered))
                    arrays[label+'_'+split+'_covered']=covered.cpu().numpy()
        del model,opt,gain_opt,data;gc.collect();torch.cuda.empty_cache()
    result['paired_differences']={}
    for control in ('terminal_control','program_rewired','heterogeneous_baseline'):
        result['paired_differences'][control]={}
        for split in ('tune','hold'):
            d=scores['program_real_'+split]-scores[control+'_'+split]
            ix=torch.randint(len(d),(2000,len(d)),device='cuda',generator=torch.Generator(device='cuda').manual_seed(889101))
            ci=torch.quantile(d[ix].mean(1),d.new_tensor([.025,.975]))
            result['paired_differences'][control][split]=dict(mean=float(d.mean()),conditional_identity_bootstrap_CI95=ci.cpu().tolist())
    for split in truth:
        assert np.array_equal(arrays['program_real_'+split+'_covered'],arrays['program_rewired_'+split+'_covered'])
    result.update(status='complete',finalizer_revision=os.environ['GITHUB_SHA'],finalizer_run_id=os.environ['GITHUB_RUN_ID'],
        finalizer_seconds=time.perf_counter()-started,finalizer_peak_cuda_bytes=torch.cuda.max_memory_allocated(),
        new_training_updates_in_finalizer=0,original_run_status='All four training arms and strict checkpoint replays completed; final bootstrap export failed on dtype mismatch.',
        checkpoint_directory=str(a.completed_run),coverage_match_verified=True,
        interpretation='Fixed six-update diagnostic after FIT-supervised initialization, one seed. Sampled FIT scores are in-sample for program initialization. Bootstrap intervals condition on fitted checkpoints. HOLD is development evidence; no full pipeline retraining claim.')
    np.savez_compressed(a.out/'program_scores.npz',**arrays)
    np.savez_compressed(a.out/'program_predictions.npz',**predictions)
    (a.out/'program_probe.json').write_text(json.dumps(result,indent=2)+'\n')
    print('PROGRAM_FINAL_RESULT',json.dumps(result),flush=True)

if __name__=='__main__':main()
