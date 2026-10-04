"""One rollout per query batch; reuse backbone coefficients across all depths."""
import argparse
import gc
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from trace_process_depth import DEPTHS,ROOT,FRESH,MATURE,EXPECTED,sha,write
from diagnose_decoder_pressure import load_environment
from check_shared_mechanism_decoder import j,rg,evaluate,MechanismActivity
from probe_joint_process_activity import prepare
from rico.domain.ag_context_route import configure_ag_route
from rico.domain.archive.shared_process_programs import ProcessPrograms, ProgramSharedDecoder


@torch.no_grad()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    a.run=ROOT/'direct_mil_signed_activity_check/36753890153-1'
    a.graph_run=ROOT/'direct_mil_mechanisms/36715056818-1'
    a.regulatory_assets=ROOT/'direct_mil_regulatory_graph/36673106677-1/regulatory_assets'
    a.out.mkdir(parents=True,exist_ok=True);started=time.perf_counter()
    env=load_environment(a,'integration.json');record,graph,ctx,fit,ep,keys,shift,truth,offsets=env
    idx=torch.randperm(len(keys),device='cuda',generator=torch.Generator(device='cuda').manual_seed(142161))[:128]
    monitor=(idx,prepare(ep,ep.roots['fit'][idx]))
    result=dict(status='running',revision=os.environ['GITHUB_SHA'],run_id=os.environ['GITHUB_RUN_ID'],graph_sha256=record['graph_sha256'],
        protocol='Saved checkpoint interventions only; original gains, program maps, old-terminal mode, AG context, backbone and expression decoder fixed. One membership-seeded activity rollout per query batch supplies all six depths. Neither losses nor predictor weights updated.',
        snapshots={})
    arrays={}
    for label,path in (('one_pass',FRESH/'propagated_real.pt'),('mature',MATURE)):
        tick=time.perf_counter();assert sha(path)==EXPECTED[label]
        saved=torch.load(path,map_location='cuda',weights_only=True)
        model,cfg=rg.model_for(123460,'regulatory',fit,ep,64,architecture='typed',distillation_weight=1.,initial_regulatory_share=.05,execution='resident')
        configure_ag_route(model.core,'context_modulation',.1)
        base=MechanismActivity(graph);base.execution='fused';base.enabled=label=='mature'
        model.activity=ProcessPrograms(base,graph,saved['rank'])
        model.shared_decoder=ProgramSharedDecoder(ctx['decoder'],len(model.activity.outputs));model.shared_decoder.execution='contracted'
        model.load_state_dict(saved['state_dict'],strict=True)
        if 'core_active' in saved:model.core.active=saved['core_active']
        model.eval();cache={}
        reference,refarrays=evaluate(model,ctx,keys,shift,truth,monitor,offsets,cache=cache)
        expected=(json.loads((FRESH/'comparison.json').read_text())['arms']['propagated_real']['after'] if label=='one_pass'
            else json.loads((MATURE.parent/'program_probe.json').read_text())['arms']['program_real']['after'])
        assert max(abs(reference[k]-expected[k]) for k in reference)<3e-7
        snap=result['snapshots'][label]=dict(checkpoint_sha256=EXPECTED[label],old_terminals_enabled=base.enabled,
            reference=reference,reference_replay_verified=True,depths={str(k):{} for k in DEPTHS})
        for split in ('fit','tune','hold'):
            rows=idx if split=='fit' else torch.arange(len(ctx['perts'][split]),device='cuda')+offsets[split]
            y=truth[split][idx] if split=='fit' else truth[split]
            off=shift[split][idx] if split=='fit' else shift[split]
            coefficient=cache[split];snapshots={k:[] for k in DEPTHS}
            for batch in rows.split(128):
                def observer(k,state):
                    if k in snapshots:snapshots[k].append(model.activity.pool_states(state))
                base.states(batch,seed=base.process_seed(batch,model.activity.program_seed_nodes),observer=observer)
            old=base(rows)
            for k in DEPTHS:
                activity=torch.cat(snapshots[k]);field=model.activity.field_from_activities(activity)
                pred=model.shared_decoder(coefficient,torch.cat((old,field[...,None]),-1))+off
                score=j.r.row_pd(pred,y)
                snap['depths'][str(k)][split+'_PD']=float(score.mean())
                snap['depths'][str(k)][split+'_prediction_RMS_change_from_depth12']=float((pred-refarrays[split]['prediction']).square().mean().sqrt())
                arrays[label+'_depth'+str(k)+'_'+split]=score.cpu().numpy()
                if k==12:assert abs(float(score.mean())-reference[split+'_PD'])<3e-7
            del old,snapshots
        snap['seconds']=time.perf_counter()-tick
        write(a.out/'checkpoint_depth.json',result);print('CHECKPOINT_DEPTH',label,json.dumps(snap),flush=True)
        del model,base,saved,cache,refarrays;gc.collect();torch.cuda.empty_cache()
    result.update(status='complete',seconds=time.perf_counter()-started,peak_allocated_cuda_bytes=torch.cuda.max_memory_allocated())
    np.savez_compressed(a.out/'checkpoint_depth_scores.npz',**arrays)
    write(a.out/'checkpoint_depth.json',result);print('CHECKPOINT_DEPTH_RESULT',json.dumps(result),flush=True)


if __name__=='__main__':main()
