"""Zero-training support/reachability audit of the completed routing screen."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from rico.domain.archive.mechanism_activity import MechanismActivity
from rico.domain.archive.shared_process_programs import ProcessPrograms
from rico.domain.archive.selective_process_routing import SelectiveProcessRouter, compile_features


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True);a=parser.parse_args()
    a.out.mkdir(parents=True,exist_ok=True);started=time.perf_counter();torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    root=Path('/home/machina/rico-controlstate-stopping-experiment')
    source=root/'direct_mil_selective_routing/36801279623-1'
    graph_path=root/'direct_mil_mechanisms/36715056818-1/mechanism_graph.npz'
    assert hashlib.sha256(graph_path.read_bytes()).hexdigest()=='bf5ea1c8aabe70df381d64f1ceb98a7dd94800a656db3b2ed3433e17d230abb5'
    graph=dict(np.load(graph_path,allow_pickle=False));names=list(map(str,graph['relation_names']))
    _,kinds,s,t,r,w,optional=compile_features(graph)
    all_edges=np.concatenate([graph[f'edge_{i}_index'] for i in range(len(names))],axis=1)
    process=np.isin(graph['state_ids'],graph.get('process_ids',[]))|(graph['process_group']>=0)
    reachable=process.copy();by_depth={}
    for distance in range(12):
        if distance+1 in (1,2,4,8,12):
            valid=optional&reachable[t]
            by_depth[str(distance+1)]=dict(eligible_edges=int(optional.sum()),potentially_readout_reaching_edges=int(valid.sum()),
                relation_counts={name:int(((r==i)&valid).sum()) for i,name in enumerate(names) if np.any((r==i)&optional)})
        previous=reachable.copy();np.logical_or.at(reachable,all_edges[0],previous[all_edges[1]])
    result=dict(status='running',revision=os.environ['GITHUB_SHA'],run_id=os.environ['GITHUB_RUN_ID'],
        source_run=36801279623,training_updates=0,graph_sha256=hashlib.sha256(graph_path.read_bytes()).hexdigest(),
        topology=by_depth,states=len(process),pooled_process_states=int(process.sum()),required_component_edges=len(graph[f'edge_{names.index("complex_required_component")}_weight']),
        interpretation='Structural reachability is an upper bound on possible message influence, conditional on nonzero activity/gains and masks. Original terminal execution remains separate. No labels, gradients, optimizer, accuracy selection or retraining in this audit.',arms={})
    with torch.no_grad():
        for label in ('dense','sparse','randomized'):
            receipt=json.loads((source/(label+'.json')).read_text());path=source/(label+'.pt')
            assert hashlib.sha256(path.read_bytes()).hexdigest()==receipt['checkpoint_sha256']
            saved=torch.load(path,map_location='cuda',weights_only=True)
            base=MechanismActivity(graph);base.execution='fused';program=ProcessPrograms(base,graph,saved['rank'])
            router=SelectiveProcessRouter(graph,mode='softmax' if label=='dense' else 'entmax15',randomized=label=='randomized')
            program.router=router;program.load_state_dict({k.removeprefix('activity.'):v for k,v in saved['state_dict'].items() if k.startswith('activity.')},strict=True)
            selected=np.flatnonzero(optional);relevant=process[t[selected]].copy()
            # Expand one reverse edge: destination reach in <=1 subsequent update.
            one=process.copy();np.logical_or.at(one,all_edges[0],process[all_edges[1]])
            relevant=one[t[selected]];mask=torch.as_tensor(relevant,device='cuda')
            perm=router.permutation.cpu().numpy()
            record=dict(checkpoint_sha256=receipt['checkpoint_sha256'],selected_program_depth=saved['program_depth'],
                potentially_reaching_edges_at_training_depth=int(relevant.sum()),
                movable_readout_reaching_edges=int((relevant&(perm!=np.arange(len(perm)))).sum()),splits={})
            for split in ('fit','tune','hold'):
                rows=torch.as_tensor(np.flatnonzero(graph['splits']==split),device='cuda');counts=[]
                for batch in rows.split(128):
                    seed=base.process_seed(batch,program.program_seed_nodes);p,p0=router.probabilities(seed)
                    subset=p[:,mask];source_active=seed[:,router.source].abs()>1e-8
                    counts.append(torch.stack((
                        (p==0).sum().double(),(p<=1e-8).sum().double(),
                        (subset==0).sum().double(),(subset<=1e-8).sum().double(),
                        p0.sum().double(),source_active[:,mask].sum().double(),
                        (subset.max(1).values-subset.min(1).values).sum().double())))
                value=torch.stack(counts).sum(0).cpu().tolist();total=len(rows)*router.n_edges;readout_total=len(rows)*int(relevant.sum())
                record['splits'][split]=dict(queries=len(rows),query_edge_pairs=total,exact_zero_pairs=int(value[0]),pairs_at_most_1e_8=int(value[1]),
                    active_fraction_above_1e_8=1-value[1]/total,readout_query_edge_pairs=readout_total,
                    exact_zero_readout_pairs=int(value[2]),readout_pairs_at_most_1e_8=int(value[3]),
                    null_mean=value[4]/(len(rows)*router.n_pools),
                    initially_active_source_readout_pairs=int(value[5]),mean_readout_probability_range=value[6]/len(rows))
            result['arms'][label]=record
            del base,program,router,saved;gc.collect();torch.cuda.empty_cache()
    result.update(status='complete',seconds=time.perf_counter()-started,peak_allocated_cuda_bytes=torch.cuda.max_memory_allocated(),
        environment=dict(torch=torch.__version__,cuda=torch.version.cuda,GPU=torch.cuda.get_device_name()))
    (a.out/'support_audit.json').write_text(json.dumps(result,indent=2)+'\n');print('ROUTING_SUPPORT_AUDIT',json.dumps(result),flush=True)


if __name__=='__main__':main()
