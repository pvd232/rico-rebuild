"""Input-only final-study audit. No response outcome file is opened."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from rico.domain.archive.mechanism_activity import MechanismActivity
from rico.domain.archive.shared_process_programs import ProcessPrograms

ROOT=Path('/home/machina/rico-controlstate-stopping-experiment')

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

@torch.no_grad()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    gp=ROOT/'direct_mil_mechanisms/36715056818-1/mechanism_graph.npz'
    rp=ROOT/'direct_mil_regulatory_graph/36673106677-1/regulatory_assets/regulatory_features.npz'
    assert sha(gp)=='bf5ea1c8aabe70df381d64f1ceb98a7dd94800a656db3b2ed3433e17d230abb5'
    assert sha(rp)=='77bccc5cabf62c6cf743988a0eb857c0983a9c94760f42e0f2dd0355cf8e9ff7'
    g=dict(np.load(gp,allow_pickle=False));r=dict(np.load(rp,allow_pickle=False))
    result=dict(revision=os.environ['GITHUB_SHA'],run_id=os.environ['GITHUB_RUN_ID'],response_files_opened=[],
        inputs={str(p):sha(p) for p in (gp,rp)},regulatory_arrays={k:dict(shape=list(v.shape),dtype=str(v.dtype)) for k,v in r.items()},
        graph_axes={k:dict(shape=list(g[k].shape),sample=g[k][:5].astype(str).tolist()) for k in ('output_genes','output_hgnc','hgnc_ids','state_ids','output_relations')},
        regulatory_metadata={k:v[:10].tolist() for k,v in r.items() if v.ndim==1 and (v.dtype.kind in 'US' or k in ('edge_genes','edge_regions'))})
    result['output_genes_in_AG_gene_axis']=int(np.isin(g['output_hgnc'],r['hgnc_ids']).sum())
    p=ProcessPrograms(MechanismActivity(g),g,128);p.base.execution='fused'
    rows=torch.as_tensor(np.flatnonzero(g['splits']=='fit'),device='cuda')
    result['grouping']={};arrays={}
    for depth in (0,12):
        s=torch.cat([p.base.states(q,seed=p.base.process_seed(q),depth=depth).index_select(1,p.process_nodes) for q in rows.split(128)])
        pooled=s.new_zeros((len(s),len(p.pool_count))).index_add_(1,p.pool_index,s)/p.pool_count
        centered=(s-pooled[:,p.pool_index])/p.pool_count[p.pool_index].sqrt()
        variation=s.var(0,unbiased=False);deviation=centered.var(0,unbiased=False)
        eligible=(variation>1e-12)&(deviation>1e-12)
        arrays[f'depth{depth}_child_index']=torch.where(eligible)[0].cpu().numpy()
        support=(s.abs()>1e-8).sum(0)
        fallback=torch.as_tensor(g['process_group'][p.process_nodes.cpu().numpy()]<0,device='cuda')
        result['grouping'][str(depth)]=dict(process_states=s.shape[1],groups=pooled.shape[1],
            informative_child_columns=int(eligible.sum()),within_group_relative_RMS=float(centered.square().mean().sqrt()/s.square().mean().sqrt().clamp_min(1e-20)),
            fallback_processes=int(fallback.sum()),fallback_zero_support=int((fallback&(support==0)).sum()),
            fallback_support_1_or_2=int((fallback&(support>0)&(support<3)).sum()),fallback_support_at_least3=int((fallback&(support>=3)).sum()),
            nonzero_queries=int(pooled.norm(dim=1).gt(1e-8).sum()))
        del s,pooled,centered
    path=a.out/'grouping_inputs.npz';np.savez_compressed(path,**arrays);result['grouping_inputs_sha256']=sha(path)
    result.update(seconds=time.perf_counter()-start,peak_allocated_bytes=torch.cuda.max_memory_allocated(),status='complete')
    (a.out/'input_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print('FINAL_INPUT_AUDIT',json.dumps(result),flush=True)

if __name__=='__main__':main()
