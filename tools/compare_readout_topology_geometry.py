"""FIT-only comparison of identity geometry under the frozen topology control."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
import torch


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    started=time.perf_counter();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;a.out.mkdir(parents=True,exist_ok=True)
    arrays={};records={};result={};masks={}
    for arm in ('real','rewired'):
        record=json.loads((a.source/f'{arm}_contrast.json').read_text());path=a.source/f'{arm}_FIT_contrast.pt'
        assert sha(path)==record['FIT_contrast_sha256'];records[arm]=record
        delta=torch.load(path,map_location='cuda',weights_only=True);norm=delta.norm(dim=1);active=norm>1e-8
        scale=norm[active].median();arrays[arm]=delta/scale;masks[arm]=active
        eigen=torch.linalg.eigvalsh(arrays[arm]@arrays[arm].T).clamp_min(0)
        result[arm]=dict(contrast_sha256=sha(path),active_identities=int(active.sum()),median_active_row_norm=float(scale),
            ridge_effective_degrees_of_freedom=float((eigen/(eigen+.01*len(delta))).sum()),
            raw_kernel_participation_rank=float(eigen.sum().square()/eigen.square().sum().clamp_min(1e-20)))
    assert records['real']['parent_sha256']==records['rewired']['parent_sha256']
    assert records['real']['FIT_contrast_sha256']!=records['rewired']['FIT_contrast_sha256']
    intersection=masks['real']&masks['rewired'];union=masks['real']|masks['rewired']
    result['coverage']=dict(intersection=int(intersection.sum()),union=int(union.sum()),
        real_only=int((masks['real']&~masks['rewired']).sum()),rewired_only=int((~masks['real']&masks['rewired']).sum()))
    result['identity_geometry']={}
    for label,mask in [('all',torch.ones_like(intersection)),('both_active',intersection)]:
        x=arrays['real'][mask];y=arrays['rewired'][mask]
        k=x@x.T;l=y@y.T
        k=k-k.mean(0,keepdim=True)-k.mean(1,keepdim=True)+k.mean()
        l=l-l.mean(0,keepdim=True)-l.mean(1,keepdim=True)+l.mean()
        cka=(k*l).sum()/(k.norm()*l.norm()).clamp_min(1e-20)
        result['identity_geometry'][label]=dict(n=len(x),centered_kernel_alignment=float(cka),
            normalized_kernel_frobenius_difference=float((k/k.norm().clamp_min(1e-20)-l/l.norm().clamp_min(1e-20)).norm()))
    x=arrays['real'][intersection];y=arrays['rewired'][intersection]
    cosine=(x*y).sum(1)/(x.norm(dim=1)*y.norm(dim=1)).clamp_min(1e-20)
    result['same_coordinate_cosine']=dict(mean=float(cosine.mean()),median=float(cosine.median()),minimum=float(cosine.min()),maximum=float(cosine.max()))
    result.update(revision=os.environ['GITHUB_SHA'],run_id=os.environ['GITHUB_RUN_ID'],source_run=str(a.source),
        source_revision=records['real']['revision'],parent_sha256=records['real']['parent_sha256'],
        outcome_splits=[],scope='FIT state contrasts only; no expression targets or held-out outcomes loaded; descriptive geometry, no model selection.',
        seconds=time.perf_counter()-started,peak_allocated_cuda_bytes=torch.cuda.max_memory_allocated(),status='complete')
    (a.out/'geometry_comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    print('TOPOLOGY_RESULT geometry_comparison',json.dumps(result),flush=True)


if __name__=='__main__':main()
