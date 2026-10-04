"""Build basis-independent FIT cell residuals once for the complete rank sweep.

Control matching is performed in the existing control-state coordinates. No
response projection is used to construct the full-gene residual cache.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import time

import h5py
import numpy as np
import torch
from anndata.io import read_elem
from rico.experiments.archive import direct_mil_external_splits as x
from rico.config import MatchedControlTransportConfig
from rico.domain.transport_residuals import _whiten_on_controls,_pairwise_squared_distances,_sinkhorn_plan
from rico.domain.control_state import _load_program_bank
from rico.data.fast_h5ad import FastH5ADLoader
from rico.solvers.nnls import prepare_dense_nnls,solve_dense_nnls_tensor

ROOT=Path('/home/machina/rico-controlstate-stopping-experiment')
SOURCE=ROOT/'direct_mil_external_splits/36560927982-1/expanded'
CELL=ROOT/'direct_mil_cell_augmentation/36624919769-1/expanded/all_cells.npz'

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()

def write(p,d):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2)+'\n');tmp.replace(p)

def emit(stage,**data):
    print('FULL_BASIS_SOURCE',json.dumps(dict(stage=stage,**data)),flush=True)

def main(a):
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    out=a.out;out.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
    if (out/'sources_complete.json').exists():
        result=json.loads((out/'sources_complete.json').read_text())
        assert result['builder_sha256']==sha(Path(__file__))
        emit('reuse_complete',receipt=result);return
    z=x.c.load(SOURCE/'inputs.npz');old=x.c.load(CELL)
    assert tuple(z['matched'].shape)==(1703,5000)
    np.testing.assert_array_equal(old['perts'],z['perts_fit'])
    ids=old['cell_ids'].astype(str);offsets=old['offsets'];n=len(ids)
    assert n==239844 and len(set(ids))==n
    raw=ROOT/'direct_mil_crossfit/work_v1/raw';refs={}
    for name,want in [('historical_atlas.h5ad','51d6c7ecb349d34ec4c0e1bfb44a6d832e4113b26f46a319fc7993c028a5f060'),('current_atlas.h5ad','9438ee7004c2f68b2bdeb98a6216b5218a89417d4d95cddce431aaca2f74b45b')]:
        emit('authenticate',file=name);actual=sha(raw/name);assert actual==want
        refs[str(raw/name)]=actual
    emit('metadata')
    with h5py.File(raw/'historical_atlas.h5ad') as h:
        obs=read_elem(h['obs']);var=read_elem(h['var'])
    lookup={str(v):i for i,v in enumerate(obs.index)}
    rows=np.array([lookup[v] for v in ids]);labels=obs.iloc[rows]['gene'].astype(str).to_numpy()
    assert obs.iloc[rows]['qc_pass_minimal'].to_numpy(bool).all()
    np.testing.assert_array_equal(labels,np.repeat(z['perts_fit'].astype(str),np.diff(offsets)))
    axis={str(v):i for i,v in enumerate(var['gene_id'])};gi=np.array([axis[str(v)] for v in z['genes']])
    state=x.c.load(x.CONTROL['expanded']/'data/control_state.npz')
    known={str(v):i for i,v in enumerate(state['cell_ids'])};shared=np.array([known.get(v,-1) for v in ids]);missing=np.flatnonzero(shared<0)
    bankroot=Path('/home/machina/rico-paper-direct-svd/inputs/programs')
    bank=_load_program_bank(bankroot/'control_program_bank.npz',bankroot/'control_program_bank.json')
    ci=np.array([axis[str(v)] for v in bank.gene_ids])
    fitstate_path=out/'fit_control_states.npy'
    expression_path=out/'treated_expression.npy'
    if not (out/'raw_projection_complete.json').exists():
        expression=np.lib.format.open_memmap(expression_path,mode='w+',dtype=np.float32,shape=(n,5000))
        fitstate=np.empty((n,state['coefficients'].shape[1]),np.float32)
        fitstate[shared>=0]=state['coefficients'][shared[shared>=0]]
        extra=np.empty((len(missing),len(ci)),np.float32);missing_row=np.full(n,-1,np.int64);missing_row[missing]=np.arange(len(missing))
        order=np.argsort(rows);sorted_rows=rows[order]
        with h5py.File(raw/'historical_atlas.h5ad') as h:
            for at in range(0,n,1024):
                ix=order[at:at+1024];block=np.asarray(h['X'][sorted_rows[at:at+1024],:],np.float32)
                expression[ix]=block[:,gi]
                use=missing_row[ix]>=0
                if use.any():extra[missing_row[ix[use]]]=block[use][:,ci]
                if at%32768==0:emit('raw_cells',rows=min(at+1024,n),total=n)
        expression.flush();del expression
        kernel=prepare_dense_nnls(bank.programs,device='cuda')
        for at in range(0,len(missing),2048):
            ix=missing[at:at+2048]
            fitstate[ix]=solve_dense_nnls_tensor(x.tensor(extra[at:at+2048]),kernel,max_iterations=1500,tolerance=1e-5).coefficients.cpu().numpy()
            emit('restored_control_states',rows=min(at+2048,len(missing)),total=len(missing))
        np.save(fitstate_path,fitstate);del extra,kernel;gc.collect()
        write(out/'raw_projection_complete.json',dict(cells=n,restored=len(missing),gene_count=5000))
    fitstate=np.load(fitstate_path)
    controlmask=state['split_labels'].astype(str)=='control'
    controls=state['coefficients'][controlmask];assert len(controls)==10576
    whitened=_whiten_on_controls(np.concatenate((controls,fitstate)),np.arange(len(controls)+n)<len(controls),ridge=1e-4)
    wc,wf=x.tensor(whitened[:len(controls)]),x.tensor(whitened[len(controls):])
    with h5py.File(raw/'current_atlas.h5ad') as h:co=read_elem(h['obs'])
    cl={str(v):i for i,v in enumerate(co.index)};cr=np.array([cl[str(v)] for v in state['cell_ids'][controlmask]])
    with FastH5ADLoader(raw/'current_atlas.h5ad') as atlas:
        control_expression=x.tensor(atlas.read_selected(row_idx=cr,gene_ids=tuple(z['genes'])).values)
    treated=np.load(expression_path,mmap_mode='r')
    path=out/'fit_cell_residuals.npy';progress=out/'transport_progress.json'
    done=json.loads(progress.read_text()) if progress.exists() else dict(completed=0,maximum_old64_error=0.,maximum_mean_error=0.)
    residuals=np.lib.format.open_memmap(path,mode='r+' if progress.exists() else 'w+',dtype=np.float32,shape=(n,5000))
    # This mapping is used ONLY for an independent replay check of the new raw cache.
    replay=x.tensor(z['encoder']@old['response_basis'])
    reference_raw=(old['values'].astype(np.float64)*old['normalizer_std']+old['normalizer_mean'])*old['new_std']+old['new_mean']
    cfg=MatchedControlTransportConfig()
    emit('transport_start',completed=done['completed'],total=1703)
    for j in range(done['completed'],1703):
        lo,hi=offsets[j:j+2];cost=_pairwise_squared_distances(wf[lo:hi],wc)/20.
        plan=_sinkhorn_plan(cost,torch.full((hi-lo,),1./(hi-lo),device='cuda'),torch.full((len(wc),),1./len(wc),device='cuda'),cfg).plan
        local=(plan/plan.sum(1,keepdim=True).clamp_min(1e-30))@control_expression
        anchor=x.tensor(z['matched_control_means'][j])
        value=x.tensor(np.array(treated[lo:hi]))-local-(anchor-local.mean(0))
        residuals[lo:hi]=value.cpu().numpy()
        replay_error=float((value@replay-x.tensor(reference_raw[lo:hi].astype(np.float32))).abs().max())
        mean_error=float((value.mean(0)-x.tensor(z['matched'][j])).abs().max())
        done.update(completed=j+1,maximum_old64_error=max(done['maximum_old64_error'],replay_error),maximum_mean_error=max(done['maximum_mean_error'],mean_error))
        if (j+1)%32==0 or j==1702:
            residuals.flush();write(progress,done);emit('transport',**done)
        del cost,plan,local,value
    assert done['maximum_old64_error']<.001,done
    assert done['maximum_mean_error']<.003,done
    np.savez_compressed(out/'cell_axes.npz',cell_ids=ids,offsets=offsets,perts=z['perts_fit'],genes=z['genes'])
    emit('authenticate_residual_cache')
    result=dict(status='complete',builder_sha256=sha(Path(__file__)),raw_sources=refs,
        source_inputs_sha256=sha(SOURCE/'inputs.npz'),source_cell_axis_sha256=sha(CELL),
        residual_sha256=sha(path),residual_shape=[n,5000],dtype='float32',
        control_state_sha256=sha(x.CONTROL['expanded']/'data/control_state.npz'),
        source_revision=os.environ['GITHUB_SHA'],run_id=os.environ['GITHUB_RUN_ID'],
        elapsed_seconds=time.perf_counter()-start,**done,
        construction='Historical treated gene expression minus current control OT mean, reanchored to each pinned matched-control mean. No response basis used.',
        replay_basis_use='Old response encoder used only to validate reconstruction of the original cell cache.')
    write(out/'sources_complete.json',result);emit('complete',receipt=result)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);main(p.parse_args())
