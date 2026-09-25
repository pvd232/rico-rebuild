"""Read-only scientific audit: replay original producers, not downstream checkpoints.

Inputs are resolved immutable Viper artifacts. Original and expanded products are
never overwritten. No perturbation-response targets or model selection is used.
"""
from __future__ import annotations
import argparse
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import sys
import tarfile
import time
import numpy as np
import scipy.sparse as sp
import sklearn
import torch

ROOT = Path('/home/machina/rico-controlstate-stopping-experiment')
REC = ROOT/'graph_context_prior_recovery/36095850817'
V1 = ROOT/'graph_context_cloud_features/authoritative_v1'
V2 = ROOT/'graph_context_cloud_features/fixed_intrinsics_v1'


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()


def save(p,x):
    Path(p).write_text(json.dumps(x,indent=2,default=str)+'\n')


def emit(k,x):print(k,json.dumps(x,default=str),flush=True)


def read(p):return json.loads(Path(p).read_text())


def compare(a,b):
    a=np.asarray(a);b=np.asarray(b);d=a.astype(float)-b.astype(float)
    return {'shape':list(a.shape),'exact':bool(np.array_equal(a,b)), 'max_abs':float(np.max(np.abs(d))), 'rmse':float(np.sqrt(np.mean(d*d))), 'relative_frobenius':float(np.linalg.norm(d)/max(np.linalg.norm(b),1e-30))}


class Inputs:
    def __init__(self,out):self.out=out;self.records=read(REC/'artifact_manifest.json');self.used={}
    def get(self,stage,name='source'):
        rr=[r for r in self.records if r['stage_id']==stage and r['name']==name]
        if len({r['identity']['sha256'] for r in rr})!=1:raise ValueError('ambiguous producer '+stage+'/'+name)
        r=rr[0];ident=r['identity'];bn=Path(ident['path']).name
        candidates=([Path(r['local'])] if r.get('local') else [])+[V1/'sources'/ident['sha256']/bn,V2/'sources'/ident['sha256']/bn]
        p=next((p for p in candidates if p.exists()),None)
        if p is None:raise FileNotFoundError('not materialized: '+stage+'/'+name)
        if p.stat().st_size!=ident['bytes'] or sha(p)!=ident['sha256']:raise ValueError('input checksum '+stage+'/'+name)
        self.used[stage+'/'+name]={**r,'actual_local':str(p)};save(self.out/'inputs.json',self.used)
        return p
    def array(self,stage,name='prior'):
        with np.load(self.get(stage,name),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}


def modules(out):
    p=out/'pinned'
    if not p.exists():
        p.mkdir()
        with tarfile.open(REC/'pinned_prior_implementation.tar.gz') as t:t.extractall(p,filter='data')
    result=[]
    for leaf in ('interactions','graph_diffusion'):
        path=p/'src/rico/priors'/(leaf+'.py');name='rico.priors._root_cause_'+leaf
        spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);result.append(m)
    return result


def transition_report(a,ids):
    row=np.asarray(a.sum(1)).ravel();nnz=(a!=0).sum(1);active=np.flatnonzero(nnz)
    return {'nodes':a.shape[0],'nonzeros':int(np.count_nonzero(a)),'active_outgoing_rows':len(active),'negative_entries':int(np.sum(a<0)), 'active_genes':[str(ids[i]) for i in active] if len(active)<60 else None, 'active_row_sum_range':[float(row[active].min()),float(row[active].max())] if len(active) else [],'zero_rows':int(np.sum(nnz==0))}


def audit_grn(out,inputs,diff):
    stages=read(REC/'resolved_stages.json');sr=next(r for r in stages if r['stage_id']=='build_multiplex_graph_diffusion');cfg=sr['resolved']['spec']['config'];save(out/'accepted_grn_producer.json',sr)
    # Resolve the actual GRN producer's PPI pointer to the producing run, rather
    # than assuming the most recent spectral cache was the one it consumed.
    pointer=sr['resolved']['inputs']['ppi_spectral']['pointer'];loc=pointer['stored_at']
    from google.cloud import storage
    import yaml
    key='/'.join((loc['prefix'],loc['owner'],loc['workspace'],loc['revision'],loc['path']))
    raw=storage.Client().bucket(loc['bucket']).blob(key).download_as_bytes()
    if hashlib.sha256(raw).hexdigest()!=pointer['sha256']:raise ValueError('GRN input pointer checksum')
    resolved_pointer=yaml.safe_load(raw);save(out/'accepted_grn_ppi_pointer.json',resolved_pointer)
    ppi_stage=next(r for r in stages if r['stage_id']=='compress_ppi_spectral')
    if resolved_pointer['run']['sha256']!=ppi_stage['run_ref']['sha256']:raise ValueError('PPI producer lineage is not the recovered producer')
    ps=inputs.array('compress_ppi_spectral','ppi_spectral');gs=inputs.array('build_gene_family');js=inputs.array('build_joung_tfatlas');cached=inputs.array('build_multiplex_graph_diffusion','ppr_src');ids=ps['hgnc_ids']
    for z in (gs,js,cached):np.testing.assert_array_equal(z['hgnc_ids'],ids)
    catalog=read(inputs.get('build_k562_gene_catalog','gene_catalog'));symbols=np.array([g['symbol'] for g in catalog['genes']])
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.set_float32_matmul_precision('highest')
    # This NumPy GEMM is exactly what the actual pinned stage performs.
    k=ps['E']@ps['E'].T;g=np.abs(js['E']).astype(np.float32);kt=torch.from_numpy(k).cuda();gt=torch.from_numpy(g).cuda()
    joint=diff.build_multiplex_adjacency(kt,gt,beta=cfg['multiplex_beta']);degree=joint.sum(1,keepdim=True);m=torch.where(degree>0,joint/degree.clamp(min=1.),torch.zeros_like(joint));ma=m.cpu().numpy()
    restart=diff.compute_homology_restart_matrix(gs['E'],gt.sum(1)==0,top_k=10,device='cuda')
    dense=diff.compute_closed_form_ppr(joint,alpha=cfg['alpha'],n_iters=cfg['n_iters'],restart_matrix=restart)
    emb=diff.randomized_svd_projection(dense,dim=cfg['svd_dim']);rep=compare(emb,cached['E'])
    np.savez_compressed(out/'accepted_grn_replay.npz',E=emb,hgnc_ids=ids)
    flow=(dense-cfg['alpha']*restart).cpu().numpy();no_flow=cfg['alpha']*restart
    zero_emb=diff.randomized_svd_projection(no_flow,dim=cfg['svd_dim'])
    n=len(ids);positive_grn_rows=np.flatnonzero(g.sum(1)>0);de=ps['E'].astype(float);colsum=de.sum(0);offsum=de@colsum-(de*de).sum(1)
    actual=inputs.array('build_ppi_union','ppi_union')['E'];physical=np.zeros((n,n),np.float32)
    for i in range(6):physical=np.maximum(physical,(actual[:,i*n:(i+1)*n]>0).astype(np.float32))
    np.fill_diagonal(physical,0)
    # Counterfactual is topology-only: no output feature or trained model is promoted.
    nonneg_joint=diff.build_multiplex_adjacency(torch.from_numpy(physical).cuda(),gt,beta=cfg['multiplex_beta']);dd=nonneg_joint.sum(1,keepdim=True)
    physical_m=torch.where(dd>0,nonneg_joint/dd.clamp(min=1.),torch.zeros_like(nonneg_joint)).cpu().numpy()
    report={'producer_run':sr['run_ref']['stored_at']['path'],'producer_config':cfg,'actual_ppi_pointer_verified':True,'accepted_ppr_sha256':inputs.used['build_multiplex_graph_diffusion/ppr_src']['identity']['sha256'],'accepted_vs_replay':rep,'raw_grn':transition_report(g,symbols),'signed_gram_transition':transition_report(ma,symbols),'regulatory_sources_removed_by_gate':int(np.sum((g.sum(1)>0)&(np.count_nonzero(ma,axis=1)==0))),'column_centering_max_abs_sum':float(np.abs(colsum).max()),'gram_row_sum_range': [float(k.sum(1).min()),float(k.sum(1).max())],'gram_diagonal_median':float(np.median(k.diagonal())),'offdiagonal_negative_rows_float64':int(np.sum(offsum<0)),'centered_identity_residual_relative':float(np.linalg.norm(de@colsum)/max(np.linalg.norm((de*de).sum(1)),1e-30)), 'diffusion_vs_restart_only_relative_frobenius':float(np.linalg.norm(flow)/np.linalg.norm(dense.cpu().numpy())), 'ppr_rows_exactly_equal_alpha_restart':int(np.sum(np.all(flow==0,axis=1))), 'restart_only_embedding_gram_relative_difference':float(np.linalg.norm(emb@emb.T-zero_emb@zero_emb.T)/np.linalg.norm(emb@emb.T)),'actual_ppi_edges_counterfactual':transition_report(physical_m,symbols),'counterfactual_is_not_trained_or_promoted':True}
    with np.load(V2/'ppi_spectral.npz') as z:ee=z['E'].copy()
    expanded_m=sp.load_npz(V2/'ppr_transition.npz');expanded_r=sp.load_npz(V2/'ppr_restart.npz')
    e64=ee.astype(float);sum64=e64.sum(0);off64=e64@sum64-np.sum(e64*e64,1)
    exmeta=read(V2/'grn_ppr_src.json');report['expanded']={**exmeta,'actual_saved_active_outgoing_rows':int(np.count_nonzero(np.diff(expanded_m.indptr))),'offdiagonal_negative_rows_float64':int(np.sum(off64<0)),'gram_centering_relative_residual':float(np.linalg.norm(e64@sum64)/np.linalg.norm(np.sum(e64*e64,1))),'restart_rows':expanded_r.shape[0]}
    save(out/'grn_root_cause.json',report);emit('GRN_ROOT_CAUSE',report)
    del kt,gt,joint,m,restart,dense;gc.collect();torch.cuda.empty_cache()


def audit_ppi(out,inputs,inter):
    from rico.experiments.graph_context_cloud_features import project_operator
    from rico.hashing import array_bytes_sha256
    z=inputs.array('build_ppi_union','ppi_union');meta=read(inputs.get('build_ppi_union','metadata'));reference=inputs.array('compress_ppi_spectral','ppi_spectral')
    stages=read(REC/'resolved_stages.json');sr=next(r for r in stages if r['stage_id']=='compress_ppi_spectral');cfg=inter.CompressionConfig.model_validate(sr['resolved']['spec']['config'])
    union=inter.UnionResult(z['E'],z['mask'],tuple(z['hgnc_ids']),meta,());rebuilt=inter.compress_ppi_spectral(union,cfg)
    # Compare algorithms on the UNCHANGED source matrix, before expansion/mapping.
    x=z['E'][z['mask']].copy();x-=x.mean(0,keepdims=True);xt=torch.from_numpy(x).cuda()
    custom=project_operator(lambda a:xt@a,lambda a:xt.T@a,x.shape,128,0,7,10);original=rebuilt.matrix[z['mask']];u,_,vt=np.linalg.svd(custom.T@original,full_matrices=False);aligned=custom@(u@vt)
    repro=compare(rebuilt.matrix,reference['E']);gramdiff=float(np.linalg.norm(custom@custom.T-original@original.T)/np.linalg.norm(original@original.T))
    report={'producer_config':cfg.model_dump(),'source_matrix_sha256':inputs.used['build_ppi_union/ppi_union']['identity']['sha256'],'recorded_matrix_array_hash_matches':array_bytes_sha256(z['E'])==meta['matrix_sha256'],'recorded_compressed_sha256':inputs.used['compress_ppi_spectral/ppi_spectral']['identity']['sha256'],'recorded_sklearn_version':next(x['version'] for x in sr['resolved']['completion']['env']['python_env']['distributions'] if x['name']=='scikit-learn'),'current_sklearn_version':sklearn.__version__,'pinned_producer_replay':repro,'custom_algorithm_on_same_input':compare(custom,original),'custom_after_orthogonal_alignment':compare(aligned,original),'custom_gram_relative_difference':gramdiff,'scope':'compression producer replay from its recorded uncompressed source; raw ingestion checked separately'}
    np.savez_compressed(out/'ppi_producer_replay.npz',E=rebuilt.matrix,mask=rebuilt.mask,hgnc_ids=z['hgnc_ids']);save(out/'ppi_replay.json',report);emit('PPI_PRODUCER_REPLAY',report)
    del xt;gc.collect();torch.cuda.empty_cache()


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    inputs=Inputs(out);inter,diff=modules(out);start=time.time()
    audit_grn(out,inputs,diff);audit_ppi(out,inputs,inter)
    save(out/'initial_audit_receipt.json',{'run_id':os.environ.get('GITHUB_RUN_ID'),'commit':os.environ.get('GITHUB_SHA'),'code_sha256':sha(Path(__file__)),'seconds':time.time()-start,'python':platform.python_version(),'numpy':np.__version__,'torch':torch.__version__,'hold_responses_read':False,'models_changed':False,'outputs':{p.name:sha(p) for p in out.iterdir() if p.is_file() and p.suffix!='.log'}})

if __name__=='__main__':main()
