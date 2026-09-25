"""Freeze a pure node-universe contrast without inventing absent prior rows.

Retain the historical perturbation-to-perturbation block exactly. Re-parsing
external identifiers is separately reported, not silently folded into expansion.
No model is trained until compatible descriptor rows exist for additional nodes.
"""
from __future__ import annotations
import argparse
import json
import os
import shutil
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from rico.experiments import asymmetric_family64_oof as base

SOURCE=base.EXP/'graph_context_universe_stream/36093889819'
CACHE=base.EXP/'graph_context_universe_raw_sources'


def run(out:Path):
    out.mkdir(parents=True,exist_ok=True)
    if (out/'boundary_report.json').exists():raise FileExistsError('existing boundary report')
    source=json.loads((SOURCE/'universe_report.json').read_text())
    receipt=json.loads((SOURCE/'artifact_receipt.json').read_text())
    for name,h in receipt['outputs'].items():
        if base.sha(SOURCE/name)!=h:raise ValueError('source artifact changed: '+name)
    a=sp.load_npz(SOURCE/'ppi_context_one_hop.npz').tocsr()
    old=sp.load_npz(SOURCE/'ppi_original.npz').tocsr()
    n=old.shape[0];reparsed=a[:n,:n].tocsr();common=reparsed.multiply(old)
    missing=old-common;missing.eliminate_zeros()
    added=reparsed-common;added.eliminate_zeros()
    # Only new-node incident edges differ in the primary expansion contrast.
    matched=sp.bmat([[old,a[:n,n:]],[a[n:,:n],a[n:,n:]]],format='csr',dtype=np.float32)
    matched.sum_duplicates();matched.data[:]=1.;matched.sort_indices()
    assert (matched[:n,:n]!=old).nnz==0 and (matched!=matched.T).nnz==0
    assert np.count_nonzero(matched.diagonal())==0
    sp.save_npz(out/'ppi_expanded_old_block_preserved.npz',matched)
    sp.save_npz(out/'reparse_removed_target_edges.npz',missing)
    sp.save_npz(out/'reparse_added_target_edges.npz',added)
    with np.load(SOURCE/'node_axes.npz',allow_pickle=False) as z:
        ids=z['context_hgnc_ids'].astype(str);symbols=z['context_symbols'].astype(str)
    np.savez_compressed(out/'context_axis.npz',hgnc_ids=ids,symbols=symbols,target_rows=np.arange(n,dtype=np.int64))
    assert len(set(ids))==matched.shape[0]
    coverage_intersection=set(ids)
    for row in source['feature_coverage']:
        path=Path(row['path'])
        assert base.sha(path)==row['sha256']
        with np.load(path,allow_pickle=False) as z:coverage_intersection.intersection_update(z['hgnc_ids'].astype(str))
    extra=set(ids[n:]);extra_covered=sorted(extra&coverage_intersection)
    report={'run_id':os.environ.get('GITHUB_RUN_ID'),'source_run':'36093889819','target_nodes':n,
        'expanded_nodes':matched.shape[0],'additional_nodes':matched.shape[0]-n,
        'original_edges':old.nnz//2,'reparsed_context_edges':a.nnz//2,'matched_expanded_edges':matched.nnz//2,
        'reparse_removed_target_edges':missing.nnz//2,'reparse_added_target_edges':added.nnz//2,
        'old_induced_block_exact':True,'target_to_additional_edges':matched[:n,n:].nnz,
        'targets_with_additional_neighbor':int(np.sum(np.diff(matched[:n,n:].indptr)>0)),
        'isolated_original_targets':int(np.sum(np.diff(old.indptr)==0)),
        'isolated_expanded_targets':int(np.sum(np.diff(matched.indptr)[:n]==0)),
        'fully_cached_additional_nodes':len(extra_covered),'four_prior_feature_coverage':source['feature_coverage'],
        'raw_uniprot_any_accession_coverage_extra':source['extra_nodes_with_original_uniprot_annotations'],
        'prediction_ablation_complete':False,'new_hold_pd':None,'models_trained':0,
        'reason':'No additional node has a row in the frozen four-prior descriptor contract. Expanded compatible feature construction is still required.',
        'raw_uniprot_qualification':'Any original UniProt accession overlap is not proof of complete modality coverage or a compatible assembled feature row.',
        'topology_qualification':'Inherited source parser and original lookup priorities retained. APID yielded zero resolved edges under that parser. Graph counts do not certify every protein-to-gene mapping.',
        'model_comparison_guard':'Do not zero-fill additional rows, substitute neighbor-imputed features, or recompute old spectral/PPR coordinates silently.',
        'accepted_artifacts_modified':False,'hold_truth_arrays_decoded':0}
    base.save_json(out/'boundary_report.json',report)
    # These files were downloaded into this new experiment's cache, are addressed
    # by verified immutable source hashes, and are not accepted model inputs.
    # Reclaim only exact, verified copies of large sources; preserve user runs.
    restored=json.loads((SOURCE/'restored_sources.json').read_text())
    before=shutil.disk_usage(CACHE).free;removed=[];seen=set()
    for row in restored:
        p=Path(row['path']);identity=row['identity']
        if row['mode']!='verified_local' or identity['bytes']<50_000_000:continue
        if str(p) in seen:continue
        seen.add(str(p))
        if p.parent.parent!=CACHE or p.parent.name!=identity['sha256']:
            raise ValueError('cache cleanup escaped exact experiment cache')
        if p.exists():
            if p.stat().st_size!=identity['bytes'] or base.sha(p)!=identity['sha256']:
                raise ValueError('cache source changed; refusing cleanup')
            p.unlink();removed.append({'path':str(p),'bytes':identity['bytes'],'sha256':identity['sha256'],'location':row['location']})
    cleanup={'scope':str(CACHE),'free_before':before,'free_after':shutil.disk_usage(CACHE).free,
             'reclaimed_exact_source_bytes':sum(r['bytes'] for r in removed),'removed_download_copies':removed,
             'existing_runs_deleted':False,'accepted_inputs_deleted':False,'cloud_sources_unchanged':True}
    base.save_json(out/'cache_reclamation_receipt.json',cleanup)
    base.save_json(out/'verified_receipt.json',{'status':'prepared_boundary_verified_not_a_model_result',
        'source_receipt_sha256':base.sha(SOURCE/'artifact_receipt.json'),'code_sha256':base.sha(Path(__file__)),
        'outputs':{p.name:base.sha(p) for p in out.iterdir() if p.is_file() and p.suffix!='.log'},
        'prediction_ablation_complete':False,'new_hold_pd':None})
    base.log('CONTEXT_BOUNDARY',report)
    base.log('CONTEXT_CACHE_RECLAIMED',{k:v for k,v in cleanup.items() if k!='removed_download_copies'})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.output)
