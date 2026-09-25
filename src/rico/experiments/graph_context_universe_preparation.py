"""Restore original scientific sources and build a sparse, named context universe.

No imputation of absent node descriptors; no query response labels are loaded.
This preparatory stage refuses to label a graph with missing four-prior rows as
ready for the promised fixed-feature node-universe model comparison.
"""
from __future__ import annotations
import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from viper.gcs import GcsProvider
from viper.references import GcsFileRef, SnapshotFileRef
from rico.experiments import asymmetric_family64_oof as base
from rico.experiments import asymmetric_ppi_soft_bias as prior
from rico.experiments.graph_context_source_resolution import BUCKET, digest
from rico.priors import interactions as inter

RESOLVED=base.EXP/'graph_context_source_resolution/36093557632/resolved_sources.json'
CACHE=base.EXP/'graph_context_universe_raw_sources'


def restore_sources(out:Path)->dict:
    rows=json.loads(RESOLVED.read_text());CACHE.mkdir(parents=True,exist_ok=True)
    provider=GcsProvider(CACHE,BUCKET)
    paths={};receipt=[]
    for row in rows:
        artifact=row['stage']['artifacts'][row['artifact']['artifact_name']]
        if artifact['kind']!='file':raise ValueError('expected scientific file source')
        identity=artifact['file'];loc=dict(row['stage_snapshot'])
        if loc['kind']=='viper_cloud':loc.update(kind='gcs',bucket=BUCKET,prefix='viper')
        loc['path']=identity['path'];target=CACHE/identity['sha256']/Path(identity['path']).name
        if target.exists():
            if target.stat().st_size!=identity['bytes'] or digest(target)!=identity['sha256']:
                raise ValueError('existing source checksum mismatch')
        else:
            provider.fetch_to_path(GcsFileRef.model_validate(loc),SnapshotFileRef.model_validate(identity),target)
        key=row['group']+'/'+row['name'];paths[key]=str(target)
        receipt.append({'key':key,'path':str(target),'identity':identity,'location':loc})
        print('CONTEXT_SOURCE_READY',json.dumps({'key':key,'bytes':identity['bytes'],'sha256':identity['sha256']}),flush=True)
    base.save_json(out/'restored_sources.json',receipt)
    return paths


def build(out:Path)->None:
    out.mkdir(parents=True,exist_ok=True)
    if (out/'universe_report.json').exists():raise FileExistsError('preparation already complete')
    paths=restore_sources(out)
    catalog_path=base.PROD/'inputs/regenerated/gene_catalog.json'
    catalog=base.load_gene_catalog(catalog_path);oldids=[g.hgnc_id for g in catalog.genes];nold=len(oldids)
    if nold!=2057 or base.sha(catalog_path)!='5b7aa2c922f5bb46eceb9dafc02621d0c4170b1f2dc16d0ad5c57a62dd4786c2':
        raise ValueError('catalog drift')
    doc=json.loads(Path(paths['gene_family/hgnc_complete_set']).read_text())['response']['docs']
    oldset=set(oldids);extra=sorted((d for d in doc if d['hgnc_id'] not in oldset and d.get('status')=='Approved'),key=lambda d:d['hgnc_id'])
    ids=np.array(oldids+[d['hgnc_id'] for d in extra]);symbols_axis=np.array([g.symbol for g in catalog.genes]+[d['symbol'] for d in extra])
    if len(set(ids))!=len(ids):raise ValueError('duplicate HGNC IDs')
    symbols,ensembl=inter._lookups(catalog)
    candidates=defaultdict(set);ens_candidates=defaultdict(set)
    for i,d in enumerate(extra,nold):
        for term in (d['symbol'],*d.get('alias_symbol',[]),*d.get('prev_symbol',[])):
            candidates[str(term).casefold()].add(i)
        if d.get('ensembl_gene_id'):ens_candidates[d['ensembl_gene_id']].add(i)
    original_key_collisions=sum(k in symbols for k in candidates)
    ambiguous_aliases=sum(len(v)!=1 for v in candidates.values())
    # Legacy lookup priorities are held fixed for original genes. Outside aliases
    # are admitted only when unambiguous; no source row gets an anonymous node.
    for k,v in candidates.items():
        if k not in symbols and len(v)==1:symbols[k]=next(iter(v))
    for k,v in ens_candidates.items():
        if k not in ensembl and len(v)==1:ensembl[k]=next(iter(v))
    aa=[];bb=[];ss=[];source_counts=[]
    for si,name in enumerate(inter.INTERACTION_SOURCES):
        ctx=inter._ParserContext(name,si,symbols,ensembl)
        edges,read=inter._parse_tabular(Path(paths['ppi/'+name]),ctx)
        valid=[e for e in edges if e.row_a>=0 and e.row_b>=0 and e.row_a!=e.row_b]
        a=np.fromiter((e.row_a for e in valid),dtype=np.int32,count=len(valid));b=np.fromiter((e.row_b for e in valid),dtype=np.int32,count=len(valid))
        aa.append(a);bb.append(b);ss.append(np.full(len(a),si,dtype=np.int8))
        row={'source':name,'raw_rows_read':read,'records_with_resolved_endpoint':len(edges),'both_resolved_nonself':len(valid),
             'target_context_records':int(np.sum(((a<nold)&(b>=nold))|((b<nold)&(a>=nold))))}
        source_counts.append(row);print('CONTEXT_SOURCE_PARSED',json.dumps(row),flush=True)
        del edges,valid
    a=np.concatenate(aa);b=np.concatenate(bb);source=np.concatenate(ss)
    adj=sp.csr_matrix((np.ones(2*len(a),dtype=np.uint8),(np.r_[a,b],np.r_[b,a])),shape=(len(ids),len(ids)))
    # Avoid uint8 duplicate-sum overflow by converting the source records to bool
    # before duplicate collapse through a floating-point CSR construction.
    adj=sp.csr_matrix((np.ones(2*len(a),dtype=np.float32),(np.r_[a,b],np.r_[b,a])),shape=(len(ids),len(ids)))
    adj.sum_duplicates();adj.data[:]=1.;adj.setdiag(0);adj.eliminate_zeros();adj.sort_indices()
    if (adj!=adj.T).nnz:raise ValueError('asymmetric union')
    v=np.unique(np.r_[np.arange(nold),adj[:nold].indices]);sub=adj[v][:,v].tocsr()
    with np.load(prior.EDGE,allow_pickle=False) as z:
        oa,ob=z['row_a'].astype(int),z['row_b'].astype(int)
    valid=(oa>=0)&(ob>=0)&(oa<nold)&(ob<nold)&(oa!=ob)
    old=sp.csr_matrix((np.ones(2*valid.sum()),(np.r_[oa[valid],ob[valid]],np.r_[ob[valid],oa[valid]])),shape=(nold,nold));old.data[:]=1.
    old=old.astype(np.float32);old.sort_indices()
    diff=(old!=sub[:nold,:nold]).nnz
    sp.save_npz(out/'ppi_full_resolved.npz',adj)
    sp.save_npz(out/'ppi_context_one_hop.npz',sub)
    sp.save_npz(out/'ppi_original.npz',old)
    np.savez_compressed(out/'node_axes.npz',full_hgnc_ids=ids,full_symbols=symbols_axis,context_rows=v,context_hgnc_ids=ids[v],context_symbols=symbols_axis[v],target_rows=np.arange(nold))
    np.savez_compressed(out/'source_edges.npz',row_a=a,row_b=b,source_index=source)
    extraids=set(ids[v[nold:]])
    coverage=[]
    feature_paths={n:base.PROD/'inputs/regenerated/priors'/f'{n}.npz' for n in base.NAMES}
    feature_paths['grn_ppr_src']=Path('/home/machina/rico-fullstack-controlstate-ablation/correct_0580_shared/grn_ppr_src.npz')
    for name,p in feature_paths.items():
        with np.load(p,allow_pickle=False) as z:
            axis=z['hgnc_ids'].astype(str);e=z['E'];mask=z['mask'];known=set(axis)
            row={'prior':name,'path':str(p),'sha256':base.sha(p),'shape':list(e.shape),'nonzero_mask_rows':int(mask.sum()),'additional_context_rows_present':len(extraids&known),'additional_context_rows_absent':len(extraids-known)}
        coverage.append(row)
    # Quantify raw annotation coverage separately from existing descriptor coverage.
    accessions=set()
    for key,p in paths.items():
        if key.startswith('gene_family/response_chunk_'):
            with Path(p).open() as f:
                reader=csv.DictReader(f,delimiter='\t')
                for r in reader:
                    first=next(iter(r.values()))
                    if first:accessions.add(first)
    doc_by_id={d['hgnc_id']:d for d in doc}
    annotated_extra=sum(bool(set(doc_by_id.get(g,{}).get('uniprot_ids',[]))&accessions) for g in extraids)
    target_context_degree=np.asarray(sub[:nold,nold:].sum(1)).ravel()
    report={'run_id':os.environ.get('GITHUB_RUN_ID'),'status':'graph_prepared_feature_extension_required',
        'target_nodes':nold,'full_resolved_hgnc_nodes':len(ids),'context_nodes':len(v),'additional_context_nodes':len(v)-nold,
        'context_edges':sub.nnz//2,'full_resolved_edges':adj.nnz//2,'original_edges':old.nnz//2,
        'original_induced_edge_symmetric_difference':diff//2,
        'targets_with_additional_neighbor':int(np.sum(target_context_degree>0)),
        'mean_additional_neighbors_per_target':float(target_context_degree.mean()),
        'feature_coverage':coverage,'extra_nodes_with_original_uniprot_annotations':annotated_extra,
        'extra_nodes_without_original_uniprot_annotations':len(extraids)-annotated_extra,
        'identifier_policy':'original lookup priorities preserved; new aliases only if unambiguous; canonical HGNC node axis; original mapping not globally repaired',
        'original_key_collisions_excluded':original_key_collisions,'ambiguous_extra_aliases_excluded':ambiguous_aliases,
        'source_counts':source_counts,'hold_response_arrays_decoded':0,'model_training_performed':False,'hold_pd':None,
        'model_comparison_ready':False,'missing_feature_rows_zero_filled':False,'accepted_artifacts_modified':False,
        'qualification':'Full graph source bytes restored and re-parsed, but all four existing prior matrices have only perturbation rows. No unseen node features have been inferred or silently padded. The larger graph alone is not a completed fixed-feature prediction ablation.'}
    base.save_json(out/'universe_report.json',report)
    base.save_json(out/'artifact_receipt.json',{'code_sha256':base.sha(Path(__file__)),'source_resolution_sha256':base.sha(RESOLVED),'outputs':{p.name:base.sha(p) for p in out.iterdir() if p.is_file() and p.suffix!='.log'}})
    print('CONTEXT_UNIVERSE_REPORT',json.dumps(report),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();build(a.output)
