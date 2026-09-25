"""Replay pinned interaction parsers on both identity universes with source-row evidence."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import csv
import gc
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import time
import numpy as np
import scipy.sparse as sp
from google.cloud import storage
from rico.domain.identifiers import UniProtFeatureRequestManifest
from rico.identifiers import load_gene_catalog
from rico.experiments.prior_root_cause_audit import Inputs, REC, V1, V2, sha, save, read, emit, modules, compare

STAGES={'biogrid':'download_biogrid_organism_archive','intact':'download_intact_micluster','huri':'download_huri_interactions','apid':'download_apid_interactions','complex_portal':'download_complex_portal_human_complexes','comppi_interactions':'download_comppi_interactions_interactions'}


def pairs(a,b,n=2057):
    ok=(a>=0)&(b>=0)&(a<n)&(b<n)&(a!=b)
    return set(zip(np.minimum(a[ok],b[ok]).tolist(),np.maximum(a[ok],b[ok]).tolist()))


def edge_arrays(edges):
    return {'raw_record_id':np.fromiter((e.raw_record_id for e in edges),np.int64,count=len(edges)), 'row_a':np.fromiter((e.row_a for e in edges),np.int32,count=len(edges)), 'row_b':np.fromiter((e.row_b for e in edges),np.int32,count=len(edges)), 'weight':np.fromiter((e.weight for e in edges),np.float32,count=len(edges)), 'degree_weight':np.fromiter((e.degree_weight for e in edges),np.float32,count=len(edges))}


class HashingReader(io.RawIOBase):
    def __init__(self,raw):self.raw=raw;self.h=hashlib.sha256();self.count=0
    def readable(self):return True
    def readinto(self,b):
        chunk=self.raw.read(len(b));b[:len(chunk)]=chunk;self.h.update(chunk);self.count+=len(chunk);return len(chunk)


def source_path(inputs,stage,out):
    try:return inputs.get(stage),None
    except FileNotFoundError:
        r=next(r for r in inputs.records if r['stage_id']==stage and r['name']=='source')
        loc=r['location'];key='/'.join((loc['prefix'],loc['owner'],loc['workspace'],loc['revision'],loc['path']))
        blob=storage.Client().bucket(loc['bucket']).blob(key)
        if r['identity']['bytes']>300_000_000:return None,(blob,r)
        p=out/'raw'/r['identity']['sha256']/Path(r['identity']['path']).name;p.parent.mkdir(parents=True,exist_ok=True)
        blob.download_to_filename(str(p))
        if p.stat().st_size!=r['identity']['bytes'] or sha(p)!=r['identity']['sha256']:raise ValueError('restored source hash')
        inputs.used[stage+'/source']={**r,'actual_local':str(p)};save(out/'inputs.json',inputs.used);return p,None


def first_hit(inter,fields,lookup):
    for col,value in fields:
        for t in inter._tokens(value):
            if t in lookup:return {'field':col,'token':t,'row':int(lookup[t])}
    return None


def main(out):
    out.mkdir(parents=True,exist_ok=True);start=time.time();inputs=Inputs(out);inter,_=modules(out)
    old=load_gene_catalog(inputs.get('build_k562_gene_catalog','gene_catalog'));full=load_gene_catalog(V2/'full_catalog.json');context=load_gene_catalog(V2/'context_catalog.json')
    osym,oens=inter._lookups(old);nsym,nens=inter._lookups(full)
    requests=UniProtFeatureRequestManifest.model_validate_json(inputs.get('build_k562_gene_catalog','uniprot_request_manifest').read_bytes());oacc=inter._accession_lookup(old,requests)
    docs={d['hgnc_id']:d for d in read(inputs.get('download_hgnc_complete_set'))['response']['docs']};owners=defaultdict(set)
    for i,g in enumerate(full.genes):
        if g.biotype=='gene with protein product':
            for a in docs.get(g.hgnc_id,{}).get('uniprot_ids',[]):owners[a.upper()].add(i)
    nacc={a:next(iter(ix)) for a,ix in owners.items() if len(ix)==1}
    changed_keys=[{'key':k,'old_row':v,'new_row':nsym.get(k)} for k,v in osym.items() if nsym.get(k)!=v]
    changed_acc=[{'key':k,'old_row':v,'new_row':nacc.get(k)} for k,v in oacc.items() if nacc.get(k)!=v]
    archived=inputs.array('build_ppi_union','edges');reference=inputs.array('build_ppi_union','ppi_union')
    all_old=pairs(archived['row_a'],archived['row_b']);restricted=sp.load_npz(V2/'restricted_graph.npz').tocoo();all_new=pairs(restricted.row,restricted.col)
    lost=all_old-all_new;gained=all_new-all_old;save(out/'mapping_keys.json',{'changed_original_symbol_keys':changed_keys,'changed_original_accession_keys':changed_acc,'additional_symbol_keys':len(set(nsym)-set(osym))})
    evidence=[];provider_rows=[];matrices=[];presences=[];degrees=[];explained=set();n=2057
    for si,name in enumerate(inter.INTERACTION_SOURCES):
        path,remote=source_path(inputs,STAGES[name],out);oc=inter._ParserContext(name,si,osym,oens,oacc);nc=inter._ParserContext(name,si,nsym,nens,nacc);oe=[];ne=[];sample_rows={};old_record_set=set()
        ix=archived['source_index']==si
        for record,a,b in zip(archived['raw_record_id'][ix],archived['row_a'][ix],archived['row_b'][ix]):
            if (min(int(a),int(b)),max(int(a),int(b))) in lost:old_record_set.add(int(record))
        stream_receipt=None
        if name=='biogrid':
            oe,count=inter._parse_tabular(path,oc);ne,count2=inter._parse_tabular(path,nc);assert count==count2
        else:
            if remote:
                blob,r=remote;binary=blob.open('rb',chunk_size=8<<20);hr=HashingReader(binary);stream=io.TextIOWrapper(io.BufferedReader(hr,buffer_size=1<<20),encoding='utf-8')
            else:stream=(gzip.open(path,'rt',encoding='utf-8') if name.startswith('comppi_') else path.open('rt',encoding='utf-8'))
            try:
                reader=csv.reader(stream,delimiter='\t')
                if name in ('apid','comppi_interactions'):next(reader,None)
                count=0
                for count,row in enumerate(reader,1):
                    inter._append_tabular_row(oe,oc,count,row);inter._append_tabular_row(ne,nc,count,row)
                    if count in old_record_set:sample_rows[count]=row
                if remote:
                    if hr.h.hexdigest()!=r['identity']['sha256'] or hr.count!=r['identity']['bytes']:raise ValueError('full streamed source mismatch')
                    stream_receipt={'bytes':hr.count,'sha256':hr.h.hexdigest(),'location':r['location']};inputs.used[STAGES[name]+'/source']={**r,'stream_verified':True};save(out/'inputs.json',inputs.used)
            finally:
                stream.close()
                if remote:binary.close()
        aa=edge_arrays(oe);nn=edge_arrays(ne)
        for key in aa:np.testing.assert_array_equal(aa[key],archived[key][ix],err_msg=name+'/'+key)
        with np.load(V1/f'edges_{si}.npz') as built:
            for a,b in [('row_a','a'),('row_b','b'),('weight','w'),('degree_weight','dw')]:np.testing.assert_array_equal(nn[a],built[b],err_msg='expanded parser replay '+name+'/'+a)
        adj=np.zeros((n,n),np.float32);presence=np.zeros(n,np.float32);degree=np.zeros(n,np.float32)
        for e in oe:
            for i in (e.row_a,e.row_b):
                if i>=0:presence[i]=1.;degree[i]+=e.degree_weight
            if e.row_a>=0 and e.row_b>=0 and e.row_a!=e.row_b:adj[e.row_a,e.row_b]+=e.weight;adj[e.row_b,e.row_a]+=e.weight
        matrices.append(adj);presences.append(presence[:,None]);degrees.append(np.log1p(degree)[:,None])
        byrecord=defaultdict(list)
        for e in ne:
            if e.raw_record_id in old_record_set:byrecord[e.raw_record_id].append(e)
        for e in oe:
            pair=(min(e.row_a,e.row_b),max(e.row_a,e.row_b))
            if pair not in lost:continue
            alternatives=byrecord[e.raw_record_id];raw=sample_rows.get(e.raw_record_id,[])
            target_pairs={(min(x.row_a,x.row_b),max(x.row_a,x.row_b)) for x in alternatives if 0<=x.row_a<n and 0<=x.row_b<n}
            if pair in target_pairs:raise ValueError('lost edge still supplied by same record')
            trace={}
            if name in ('intact','apid','comppi_interactions') and raw:
                columns={'intact':([0,2,4],[1,3,5]),'apid':([4,2],[5,3]),'comppi_interactions':([0,2],[4,6])}[name]
                for endpoint,cols in zip(('a','b'),columns):trace[endpoint]={'old_symbol_hit':first_hit(inter,[(c,raw[c]) for c in cols],osym),'new_symbol_hit':first_hit(inter,[(c,raw[c]) for c in cols],nsym)}
            explanation='newly_resolved_earlier_symbol_field' if any(v['old_symbol_hit'] and v['new_symbol_hit'] and v['old_symbol_hit']['row']!=v['new_symbol_hit']['row'] and v['new_symbol_hit']['token'] not in osym for v in trace.values()) else 'other_identifier_resolution_change'
            item={'source':name,'raw_record_id':e.raw_record_id,'lost_pair_rows':list(pair),'lost_pair_genes':[old.genes[i].symbol for i in pair],'new_endpoints':[{'a':full.genes[x.row_a].symbol if x.row_a>=0 else None,'b':full.genes[x.row_b].symbol if x.row_b>=0 else None} for x in alternatives], 'resolution':trace,'cause':explanation,'raw_fields':raw[:17]}
            evidence.append(item);explained.add(pair)
        prow={'source':name,'raw_rows':count,'old_records':len(oe),'expanded_records':len(ne),'cloud_edge_archive_exact':True,'expanded_cached_edge_arrays_exact':True,'lost_union_edges_supported':len(pairs(aa['row_a'],aa['row_b'])&lost),'source_stream':stream_receipt}
        provider_rows.append(prow);emit('PROVIDER_LINEAGE_REPLAY',prow);save(out/'edge_change_evidence.json',evidence);save(out/'provider_progress.json',provider_rows);del oe,ne,aa,nn,byrecord;gc.collect()
    locpath,_=source_path(inputs,'download_comppi_localizations_localizations',out);loc,count=inter._build_localization_matrix(locpath,osym,n);rebuilt=np.concatenate([*matrices,*presences,*degrees,loc],axis=1)
    np.testing.assert_array_equal(rebuilt,reference['E']);np.testing.assert_array_equal(np.any(rebuilt!=0,1),reference['mask'])
    if explained!=lost:raise ValueError('unexplained changed edges')
    bycause=defaultdict(set)
    for e in evidence:bycause[e['cause']].add(tuple(e['lost_pair_rows']))
    report={'run_id':os.environ.get('GITHUB_RUN_ID'),'old_unique_edges':len(all_old),'expanded_induced_unique_edges':len(all_new),'lost_edges':len(lost),'gained_edges':len(gained),'all_lost_edges_traced_to_raw_records':len(explained),'evidence_records':len(evidence),'lost_edges_by_cause':{k:len(v) for k,v in bycause.items()},'original_symbol_mapping_keys_changed':len(changed_keys),'original_accession_mapping_keys_changed':len(changed_acc),'raw_to_union_matrix_replay':compare(rebuilt,reference['E']),'providers':provider_rows,'seconds':time.time()-start,'hold_truth_read':False,'models_changed':False,'biological_correctness_qualification':'Exact source-field attribution establishes why mappings differ, not that every first-match mapping is biologically valid.'}
    save(out/'edge_root_cause.json',report);emit('PPI_EDGE_ROOT_CAUSE',report)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);main(p.parse_args().output)
