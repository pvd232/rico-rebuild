"""Extend intrinsic columns exactly; rebuild graph-derived coordinates explicitly."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re
import shutil
from xml.etree import ElementTree as ET
import numpy as np
import torch
from rico.experiments import graph_context_cloud_features as build
from rico.identifiers import load_gene_catalog
from rico.priors.uniprot import read_uniprot_feature_rows

V1=build.ROOT/'graph_context_cloud_features/authoritative_v1'
V2=build.ROOT/'graph_context_cloud_features/fixed_intrinsics_v1'


def family_features(out,sources,ff,context,original,docs):
    oldmeta=json.loads(sources.get('build_gene_family','metadata').read_text());columns=oldmeta['columns'];index={c:i for i,c in enumerate(columns)}
    new_snapshot=json.loads((V1/'uniprot_snapshot.json').read_text());rows={}
    for receipt in new_snapshot['receipts']:
        p=V1/'uniprot_sources'/(receipt['request_id']+'.tsv')
        if build.sha(p)!=receipt['sha256']:raise ValueError('expanded annotation snapshot drift')
        rows.update({r.accession:r for r in read_uniprot_feature_rows(p)})
    # Historical response bodies retain precedence for already-covered accessions.
    for r in sources.records:
        if r['stage_id'].startswith('download_uniprot_chunk_'):
            rows.update({x.accession:x for x in read_uniprot_feature_rows(sources.get(r['stage_id']))})
    requests=json.loads(sources.get('build_k562_gene_catalog','uniprot_request_manifest').read_text())
    accession_by_gene=build.accession_mapping(context,docs)
    accession_by_gene.update({a['hgnc_id']:tuple(a['accessions']) for a in requests['gene_accessions']})
    memberships=[];classes=[];mask=[]
    for g in context.genes:
        doc=docs.get(g.hgnc_id,{});groups=ff._string_values(doc.get('gene_group'));terms=set();features={f'HGNC_GROUP:{v}' for v in groups}
        for accession in accession_by_gene.get(g.hgnc_id,()):
            row=rows.get(accession)
            if row is None:continue
            for prefix,values in [('GOF',row.molecular_functions),('GOP',row.biological_processes),('GOC',row.cellular_components),('KW',row.keywords)]:
                terms.update(values);features.update(f'{prefix}:{v}' for v in (ff._go_ids(values) if prefix!='KW' else values))
        classes.append(ff._superclass(groups,terms));mask.append(bool(doc))
        if doc:features.add('DISAMBIG:'+str(int(hashlib.sha256(g.symbol.encode()).hexdigest()[:16],16)%2048))
        memberships.append(features)
    frequency=Counter(f for i,features in enumerate(memberships[:2057]) if mask[i] for f in features)
    x=np.zeros((len(context.genes),len(columns)),np.float32)
    for i,(features,category) in enumerate(zip(memberships,classes)):
        if not mask[i]:continue
        x[i,index['superclass:'+category]]=1
        disambiguation=sorted(f for f in features if f.startswith('DISAMBIG:') and 'feature:'+f in index)
        other=sorted((f for f in features if not f.startswith('DISAMBIG:') and 'feature:'+f in index),key=lambda f:(frequency.get(f,0),f))[:128-len(disambiguation)]
        for f in disambiguation+other:x[i,index['feature:'+f]]=1
    with np.load(sources.get('build_gene_family','prior')) as z:
        np.testing.assert_array_equal(x[:2057],z['E']);np.testing.assert_array_equal(np.asarray(mask[:2057]),z['mask'])
    ids=np.array([g.hgnc_id for g in context.genes]);np.savez_compressed(out/'gene_family.npz',E=x,mask=np.asarray(mask),hgnc_ids=ids)
    build.save(out/'gene_family.json',{'columns':columns,'frequency':dict(frequency),'shape':list(x.shape),'original_target_rows_exact':True,'old_accession_bytes_take_precedence':True,'maximum_active_per_gene':128,'external_unobserved_feature_columns_discarded_by_fixed_vocabulary':True,'historical_artifact':sources.record('build_gene_family','prior'),'new_annotation_snapshot_sha256':build.sha(V1/'uniprot_snapshot.json')})
    return x


def corum_features(out,sources,context,original,docs):
    payload=gzip.open(sources.get('download_corum_complexes'),'rb').read();root=ET.fromstring(payload)
    namespace='{http://www.w3.org/1999/02/22-rdf-syntax-ns#}';elements={}
    for e in root.iter():
        key=e.attrib.get(namespace+'ID') or e.attrib.get(namespace+'about')
        if key:elements[key.removeprefix('#')]=e
    pattern=re.compile(r'(?<![A-Z0-9])([A-Z0-9]{6,10})(?![A-Z0-9])')
    direct={k:set(pattern.findall(ET.tostring(e,encoding='unicode'))) for k,e in elements.items()}
    refs={k:{v.removeprefix('#') for n in e.iter() if (v:=n.attrib.get(namespace+'resource')) is not None} for k,e in elements.items()}
    def resolve(k,active=frozenset()):
        if k in active:return set()
        values=set(direct.get(k,()))
        for r in refs.get(k,()):values.update(resolve(r,active|{k}))
        return values
    complexes={k:resolve(k) for k,e in elements.items() if e.tag.rsplit('}',1)[-1]=='Complex'}
    req=json.loads(sources.get('build_k562_gene_catalog','uniprot_request_manifest').read_text());old_accessions={x['hgnc_id']:x['accessions'] for x in req['gene_accessions']}
    old_map={a:i for i,g in enumerate(original.genes) for a in old_accessions.get(g.hgnc_id,())}
    old_members={name:{old_map[a] for a in values if a in old_map} for name,values in complexes.items()}
    selected=sorted(((members,name) for name,members in old_members.items() if 3<=len(members)<=200),key=lambda p:(len(p[0]),p[1]))[:128]
    extras=defaultdict(set);mapping=build.accession_mapping(context,docs)
    for i,g in enumerate(context.genes[2057:],2057):
        for a in mapping.get(g.hgnc_id,()):extras[a].add(i)
    x=np.zeros((len(context.genes),128),np.float32);named=[]
    for col,(members,name) in enumerate(selected):
        expanded=set(members)
        for a in complexes[name]:expanded.update(extras.get(a,()))
        x[list(expanded),col]=1.;named.append({'column':col,'complex_id':name,'original_members':len(members),'expanded_members':len(expanded)})
    with np.load(sources.get('compress_corum','corum')) as z:np.testing.assert_array_equal(x[:2057],z['E'])
    np.savez_compressed(out/'corum.npz',E=x,mask=np.any(x!=0,axis=1),hgnc_ids=np.array([g.hgnc_id for g in context.genes]))
    build.save(out/'corum.json',{'columns':named,'original_target_rows_exact':True,'source':sources.record('download_corum_complexes'),'mapping':'preserve recorded old mapping; additional accession-to-gene memberships are one-to-many aware','additional_nonzero_rows':int(np.any(x[2057:]!=0,axis=1).sum())})


def main(out=V2):
    if (out/'feature_receipt.json').exists():return
    upstream=json.loads((V1/'feature_receipt.json').read_text())
    for rel,digest in upstream['outputs'].items():
        if build.sha(V1/rel)!=digest:raise ValueError('upstream feature artifact drift '+rel)
    out.mkdir(parents=True,exist_ok=True)
    exclude={'gene_family.npz','gene_family.json','corum.npz','corum.json','grn_ppr_src.npz','grn_ppr_src.json','feature_receipt.json','source_manifest.json','implementation_manifest.json','ppr_transition.npz','ppr_restart.npz'}
    for p in V1.iterdir():
        if p.is_file() and p.name not in exclude and p.suffix in ('.json','.npz','.npy','.txt'):shutil.copy2(p,out/p.name)
    shutil.copy2(V1/'feature_receipt.json',out/'upstream_feature_receipt.json');shutil.copy2(V1/'source_manifest.json',out/'upstream_source_manifest.json')
    shutil.copytree(V1/'uniprot_sources',out/'uniprot_sources',dirs_exist_ok=True)
    sources=build.Sources(out);ff,inter,diff=build.pinned(out);context=load_gene_catalog(out/'context_catalog.json');original=load_gene_catalog(sources.get('build_k562_gene_catalog','gene_catalog'));docs={d['hgnc_id']:d for d in json.loads(sources.get('download_hgnc_complete_set').read_text())['response']['docs']}
    gf=family_features(out,sources,ff,context,original,docs);corum_features(out,sources,context,original,docs)
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.set_float32_matmul_precision('highest')
    with np.load(out/'ppi_spectral.npz') as z:ppi=z['E'].copy()
    with np.load(out/'joung_tfatlas.npz') as z:joung=z['E'].copy()
    ids=np.array([g.hgnc_id for g in context.genes]);build.diffusion_features(out,gf,ppi,joung,ids)
    receipt={'upstream_feature_receipt_sha256':build.sha(V1/'feature_receipt.json'),'source_recovery_run':'36095850817','topology':upstream['topology'],'feature_policy':'fixed historical GF columns, frequencies and original annotation bytes; fixed historical CORUM complex IDs; sparse full-universe PPI and PPR rebuild','intrinsic_target_rows_exact':{'gene_family':True,'corum':True},'both_graph_arms_use_identical_feature_files':True,'benchmark_hold_truth_arrays_decoded':0,'extension_code_sha256':build.sha(Path(__file__)),'rows_built':{},'outputs':{}}
    for name in ('gene_family','ppi_spectral','grn_ppr_src','corum'):
        with np.load(out/(name+'.npz')) as z:
            np.testing.assert_array_equal(z['hgnc_ids'],ids)
            if not np.isfinite(z['E']).all():raise ValueError('nonfinite prior '+name)
            receipt['rows_built'][name]={'shape':list(z['E'].shape),'covered':int(z['mask'].sum()),'additional_covered':int(z['mask'][2057:].sum())}
    for p in out.iterdir():
        if p.is_file() and p.suffix in ('.json','.npz','.npy','.txt'):receipt['outputs'][p.name]=build.sha(p)
    build.save(out/'feature_receipt.json',receipt);build.log('FIXED_INTRINSIC_CONTEXT_FEATURES_COMPLETE',receipt)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=V2);main(p.parse_args().output)
