"""Build a pinned typed graph from the historical biological sources, without outcomes."""
from pathlib import Path
from types import SimpleNamespace as NS
from collections import Counter
import json,os,re
import numpy as np
import scipy.sparse as sp
import torch
from rico.priors.family64 import build_gene_family,GeneFamilyConfig
from rico.priors.uniprot import read_uniprot_feature_rows
from rico.domain.shared_program.serialization import file_sha256,save_tensor_file
from rico.commands.run_architecture_suite import write

ROOT=Path('/home/machina/rico-controlstate-stopping-experiment/direct_mil_gap')
RAW=ROOT/'modern_descriptor_sources/modern_raw'
PPI=ROOT/'materialized/corrected/ppi_union.npz'
RELATIONS=('interaction','activation_up','activation_down','repression_up','repression_down','unsigned_up','unsigned_down','depmap','occupancy_to_region','region_to_regulator','region_to_gene','gene_to_region')


def csr_relation(src,dst,weights=None):
    src=np.asarray(src,np.int64);dst=np.asarray(dst,np.int64)
    sources,si=np.unique(src,return_inverse=True);destinations,di=np.unique(dst,return_inverse=True)
    binary=weights is None
    weights=np.ones(len(src),np.float32) if binary else np.asarray(weights,np.float32)
    matrix=sp.coo_matrix((weights,(di,si)),shape=(len(destinations),len(sources))).tocsr()
    if binary:matrix.data[:]=1. # deduplicate repeated compiled views
    matrix=sp.diags(1/np.maximum(np.asarray(matrix.sum(1)).ravel(),1))@matrix
    matrix=matrix.tocsr();matrix.sort_indices()
    return dict(sources=torch.from_numpy(sources),destinations=torch.from_numpy(destinations),
        crow=torch.from_numpy(matrix.indptr.astype(np.int64)),col=torch.from_numpy(matrix.indices.astype(np.int64)),value=torch.from_numpy(matrix.data.astype(np.float32)))


def main():
    root=Path.cwd();folder=root/'inputs/unified';folder.mkdir(parents=True,exist_ok=True)
    original=root/'inputs/baseline';manifest=json.loads((original/'manifest.json').read_text())
    for name in ('response_data','dependency'):
        assert file_sha256(original/(name+'.pt'))==manifest['files'][name]['sha256']
    payload=torch.load(original/'response_data.pt',map_location='cpu',weights_only=True)['data']
    ep=payload['episodes'];ids=list(ep['regulatory']['hgnc_ids']);n=len(ids);axis={h:i for i,h in enumerate(ids)}
    assert n==2057
    files=list(RAW.rglob('chunk_*.tsv'))+[next(RAW.rglob('hgnc_complete_set.json')),next(RAW.rglob('uniprot_feature_requests.json'))]
    hashes={str(p):file_sha256(p) for p in files}
    assert all(hashes[str(p)]==p.parent.name for p in files)
    docs=json.loads(next(RAW.rglob('hgnc_complete_set.json')).read_text())['response']['docs'];byid={d['hgnc_id']:d for d in docs}
    request=json.loads(next(RAW.rglob('uniprot_feature_requests.json')).read_text())
    requests=NS(gene_accessions=tuple(NS(hgnc_id=r['hgnc_id'],accessions=r['accessions']) for r in request['gene_accessions']))
    rows=tuple(r for p in sorted(RAW.rglob('chunk_*.tsv')) for r in read_uniprot_feature_rows(p));byaccession={r.accession:r for r in rows}
    catalog=NS(genes=tuple(NS(hgnc_id=h,symbol=byid[h]['symbol']) for h in ids))
    old=build_gene_family(catalog,next(RAW.rglob('hgnc_complete_set.json')).read_bytes(),requests,rows,GeneFamilyConfig())
    keywords={c[len('feature:KW:'):] for c in old.metadata.columns if c.startswith('feature:KW:')}
    assert len(keywords)==453
    accessions={r.hgnc_id:r.accessions for r in requests.gene_accessions}
    membership={name:[set() for _ in ids] for name in ('hgnc','go_mf','go_bp','go_cc','keyword')}
    for i,h in enumerate(ids):
        doc=byid[h];names=doc.get('gene_group',[]);groupids=doc.get('gene_group_id',[])
        assert len(names)==len(groupids),(h,'HGNC group ID/name mismatch')
        membership['hgnc'][i].update('HGNC_GROUP:'+str(g) for g in groupids)
        for accession in accessions.get(h,()):
            r=byaccession.get(accession)
            if r is None:continue
            for key,values in [('go_mf',r.molecular_functions),('go_bp',r.biological_processes),('go_cc',r.cellular_components)]:
                membership[key][i].update(t for v in values for t in re.findall(r'GO:\d+',v))
            membership['keyword'][i].update('KW:'+k for k in r.keywords if k in keywords)
    terms=sorted(set().union(*(s for values in membership.values() for s in values)))
    assert len(terms)==6757,(len(terms),{k:len(set().union(*v)) for k,v in membership.items()})
    term_axis={t:i for i,t in enumerate(terms)};region_start=n;annotation_start=n+ep['region_count']
    count=annotation_start+len(terms);relations={};matrices=[];coverage={}
    for key,values in membership.items():
        gi=[];ti=[]
        for i,annotations in enumerate(values):
            for term in sorted(annotations):gi.append(i);ti.append(term_axis[term])
        gi=np.asarray(gi);ti=np.asarray(ti)
        relations[key+'_to_gene']=csr_relation(annotation_start+ti,gi)
        relations['gene_to_'+key]=csr_relation(gi,annotation_start+ti)
        a=sp.coo_matrix((np.ones(len(gi)),(gi,ti)),shape=(n,len(terms))).tocsr()
        a=sp.diags(1/np.maximum(np.sqrt(np.asarray(a.multiply(a).sum(1)).ravel()),1))@a;matrices.append(a)
        coverage[key]=dict(terms=len(set().union(*values)),genes=sum(bool(v) for v in values),edges=len(gi))
    features=sp.hstack(matrices).tocsr();norm=np.maximum(np.sqrt(np.asarray(features.multiply(features).sum(1)).ravel()),1)
    features=sp.diags(1/norm)@features
    fitroots=ep['roots']['fit'].numpy();similarity=(features@features[fitroots].T).toarray().astype(np.float32)
    source_manifest=json.loads((root/'configs/direct_mil_gap_materialized_inputs.json').read_text())
    expected=next(f['sha256'] for f in source_manifest['files'] if f['name']=='corrected/ppi_union.npz')
    assert file_sha256(PPI)==expected;hashes[str(PPI)]=expected
    with np.load(PPI) as z:
        order=np.array([{h:i for i,h in enumerate(z['hgnc_ids'].astype(str))}[h] for h in ids]);raw=z['E']
        assert raw.shape==(n,6*n+18)
        # The columns repeat the same catalog axis six times; they are not external partners.
        blocks=[raw[order,k*n:(k+1)*n][:,order] for k in range(6)]
        assert all(np.isfinite(v).all() and (v>=0).all() for v in blocks)
        sources=('biogrid','intact','huri','apid','complex_portal','comppi')
        for name,block in zip(sources,blocks):
            np.fill_diagonal(block,0)
            np.testing.assert_allclose(block,block.T,atol=1e-6,rtol=1e-6)
            gi,gj=np.nonzero(block)
            if len(gi):relations['physical_ppi_'+name]=csr_relation(gi,gj,block[gi,gj])
        union=np.maximum.reduce(blocks);gi,gj=np.nonzero(union)
        ppi_attributes=raw[order,6*n:].copy()
        mean=ppi_attributes[fitroots].mean(0);sd=np.maximum(ppi_attributes[fitroots].std(0),1e-6)
        ppi_attributes=(ppi_attributes-mean)/sd
        ppi_receipt=dict(source_blocks=6,unique_undirected_edges=int(len(gi)//2),self_edges_removed=True,attributes=18,
            edge_handling='One endpoint pair per source; source-attributed weighted relations preserve original evidence; normalized by destination degree.',
            source_edge_counts=[int(np.count_nonzero(v)//2) for v in blocks],external_partner_columns=0)
    # Recover every existing non-interaction response relation from root-directed packs.
    edge_parts={r:[[],[]] for r in range(1,12)}
    for template in payload['templates'].values():
        for block,pack in enumerate(template['packs']):
            roots=template['roots'][block*template['pack_chunk']:(block+1)*template['pack_chunk']]
            edges=pack['packed_edges'][1];first=pack['nodes'][pack['first']]
            for r in range(1,12):
                keep=edges['relation']==r
                edge_parts[r][0].append(first[edges['src'][keep]].numpy());edge_parts[r][1].append(roots[edges['dst'][keep]].numpy())
    # Reverse region relations can target region nodes and are recovered from layer 0 too.
    for template in payload['templates'].values():
        for pack in template['packs']:
            edges=pack['packed_edges'][0];first=pack['nodes'][pack['first']]
            for r in range(1,12):
                keep=edges['relation']==r
                edge_parts[r][0].append(pack['nodes'][edges['src'][keep]].numpy());edge_parts[r][1].append(first[edges['dst'][keep]].numpy())
    for r,(src,dst) in edge_parts.items():
        src=np.concatenate(src);dst=np.concatenate(dst)
        if len(src):relations['reg_'+RELATIONS[r]]=csr_relation(src,dst)
    inputs=dict(schema_version=1,gene_hgnc_ids=ids,region_start=region_start,annotation_start=annotation_start,
        node_count=count,annotation_count=len(terms),annotation_terms=terms,relations=relations,
        ppi_attributes=torch.from_numpy(ppi_attributes),proxy_similarity=torch.from_numpy(similarity),
        source_hashes=hashes,coverage=coverage,ppi=ppi_receipt)
    state=torch.load(original/'dependency.pt',map_location='cpu',weights_only=True)
    for key in ('student_family','student_family_intervention','graph_annotation_inputs'):state.pop(key,None)
    state['unified_inputs']=inputs;save_tensor_file(folder/'dependency.pt',state)
    for name in ('response_data.pt','cell_pool.pt','tune_truth.npz','hold_truth.npz'):
        if not (folder/name).exists():os.link(original/name,folder/name)
    manifest['files']['dependency']=dict(manifest['files']['dependency'],sha256=file_sha256(folder/'dependency.pt'),bytes=(folder/'dependency.pt').stat().st_size)
    manifest['scope']+=' Complete student biological-input replacement by explicit unified graph; teacher/control unchanged.'
    for key in ('student_family_intervention','gene_family_student_intervention','go_student_intervention'):manifest.pop(key,None)
    write(folder/'manifest.json',manifest)
    write(folder/'graph_receipt.json',dict(schema_version=1,nodes=count,genes=n,regions=ep['region_count'],annotations=len(terms),
        coverage=coverage,ppi=ppi_receipt,relations={k:int(len(v['value'])) for k,v in relations.items()},source_hashes=hashes,
        no_outcome_inputs=True,superclass_and_hash_features_removed=True,old_interaction_response_channel_disabled=True))
    print('UNIFIED_INPUTS_READY',json.dumps(dict(nodes=count,coverage=coverage,ppi=ppi_receipt,relations=len(relations))),flush=True)

if __name__=='__main__':torch.set_num_threads(1);main()
