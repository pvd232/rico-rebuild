"""Build real expanded prior rows from verified producer inputs.

The rebuilt features are shared by restricted and expanded graph arms. This is
an explicit feature-rebuild control, not a claim of extending old SVD coordinates.
No K562 treated-response arrays enter this program.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import tarfile
import time
import types
import urllib.request

import numpy as np
from pydantic import Field
import scipy.sparse as sp
import torch
from viper.gcs import GcsProvider
from viper.references import GcsFileRef, SnapshotFileRef
from rico.identifiers import GeneCatalog, GeneIdentity, load_gene_catalog
from rico.domain.identifiers import UniProtFeatureRequestManifest
from rico.domain import identifiers as identity_domain
from rico.priors.uniprot import read_uniprot_feature_rows

ROOT=Path('/home/machina/rico-controlstate-stopping-experiment')
RECOVERY=ROOT/'graph_context_prior_recovery/36095850817'
BUCKET='mantra-mlfg-prod-uscentral1-8e7a'
SOURCE_COMMIT='8b9024ebaac9efd3ce51e19309477787c673e02c'
N_TARGET=2057


def sha(path:Path)->str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()


def save(path:Path,value)->None:
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2,default=str));tmp.replace(path)


def log(label:str,value)->None:
    print(label,json.dumps(value,default=str),flush=True)


class ExpandedRequests(UniProtFeatureRequestManifest):
    """Same validated accession contract without the K562-only row-count literal."""
    catalog_gene_count:int=Field(gt=0)


class Sources:
    def __init__(self,out:Path):
        self.out=out;self.records=json.loads((RECOVERY/'artifact_manifest.json').read_text())
        self.provider=GcsProvider(out,BUCKET)
        self.used={}
    def record(self,stage:str,name:str='source')->dict:
        return next(r for r in self.records if r['stage_id']==stage and r['name']==name)
    def get(self,stage:str,name:str='source')->Path:
        r=self.record(stage,name);identity=r['identity'];p=Path(r['local']) if r['local'] else self.out/'sources'/identity['sha256']/Path(identity['path']).name
        if not p.exists():
            p.parent.mkdir(parents=True,exist_ok=True)
            self.provider.fetch_to_path(GcsFileRef.model_validate(r['location']),SnapshotFileRef.model_validate(identity),p)
        if p.stat().st_size!=identity['bytes'] or sha(p)!=identity['sha256']:raise ValueError('source checksum changed '+stage)
        self.used[stage+'/'+name]={**r,'materialized_path':str(p)}
        save(self.out/'source_manifest.json',self.used)
        return p


def pinned(out:Path):
    root=out/'pinned_implementation'
    if not root.exists():
        root.mkdir()
        with tarfile.open(RECOVERY/'pinned_prior_implementation.tar.gz') as t:t.extractall(root,filter='data')
    modules=[]
    for leaf in ('family64','interactions','graph_diffusion'):
        path=root/'src/rico/priors'/(leaf+'.py');name='rico.priors._context_pinned_'+leaf
        spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module);modules.append(module)
    save(out/'implementation_manifest.json',{'commit':SOURCE_COMMIT,'archive_sha256':sha(RECOVERY/'pinned_prior_implementation.tar.gz'),'files':{str(p.relative_to(root)):sha(p) for p in (root/'src/rico/priors').glob('*.py')},'extension_code_sha256':sha(Path(__file__))})
    return modules


def canonical_catalog(original:GeneCatalog,docs:list[dict])->tuple[GeneCatalog,dict]:
    """Approved symbols own their names; ambiguous aliases/accessions are excluded."""
    original_ids={g.hgnc_id for g in original.genes}
    extra=sorted((d for d in docs if d.get('status')=='Approved' and d['hgnc_id'] not in original_ids),key=lambda d:d['hgnc_id'])
    raw=[g.model_dump(mode='json') for g in original.genes]
    for d in extra:
        raw.append(dict(hgnc_id=d['hgnc_id'],symbol=d['symbol'],ensembl_gene_id=d.get('ensembl_gene_id'),entrez_gene_id=d.get('entrez_id'),biotype=d.get('locus_type','unknown'),aliases=list(set(d.get('alias_symbol',[])+d.get('prev_symbol',[])))))
    primary={g['symbol'].casefold():g['hgnc_id'] for g in raw}
    if len(primary)!=len(raw):raise ValueError('duplicate canonical symbol')
    owners=defaultdict(set)
    for g in raw:
        for a in g['aliases']:owners[a.casefold()].add(g['hgnc_id'])
    removed=[];seen={'ensembl_gene_id':set(),'entrez_gene_id':set()};genes=[]
    for g in raw:
        aliases=[]
        for a in sorted(g['aliases']):
            k=a.casefold()
            if k in primary or len(owners[k])!=1:
                removed.append({'hgnc_id':g['hgnc_id'],'alias':a});continue
            if k not in {x.casefold() for x in aliases}:aliases.append(a)
        g['aliases']=aliases
        for field,pattern in [('ensembl_gene_id',r'ENSG\d{11}'),('entrez_gene_id',r'\d+')]:
            val=g[field]
            if val is not None and (re.fullmatch(pattern,str(val)) is None or val in seen[field]):g[field]=None
            if g[field] is not None:seen[field].add(g[field])
        genes.append(GeneIdentity.model_validate(g))
    catalog=GeneCatalog(genes=tuple(genes))
    return catalog,{'policy':'approved symbols first; only globally unique aliases not colliding with approved symbols; duplicate auxiliary identifiers not used','removed_alias_count':len(removed),'removed_aliases':removed}


def accession_mapping(catalog:GeneCatalog,docs:dict)->dict[str,tuple[str,...]]:
    return {g.hgnc_id:tuple(sorted(set(docs.get(g.hgnc_id,{}).get('uniprot_ids',[])))) for g in catalog.genes if g.biotype=='gene with protein product'}


def binary_graph(a:np.ndarray,b:np.ndarray,n:int)->sp.csr_matrix:
    ok=(a>=0)&(b>=0)&(a!=b);a=a[ok];b=b[ok]
    graph=sp.csr_matrix((np.ones(2*len(a),np.float32),(np.r_[a,b],np.r_[b,a])),shape=(n,n))
    graph.sum_duplicates();graph.data[:]=1.;graph.setdiag(0);graph.eliminate_zeros();graph.sort_indices()
    return graph


def build_topology(out:Path,sources:Sources,inter,catalog:GeneCatalog,docs:dict)->tuple[GeneCatalog,sp.csr_matrix,list[np.ndarray],np.ndarray,dict]:
    graphfile=out/'expanded_graph.npz'
    if graphfile.exists():
        context=load_gene_catalog(out/'context_catalog.json');graph=sp.load_npz(graphfile)
        v=np.load(out/'context_full_rows.npy')
        arrays=[np.load(out/f'edges_{i}.npz') for i in range(len(inter.INTERACTION_SOURCES))]
        return context,graph,arrays,v,json.loads((out/'topology.json').read_text())
    symbols,ensembl=inter._lookups(catalog);mapped=accession_mapping(catalog,docs);owners=defaultdict(set)
    for i,g in enumerate(catalog.genes):
        for a in mapped.get(g.hgnc_id,()):owners[a.upper()].add(i)
    accessions={a:next(iter(v)) for a,v in owners.items() if len(v)==1}
    stage_by_source={'biogrid':'download_biogrid_organism_archive','intact':'download_intact_micluster','huri':'download_huri_interactions','apid':'download_apid_interactions','complex_portal':'download_complex_portal_human_complexes','comppi_interactions':'download_comppi_interactions_interactions'}
    counts=[];aa=[];bb=[];arrays=[]
    for si,source in enumerate(inter.INTERACTION_SOURCES):
        cache=out/f'edges_{si}.npz'
        if cache.exists():
            z=np.load(cache);arrays.append(z);aa.append(z['a']);bb.append(z['b']);counts.append(json.loads((out/f'edges_{si}.json').read_text()));continue
        path=sources.get(stage_by_source[source]);ctx=inter._ParserContext(source,si,symbols,ensembl,accessions)
        edges,read=inter._parse_tabular(path,ctx)
        a=np.fromiter((e.row_a for e in edges),np.int32,count=len(edges));b=np.fromiter((e.row_b for e in edges),np.int32,count=len(edges));w=np.fromiter((e.weight for e in edges),np.float32,count=len(edges));dw=np.fromiter((e.degree_weight for e in edges),np.float32,count=len(edges))
        np.savez_compressed(cache,a=a,b=b,w=w,dw=dw);record={'source':source,'raw_rows_read':read,'accepted_records':len(edges),'both_resolved_nonself':int(np.sum((a>=0)&(b>=0)&(a!=b)))}
        save(out/f'edges_{si}.json',record);log('CONTEXT_PROVIDER_PARSED',record);del edges;gc.collect()
        arrays.append(np.load(cache));aa.append(a);bb.append(b);counts.append(record)
    full=binary_graph(np.concatenate(aa),np.concatenate(bb),len(catalog.genes))
    v=np.unique(np.r_[np.arange(N_TARGET),full[:N_TARGET].indices]);graph=full[v][:,v].tocsr();context=GeneCatalog(genes=tuple(catalog.genes[i] for i in v))
    (out/'context_catalog.json').write_text(context.model_dump_json(indent=2));np.save(out/'context_full_rows.npy',v)
    sp.save_npz(graphfile,graph);sp.save_npz(out/'restricted_graph.npz',graph[:N_TARGET,:N_TARGET])
    corrected=sources.get('build_ppi_union','edges')
    with np.load(corrected,allow_pickle=False) as z:
        old=binary_graph(z['row_a'],z['row_b'],N_TARGET)
    sp.save_npz(out/'corrected_cached_graph.npz',old)
    report={'target_nodes':N_TARGET,'context_nodes':len(v),'additional_nodes':len(v)-N_TARGET,'expanded_unique_undirected_edges':graph.nnz//2,'restricted_unique_undirected_edges':graph[:N_TARGET,:N_TARGET].nnz//2,'corrected_cached_edges':old.nnz//2,'mapping_rebuild_changed_target_edges':(old!=graph[:N_TARGET,:N_TARGET]).nnz//2,'targets_with_additional_neighbor':int(np.sum(np.diff(graph[:N_TARGET,N_TARGET:].indptr)>0)),'isolated_restricted_targets':int(np.sum(np.diff(graph[:N_TARGET,:N_TARGET].indptr)==0)),'isolated_expanded_targets':int(np.sum(np.diff(graph[:N_TARGET].indptr)==0)),'sources':counts,'excluded_ambiguous_accessions':sum(len(v)>1 for v in owners.values()),'all_added_nodes_have_approved_hgnc_identity':True}
    save(out/'topology.json',report);log('CORRECTED_CONTEXT_GRAPH',report)
    return context,graph,arrays,v,report


def expanded_requests(catalog:GeneCatalog,docs:dict)->ExpandedRequests:
    assignments=[];excluded=[];mapping=accession_mapping(catalog,docs)
    for g in catalog.genes:
        values=mapping.get(g.hgnc_id,())
        if values:assignments.append({'hgnc_id':g.hgnc_id,'symbol':g.symbol,'accessions':values})
        else:excluded.append({'hgnc_id':g.hgnc_id,'symbol':g.symbol,'biotype':g.biotype})
    assignments.sort(key=lambda x:x['hgnc_id']);excluded.sort(key=lambda x:x['hgnc_id']);accessions=sorted({a for x in assignments for a in x['accessions']});chunks=[]
    for start in range(0,len(accessions),64):
        values=accessions[start:start+64];i=start//64;query='accession:('+' OR '.join(values)+')'
        chunks.append({'chunk_index':i,'request_id':f'chunk_{i:03d}','accessions':values,'query':query,'url':str(identity_domain._request_url(query,len(values))),'fields':identity_domain.UNIPROT_FIELDS,'size':len(values)})
    payload=dict(catalog_sha256=hashlib.sha256(catalog.model_dump_json().encode()).hexdigest(),catalog_gene_count=len(catalog.genes),protein_gene_count=len(assignments),gene_accessions=assignments,excluded_genes=excluded,accessions=accessions,accession_list_sha256=hashlib.sha256(('\n'.join(accessions)+'\n').encode()).hexdigest(),chunks=chunks)
    return ExpandedRequests.model_validate(payload)


def uniprot_annotations(out:Path,catalog:GeneCatalog,docs:dict)->tuple[ExpandedRequests,tuple]:
    requests=expanded_requests(catalog,docs);save(out/'expanded_uniprot_requests.json',requests.model_dump(mode='json'))
    directory=out/'uniprot_sources';directory.mkdir(exist_ok=True)
    def download(chunk):
        path=directory/(chunk.request_id+'.tsv');receipt=path.with_suffix('.json')
        if receipt.exists():
            old=json.loads(receipt.read_text())
            if old['url']!=str(chunk.url) or sha(path)!=old['sha256']:raise ValueError('resumed annotation source changed')
            return old
        for attempt in range(5):
            try:
                request=urllib.request.Request(str(chunk.url),headers={'User-Agent':'RICO-prior-context/1.0','Accept':'text/tab-separated-values'})
                with urllib.request.urlopen(request,timeout=120) as response:
                    raw=response.read();headers={k:v for k,v in response.headers.items() if k.lower() in ('x-uniprot-release','x-uniprot-release-date','x-total-results','last-modified','link')}
                tmp=path.with_suffix('.tmp');tmp.write_bytes(raw);rows=read_uniprot_feature_rows(tmp)
                if len(rows)>chunk.size or any(k.lower()=='link' and 'rel="next"' in v for k,v in headers.items()):raise ValueError('unexpected UniProt response pagination')
                tmp.replace(path);returned={x.accession for x in rows};record={'request_id':chunk.request_id,'url':str(chunk.url),'sha256':sha(path),'bytes':len(raw),'response_headers':headers,'requested':list(chunk.accessions),'returned':sorted(returned),'requested_not_returned':sorted(set(chunk.accessions)-returned),'unrequested_primary_accessions':sorted(returned-set(chunk.accessions)),'fetched_unix':time.time()}
                save(receipt,record);return record
            except Exception:
                if attempt==4:raise
                time.sleep(2**attempt)
    with ThreadPoolExecutor(max_workers=4) as pool:receipts=list(pool.map(download,requests.chunks))
    releases={v for r in receipts for k,v in r['response_headers'].items() if k.lower()=='x-uniprot-release'}
    if len(releases)>1:raise ValueError('mixed UniProt releases in expanded snapshot')
    rows={}
    for r in receipts:
        for row in read_uniprot_feature_rows(directory/(r['request_id']+'.tsv')):
            if row.accession in rows and rows[row.accession]!=row:raise ValueError('conflicting accession rows')
            rows[row.accession]=row
    mapped=set(requests.accessions)&set(rows)
    report={'source_policy':'replay recorded UniProt seven-field query recipe for expanded HGNC accession universe; new responses explicitly pinned, not mislabeled as historical bytes','source_release':sorted(releases),'requested_accessions':len(requests.accessions),'returned_requested_accessions':len(mapped),'missing_accessions':sorted(set(requests.accessions)-set(rows)),'genes_with_any_returned_accession':sum(bool(set(a.accessions)&mapped) for a in requests.gene_accessions),'genes_without_protein_accessions':[x.model_dump() for x in requests.excluded_genes],'receipts':receipts}
    save(out/'uniprot_snapshot.json',report);log('EXPANDED_ANNOTATIONS_READY',{k:v for k,v in report.items() if k not in ('receipts','genes_without_protein_accessions','missing_accessions')})
    return requests,tuple(rows.values())


def tensor_sparse(x:sp.spmatrix)->torch.Tensor:
    x=x.tocsr().astype(np.float32);x.sort_indices()
    return torch.sparse_csr_tensor(torch.from_numpy(x.indptr.astype(np.int64)),torch.from_numpy(x.indices.astype(np.int64)),torch.from_numpy(x.data),size=x.shape,device='cuda')


def project_operator(mm,rmm,shape:tuple[int,int],dim:int,seed:int,power:int,oversample:int)->np.ndarray:
    torch.manual_seed(seed);q=min(dim+oversample,*shape)
    omega=torch.randn(shape[1],q,device='cuda',dtype=torch.float32)
    Q=torch.linalg.qr(mm(omega),mode='reduced')[0]
    for _ in range(power):
        V=torch.linalg.qr(rmm(Q),mode='reduced')[0];Q=torch.linalg.qr(mm(V),mode='reduced')[0]
    B=rmm(Q).T;u,s,_=torch.linalg.svd(B,full_matrices=False)
    result=(Q@u[:,:dim])*s[:dim]
    if not torch.isfinite(result).all():raise ValueError('nonfinite spectral projection')
    e=result.detach().cpu().numpy().astype(np.float32)
    for col in range(e.shape[1]):
        pivot=int(np.argmax(np.abs(e[:,col])))
        if e[pivot,col]<0:e[:,col]*=-1
    return e


def ppi_features(out:Path,context:GeneCatalog,catalog:GeneCatalog,arrays:list,v:np.ndarray,sources:Sources,inter)->tuple[np.ndarray,np.ndarray]:
    path=out/'ppi_spectral.npz'
    if path.exists():
        with np.load(path) as z:return z['E'].copy(),z['mask'].copy()
    n=len(v);inv=np.full(len(catalog.genes),-1,np.int32);inv[v]=np.arange(n);matrices=[];presences=[];degrees=[]
    for si,z in enumerate(arrays):
        olda=z['a'];oldb=z['b'];a=np.full(len(olda),-1,np.int32);b=a.copy();a[olda>=0]=inv[olda[olda>=0]];b[oldb>=0]=inv[oldb[oldb>=0]];w=z['w'];dw=z['dw']
        present=np.zeros(n,np.float32);degree=np.zeros(n,np.float32)
        # Complex Portal emits pairs only among nodes present in its catalog.
        keep=np.ones(len(a),bool)
        if inter.INTERACTION_SOURCES[si]=='complex_portal':keep=(w==0)|((a>=0)&(b>=0))
        for endpoint in (a,b):
            ok=(endpoint>=0)&keep;present[endpoint[ok]]=1.;np.add.at(degree,endpoint[ok],dw[ok])
        ok=(a>=0)&(b>=0)&(a!=b)&keep
        mat=sp.csr_matrix((np.r_[w[ok],w[ok]],(np.r_[a[ok],b[ok]],np.r_[b[ok],a[ok]])),shape=(n,n));mat.sum_duplicates()
        matrices.append(mat);presences.append(present);degrees.append(np.log1p(degree))
    symbols,_=inter._lookups(context);loc,_=inter._build_localization_matrix(sources.get('download_comppi_localizations_localizations'),symbols,n)
    raw=sp.hstack([*matrices,sp.csr_matrix(np.stack(presences,axis=1)),sp.csr_matrix(np.stack(degrees,axis=1)),sp.csr_matrix(loc)],format='csr',dtype=np.float32)
    sp.save_npz(out/'ppi_source_features.npz',raw);mask=np.asarray((raw!=0).sum(1)).ravel()>0;covered=raw[mask]
    mean=np.asarray(covered.mean(0)).ravel().astype(np.float32);X=tensor_sparse(covered);XT=tensor_sparse(covered.T);mu=torch.as_tensor(mean,device='cuda')
    def mm(b):return torch.sparse.mm(X,b)-(mu@b)[None,:]
    def rmm(b):return torch.sparse.mm(XT,b)-mu[:,None]*b.sum(0)[None,:]
    emb=project_operator(mm,rmm,covered.shape,128,0,7,10);e=np.zeros((n,128),np.float32);e[mask]=emb
    np.savez_compressed(path,E=e,mask=mask,hgnc_ids=np.array([g.hgnc_id for g in context.genes]))
    save(out/'ppi_spectral.json',{'shape':list(raw.shape),'nonzero_source_features':raw.nnz,'covered_rows':int(mask.sum()),'output_dim':128,'seed':0,'power_iterations':7,'centering':'mean over covered external-prior rows, no response supervision','implementation':'sparse centered operator randomized SVD; QR normalization and 10 oversampling columns; full-universe rebuild shared by both graph arms','source_features_sha256':sha(out/'ppi_source_features.npz')})
    del X,XT,raw,covered;gc.collect();torch.cuda.empty_cache();log('PPI_CONTEXT_FEATURES',{'nodes':n,'covered':int(mask.sum())});return e,mask


def ppr_operator(M:torch.Tensor,R:torch.Tensor):
    MT=M.transpose(0,1).to_sparse_csr();RT=R.transpose(0,1).to_sparse_csr()
    def polynomial(x,op):
        value=x
        for _ in range(30):value=.15*x+.85*torch.sparse.mm(op,value)
        return value
    return lambda x:torch.sparse.mm(R,polynomial(x,M)),lambda x:polynomial(torch.sparse.mm(RT,x),MT)


def operator_tests(diff)->dict:
    torch.manual_seed(917);a=torch.rand(17,17,device='cuda');a.fill_diagonal_(0);a=a/a.sum(1,keepdim=True);r=torch.rand(17,17,device='cuda');r=r/r.sum(1,keepdim=True)
    dense=diff.compute_closed_form_ppr(a,.15,30,r);mm,rmm=ppr_operator(a.to_sparse_csr(),r.to_sparse_csr());x=torch.randn(17,7,device='cuda')
    torch.testing.assert_close(mm(x),dense@x,rtol=2e-5,atol=2e-6);torch.testing.assert_close(rmm(x),dense.T@x,rtol=2e-5,atol=2e-6)
    e=project_operator(lambda b:dense@b,lambda b:dense.T@b,(17,17),17,42,5,0)
    np.testing.assert_allclose(e@e.T,(dense@dense.T).cpu().numpy(),rtol=2e-5,atol=2e-6)
    return {'ppr_forward_matches_dense':True,'ppr_transpose_matches_dense':True,'full_rank_projection_gram_matches':True}


def diffusion_features(out:Path,gf:np.ndarray,ppi:np.ndarray,joung:np.ndarray,ids:np.ndarray)->np.ndarray:
    path=out/'grn_ppr_src.npz'
    if path.exists():
        with np.load(path) as z:return z['E'].copy()
    n=len(ids);E=torch.as_tensor(ppi,device='cuda');gf_t=torch.as_tensor(gf,device='cuda');norm=torch.linalg.vector_norm(gf_t,dim=1,keepdim=True);gf_t=gf_t/torch.where(norm>1e-6,norm,torch.ones_like(norm));orphan=np.abs(joung).sum(1)==0
    mr=[];mc=[];mv=[];rr=[];rc=[];rv=[];positive_rows=0
    # Row blocks give exactly the inherited signed spectral-similarity formula;
    # no rectification or covert repair of that pre-existing operator is made.
    for start in range(0,n,256):
        stop=min(n,start+256);rows=torch.arange(start,stop,device='cuda');pp=E[start:stop]@E.T;gr=torch.as_tensor(np.abs(joung[start:stop]),device='cuda');dp=pp.sum(1,keepdim=True);dg=gr.sum(1,keepdim=True)
        pp=torch.where(dp>0,pp/torch.clamp(dp,min=1.),pp);gr=torch.where(dg>0,gr/torch.clamp(dg,min=1.),gr);joint=.5*pp+.5*gr;joint[torch.arange(stop-start,device='cuda'),rows]=0.;degree=joint.sum(1,keepdim=True);m=torch.where(degree>0,joint/torch.clamp(degree,min=1.),torch.zeros_like(joint));positive_rows+=int((degree>0).sum().item())
        ii,jj=torch.nonzero(m,as_tuple=True);mr.append((ii+start).cpu().numpy());mc.append(jj.cpu().numpy());mv.append(m[ii,jj].cpu().numpy())
        sim=gf_t[start:stop]@gf_t.T;sim[torch.arange(stop-start,device='cuda'),rows]=0.;values,indices=torch.topk(sim,k=min(10,n-1),dim=1);values=values.clamp(min=0.);sums=values.sum(1)
        for local,i in enumerate(range(start,stop)):
            if orphan[i] and sums[local]>1e-6:
                vals=(values[local]/sums[local]).cpu().numpy();cols=indices[local].cpu().numpy();good=vals>0;rr.extend([i]*int(good.sum()));rc.extend(cols[good].tolist());rv.extend(vals[good].tolist())
            else:rr.append(i);rc.append(i);rv.append(1.)
    M=sp.csr_matrix((np.concatenate(mv),(np.concatenate(mr),np.concatenate(mc))),shape=(n,n));R=sp.csr_matrix((np.asarray(rv,np.float32),(rr,rc)),shape=(n,n));sp.save_npz(out/'ppr_transition.npz',M);sp.save_npz(out/'ppr_restart.npz',R)
    del E,gf_t;gc.collect();torch.cuda.empty_cache();mm,rmm=ppr_operator(tensor_sparse(M),tensor_sparse(R));emb=project_operator(mm,rmm,(n,n),256,42,5,0)
    np.savez_compressed(path,E=emb,mask=np.abs(emb).sum(1)>1e-8,hgnc_ids=ids)
    save(out/'grn_ppr_src.json',{'n_nodes':n,'alpha':.15,'iterations':30,'beta':.5,'projection_dim':256,'projection_seed':42,'projection_power_iterations':5,'homology_restart_top_k':10,'joung_orphans':int(orphan.sum()),'transition_positive_outdegree_rows':positive_rows,'transition_nnz':M.nnz,'restart_nnz':R.nnz,'formula':'inherited signed PPI-spectral similarity plus absolute Joung; inherited row-sum gates/clamps; implicit finite PPR polynomial followed by randomized SVD','negative_transition_entries':int(np.sum(M.data<0)),'finite':bool(np.isfinite(emb).all()),'dense_N_by_N_graph_materialized':False})
    log('GRN_CONTEXT_FEATURES',json.loads((out/'grn_ppr_src.json').read_text()));return emb


def main(out:Path)->None:
    out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if (out/'feature_receipt.json').exists():raise FileExistsError('feature bundle already finalized')
    start=time.time();sources=Sources(out);ff,inter,diff=pinned(out);save(out/'operator_tests.json',operator_tests(diff))
    original=load_gene_catalog(sources.get('build_k562_gene_catalog','gene_catalog'));hgnc=sources.get('download_hgnc_complete_set');docs=json.loads(hgnc.read_text())['response']['docs'];docmap={d['hgnc_id']:d for d in docs};catalog,policy=canonical_catalog(original,docs);save(out/'identifier_policy.json',policy);(out/'full_catalog.json').write_text(catalog.model_dump_json(indent=2))
    context,graph,arrays,v,topology=build_topology(out,sources,inter,catalog,docmap);ids=np.array([g.hgnc_id for g in context.genes]);np.testing.assert_array_equal(ids[:N_TARGET],np.array([g.hgnc_id for g in original.genes]))
    if not (out/'gene_family.npz').exists():
        requests,annotations=uniprot_annotations(out,context,docmap);built=ff.build_gene_family(context,hgnc.read_bytes(),requests,annotations,ff.GeneFamilyConfig());np.savez_compressed(out/'gene_family.npz',E=built.matrix,mask=built.mask,hgnc_ids=ids);save(out/'gene_family.json',built.metadata.model_dump(mode='json'));log('GENE_FAMILY_CONTEXT_FEATURES',{'shape':list(built.matrix.shape),'covered':int(built.mask.sum())});del built,annotations
    with np.load(out/'gene_family.npz') as z:gf=z['E'].copy()
    ppi,mask=ppi_features(out,context,catalog,arrays,v,sources,inter)
    if not (out/'corum.npz').exists():
        source=sources.get('download_corum_complexes');r=sources.record('download_corum_complexes');cfg=inter.CorumConfig(source=inter.SourceIdentity(input_name='corum',source_id='corum',bytes=r['identity']['bytes'],sha256=r['identity']['sha256']))
        built=inter.build_corum(context,accession_mapping(context,docmap),source,{'row_axis_sha256':inter.row_axis_sha256(context),'matrix_sha256':sha(out/'ppi_source_features.npz')},cfg);np.savez_compressed(out/'corum.npz',E=built.matrix,mask=built.mask,hgnc_ids=ids);save(out/'corum.json',built.metadata);log('CORUM_CONTEXT_FEATURES',{'covered':int(built.mask.sum()),'shape':list(built.matrix.shape)});del built
    if not (out/'joung_tfatlas.npz').exists():
        atlas=sources.get('decompress_joung_tfatlas','decompressed_source');built=ff.build_joung_tfatlas(context,atlas,ff.JoungAtlasConfig());np.savez_compressed(out/'joung_tfatlas.npz',E=built.matrix,mask=built.mask,hgnc_ids=ids);save(out/'joung_tfatlas.json',built.metadata.model_dump(mode='json'));log('JOUNG_CONTEXT_FEATURES',{'covered_tf_rows':int(built.mask.sum()),'signed_edges':int(np.count_nonzero(built.matrix))});del built
    with np.load(out/'joung_tfatlas.npz') as z:joung=z['E'].copy()
    diffusion_features(out,gf,ppi,joung,ids)
    receipt={'source_commit':SOURCE_COMMIT,'source_recovery_run':'36095850817','source_manifest_sha256':sha(out/'source_manifest.json'),'topology':topology,'rows_built':{},'all_input_response_labels':'external Joung atlas only; no K562 FIT/TUNE/HOLD treated response arrays','benchmark_hold_truth_arrays_decoded':0,'feature_rebuild_is_explicit_control':True,'both_graph_arms_use_identical_full_universe_feature_files':True,'new_uniprot_snapshot_explicit':True,'seconds':time.time()-start,'outputs':{}}
    for name in ('gene_family','ppi_spectral','grn_ppr_src','corum'):
        with np.load(out/(name+'.npz')) as z:
            np.testing.assert_array_equal(z['hgnc_ids'],ids)
            if not np.isfinite(z['E']).all():raise ValueError('nonfinite prior '+name)
            receipt['rows_built'][name]={'shape':list(z['E'].shape),'mask_true':int(z['mask'].sum()),'additional_mask_true':int(z['mask'][N_TARGET:].sum())}
    for p in out.iterdir():
        if p.is_file() and p.suffix in ('.npz','.json','.npy'):receipt['outputs'][p.name]=sha(p)
    save(out/'feature_receipt.json',receipt);log('CLOUD_CONTEXT_FEATURES_COMPLETE',receipt)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True,type=Path);main(p.parse_args().output)
