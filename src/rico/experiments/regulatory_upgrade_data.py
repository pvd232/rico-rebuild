"""Versioned full-context data boundary for the regulatory-upgrade campaign.

Uses pinned benchmark and previously built external source artifacts. No HOLD
response array is opened here. AlphaGenome gene/track input is an independent
locked input; no tiled-locus substitute and no invented signed regulatory edges.
"""
from __future__ import annotations
import argparse, gc, hashlib, io, json, os, re, shutil, zipfile
from pathlib import Path
from collections import defaultdict
import numpy as np
import scipy.sparse as sp
import torch
from sklearn.utils.extmath import randomized_svd
from rico.experiments import asymmetric_family64_oof as base
from rico.experiments import asymmetric_ppi_soft_bias as old
from rico.experiments import regulatory_source_features as source

EXP=base.EXP
PARENT=EXP/'regulatory_source_additions_raw/36116051007'
CONTEXT=EXP/'graph_context_cloud_features/fixed_intrinsics_v1'
SEEDS=(123457,123458,123459)
PARENT_SHA='5af68981e487070c8167139c6576c526c7e3e5c024013abb7288f93bd0f291d7'
PLAN=Path('experiments/regulatory_final_sweep/selection_contract.v1.json')


def dense(x):
    return x.toarray() if sp.issparse(x) else np.asarray(x)


def remap_array(x,old_ids,new_ids,missing=0.):
    lookup={str(h):i for i,h in enumerate(old_ids)}
    ix=np.asarray([lookup.get(str(h),-1) for h in new_ids],np.int64)
    result=np.full((len(new_ids),x.shape[1]),missing,np.float32)
    hit=ix>=0;result[hit]=x[ix[hit]]
    return result,hit


def pca_block(x,coverage,fit_rows,path,dimensions=64):
    """FIT-only observed-entry scaling and PCA, keeping missingness explicit."""
    f=dense(x[fit_rows]).astype(np.float64)
    valid=np.isfinite(f)&coverage[fit_rows,None]
    count=valid.sum(0)
    mean=np.divide(np.where(valid,f,0).sum(0),count,out=np.zeros(f.shape[1]),where=count>0)
    variance=np.divide(np.where(valid,(f-mean)**2,0).sum(0),count,out=np.zeros(f.shape[1]),where=count>0)
    std=np.sqrt(variance);floor=max(.01*float(np.sqrt(np.mean(variance))),1e-6)
    scale=np.maximum(std,floor);active=(count>=2)&(std>1e-8)
    f=np.where(valid,(f-mean)/scale,0.);f[:,~active]=0.
    rank=min(dimensions,max(int(coverage[fit_rows].sum())-1,1),f.shape[1])
    _,_,vt=randomized_svd(f,n_components=rank,random_state=123457,n_iter=5,n_oversamples=16)
    projected=f@vt.T;ps=projected.std(0);post=np.maximum(ps,max(.01*float(np.sqrt(np.mean(ps**2))),1e-4))
    out=np.zeros((x.shape[0],rank+2),np.float32)
    for start in range(0,len(out),512):
        stop=min(start+512,len(out));chunk=dense(x[start:stop]).astype(np.float64)
        mask=np.isfinite(chunk)&coverage[start:stop,None]
        chunk=np.where(mask,(chunk-mean)/scale,0.);chunk[:,~active]=0.
        out[start:stop,:rank]=(chunk@vt.T)/post
        out[start:stop,rank]=coverage[start:stop]
        out[start:stop,rank+1]=mask.mean(1)
    if not np.isfinite(out).all():raise ValueError('nonfinite normalized block')
    np.savez_compressed(path,features=out,mean=mean,scale=scale,active=active,
                        components=vt,projection_scale=post,coverage=coverage)
    return out,{'raw_shape':list(x.shape),'encoded_shape':list(out.shape),'covered':int(coverage.sum()),
                'FIT_covered':int(coverage[fit_rows].sum()),'normalization_floor':floor,
                'PCA_fit_only':True,'sha256':base.sha(path)}


def remap_graph(graph,old_ids,ids):
    lookup={h:i for i,h in enumerate(ids)};rr=np.asarray([lookup[h] for h in old_ids])
    coo=graph.tocoo()
    return sp.csr_matrix((coo.data,(rr[coo.row],rr[coo.col])),shape=(len(ids),len(ids)))


def normalize_graph(a,cap=64):
    a=a.tocsr().astype(np.float32);a.sum_duplicates();a.setdiag(0);a.eliminate_zeros();a.sort_indices()
    if a.data.size and (not np.isfinite(a.data).all() or a.data.min()<0):raise ValueError('invalid nonnegative graph')
    if cap:
        for row in range(a.shape[0]):
            lo,hi=a.indptr[row:row+2]
            if hi-lo>cap:
                ix=np.argsort(-a.data[lo:hi],kind='stable')[cap:]+lo;a.data[ix]=0
        a.eliminate_zeros()
    mass=np.asarray(a.sum(1)).ravel();a=sp.diags(np.divide(1.,mass,out=np.zeros_like(mass),where=mass>0))@a
    a=a.tocsr();a.sort_indices()
    return a


def tensor_graph(a):
    a=a.tocoo()
    return torch.sparse_coo_tensor(torch.from_numpy(np.vstack((a.row,a.col)).astype(np.int64)),
                                  torch.from_numpy(a.data.astype(np.float32)),size=a.shape).coalesce()


def curated(store,registry):
    evidence=defaultdict(lambda:{'signs':set(),'confidence':0.})
    for name in ('unsigned_edges','signed_edges'):
        obj=json.loads(store.get('build_fusion_donor_faithful_mixed_grn',name).read_text())
        for e in obj['edges']:
            a,_=registry.resolve(e['source_gene']);b,_=registry.resolve(e['target_gene'])
            if a is None or b is None or a==b:continue
            r=evidence[(a,b)]
            levels=e.get('dorothea_levels',[])
            quality=max([{'A':1.,'B':.8,'C':.5,'D':.25,'E':.1}.get(str(v),.1) for v in levels]+[.5 if 'collectri' in e.get('providers',[]) else .1])
            r['confidence']=max(r['confidence'],quality)
            if name=='signed_edges':r['signs'].add(int(e['sign']))
    return evidence


def complex_graph(store,registry,ids,out):
    import csv
    candidates=[r for r in store.records if r['stage_id']=='download_corum_complexes']
    if not candidates:raise ValueError('pinned CORUM source reference not present')
    path=store.get(candidates[0]['stage_id'],candidates[0]['name'])
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            names=[n for n in z.namelist() if n.lower().endswith(('.txt','.tsv','.csv'))]
            names.sort(key=lambda n:('allcomplex' not in n.lower(),n))
            text=z.read(names[0]).decode('utf-8-sig')
    else:text=path.read_text(encoding='utf-8-sig')
    reader=csv.DictReader(io.StringIO(text),delimiter='\t')
    fields=reader.fieldnames or []
    gene_field=next((f for f in fields if 'subunit' in f.lower() and 'gene name' in f.lower()),None)
    if gene_field is None:raise ValueError('CORUM gene-symbol incidence column missing: '+str(fields))
    species=next((f for f in fields if f.lower() in ('organism','species')),None)
    lookup={h:i for i,h in enumerate(ids)};rr=[];cc=[];n=0
    for row in reader:
        if species and not any(s in str(row[species]).lower() for s in ('human','homo sapiens','9606')):continue
        mapped={registry.resolve(s.strip())[0] for s in re.split(r'[;,]',row[gene_field])}
        members=sorted(lookup[h] for h in mapped if h in lookup)
        if len(members)<2:continue
        rr.extend(members);cc.extend([n]*len(members));n+=1
    if not n:raise ValueError('empty genuine CORUM incidence')
    m=sp.csr_matrix((np.ones(len(rr),np.float32),(rr,cc)),shape=(len(ids),n))
    sp.save_npz(out/'complex_incidence.npz',m)
    size=np.asarray(m.sum(0)).ravel()
    return m@sp.diags(1/size)@m.T,{'complexes':n,'memberships':m.nnz,'source_sha256':base.sha(path)}


def prepare(out:Path):
    out.mkdir(parents=True,exist_ok=True)
    if (out/'prepared.pt').exists():
        receipt=json.loads((out/'prepared_receipt.json').read_text())
        if base.sha(out/'prepared.pt')!=receipt['prepared_sha256']:raise ValueError('cached prepared tensor changed')
        return
    if base.sha(PARENT/'summary.json')!=PARENT_SHA:raise ValueError('wrong verified parent')
    data=base.load_inputs();hold=old.load_hold_inputs(data)
    store=source.Sources(out);registry=source.Registry(store.get('download_hgnc_complete_set','source'))
    evidence=curated(store,registry)
    with np.load(CONTEXT/'gene_family.npz') as z:context_ids=z['hgnc_ids'].astype(str)
    output_ids=[registry.resolve(str(g))[0] for g in hold['genes']]
    all_ids=set(context_ids)|set(data['ids'])|set(data['tune_ids'])|set(hold['ids'])
    all_ids.update(h for h in output_ids if h is not None)
    all_ids.update(h for edge in evidence for h in edge)
    ids=np.asarray(sorted(all_ids),dtype=str);lookup={h:i for i,h in enumerate(ids)}
    rows={s:np.asarray([lookup[h] for h in hs],np.int64) for s,hs in
          [('fit',data['ids']),('tune',data['tune_ids']),('hold',hold['ids'])]}
    blocks=[];names=[];block_receipts={};source_hashes={}
    for name in ('gene_family','corum'):
        path=CONTEXT/(name+'.npz');source_hashes[str(path)]=base.sha(path)
        with np.load(path) as z:
            x,cov=remap_array(z['E'],z['hgnc_ids'].astype(str),ids)
            old_cov={h:bool(m) for h,m in zip(z['hgnc_ids'].astype(str),z['mask'])}
            cov &= np.asarray([old_cov.get(h,False) for h in ids])
        a,r=pca_block(x,cov,rows['fit'],out/(name+'_pca.npz'));blocks.append(torch.from_numpy(a));names.append(name);block_receipts[name]=r
        del x;gc.collect()
    jp=PARENT/'features/joung_continuous_response.npz';source_hashes[str(jp)]=base.sha(jp)
    with np.load(jp) as z:
        delta=z['delta'].astype(np.float32);tfids=z['tf_hgnc_ids'].astype(str);variables=z['measured_variables'].astype(str)
        excluded=z['excluded_self_coordinates'];delta[excluded[:,0],excluded[:,1]]=np.nan
    mapped=defaultdict(list)
    for c,label in enumerate(variables):
        hid,_=registry.resolve(label)
        if hid:mapped[hid].append(c)
    incoming=np.full((len(ids),len(tfids)),np.nan,np.float32);cov=np.zeros(len(ids),bool)
    for i,h in enumerate(ids):
        if len(mapped.get(h,[]))==1:incoming[i]=delta[:,mapped[h][0]];cov[i]=True
    a,r=pca_block(incoming,cov,rows['fit'],out/'joung_incoming_pca.npz');blocks.append(torch.from_numpy(a));names.append('joung_incoming');block_receipts[names[-1]]=r
    del incoming,delta;gc.collect()
    for direction in ('incoming','outgoing'):
        rec=[]
        for (s,t),e in evidence.items():
            query,other=(t,s) if direction=='incoming' else (s,t)
            kind='activation' if e['signs']=={1} else 'repression' if e['signs']=={-1} else 'unknown'
            rec.append((lookup[query],other+'|'+kind,e['confidence']))
        columns=sorted({c for _,c,_ in rec});cl={c:i for i,c in enumerate(columns)}
        x=sp.csr_matrix(([v for _,_,v in rec],([i for i,_,_ in rec],[cl[c] for _,c,_ in rec])),shape=(len(ids),len(columns)),dtype=np.float32)
        cov=np.asarray(x.getnnz(1)>0);name='curated_'+direction
        a,r=pca_block(x,cov,rows['fit'],out/(name+'_pca.npz'));blocks.append(torch.from_numpy(a));names.append(name);block_receipts[name]=r
    graph_path=CONTEXT/'expanded_graph.npz';source_hashes[str(graph_path)]=base.sha(graph_path)
    ppi=remap_graph(sp.load_npz(graph_path),context_ids,ids)
    operators={'ppi':normalize_graph(ppi)}
    for polarity,signset in [('activation',{1}),('repression',{-1}),('unknown',None)]:
        triples=[(lookup[s],lookup[t],e['confidence']) for (s,t),e in evidence.items()
                 if (e['signs']==signset if signset else len(e['signs'])!=1)]
        aa=np.asarray([a for a,_,_ in triples]);bb=np.asarray([b for _,b,_ in triples]);vv=np.asarray([v for _,_,v in triples],np.float32)
        forward=sp.csr_matrix((vv,(bb,aa)),shape=(len(ids),len(ids)))
        operators['reg_'+polarity+'_forward']=normalize_graph(forward)
        operators['reg_'+polarity+'_reverse']=normalize_graph(forward.T)
    cm,complex_receipt=complex_graph(store,registry,ids,out)
    operators['complex']=normalize_graph(cm);del cm
    regs=sorted({s for (s,t),e in evidence.items() if len(e['signs'])==1})
    rlookup={h:i for i,h in enumerate(regs)};olookup={h:i for i,h in enumerate(output_ids) if h is not None}
    edge_tf=[];edge_gene=[];edge_sign=[];edge_conf=[]
    rgraph=np.zeros((len(regs),len(regs)),np.float32)
    for (s,t),e in sorted(evidence.items()):
        if len(e['signs'])!=1:continue
        sign=next(iter(e['signs']))
        if t in olookup:
            edge_tf.append(rlookup[s]);edge_gene.append(olookup[t]);edge_sign.append(sign);edge_conf.append(e['confidence'])
        if s in rlookup and t in rlookup:rgraph[rlookup[s],rlookup[t]]=sign*e['confidence']
    rgraph/=np.maximum(np.abs(rgraph).sum(1,keepdims=True),1.)
    if not edge_tf:raise ValueError('no signed links reach the output axis')
    if len(set(zip(edge_tf,edge_gene)))!=len(edge_tf):raise ValueError('duplicate readout pairs')
    root=np.asarray([rlookup.get(h,-1) for h in ids],np.int64)
    role=np.stack([(root>=0).astype(np.float32),np.log1p(np.asarray(ppi.sum(1)).ravel()),
                   np.asarray(operators['complex'].getnnz(1)>0,dtype=np.float32)],1)
    role[:,1]/=max(float(role[rows['fit'],1].std()),1e-6)
    blocks.append(torch.from_numpy(role));names.append('role')
    query_rows=np.concatenate([rows[k] for k in ('fit','tune','hold')]);query_lookup=np.full(len(ids),-1,np.int64);query_lookup[query_rows]=np.arange(len(query_rows))
    union=ppi.copy().tocsr()
    for name,g in operators.items():
        if name!='ppi':union=union+g+g.T
    union=union.tocsr();union.data[:]=1.;union.setdiag(0);union.eliminate_zeros();union.sort_indices()
    count=65;candidate=np.zeros((len(query_rows),count),np.int64);valid=np.zeros_like(candidate,dtype=bool)
    rng=np.random.default_rng(81173)
    for i,row in enumerate(query_rows):
        neighbors=union.indices[union.indptr[row]:union.indptr[row+1]]
        if len(neighbors)>count-1:neighbors=np.sort(rng.choice(neighbors,count-1,replace=False))
        nodes=np.r_[row,neighbors];candidate[i,:len(nodes)]=nodes;valid[i,:len(nodes)]=True;candidate[i,len(nodes):]=row
    induced=[]
    for name,g in operators.items():
        values=np.zeros((len(query_rows),count,count),np.float32)
        for i,nodes in enumerate(candidate):
            local=g[nodes][:,nodes].toarray();local*=valid[i,:,None]*valid[i,None,:];values[i]=local
        induced.append(torch.from_numpy(values))
        sp.save_npz(out/(name+'_operator.npz'),g)
    with np.load(data['paths']['control']) as z:
        controls={s:(z['cluster_probability_'+s]@z['cluster_decoder']).astype(np.float32) for s in ('fit','tune','hold')}
    with np.load(data['paths']['target']) as z:matched_tune=z['matched_delta_tune'].copy()
    variance=np.std(data['values'],axis=0).astype(np.float32);floor=max(float(np.sqrt(np.mean(variance**2)))*.1,1e-5)
    scale=np.maximum(variance,floor)
    pack={'blocks':blocks,'block_names':names,'operators':[tensor_graph(g) for g in operators.values()],
          'relation_names':list(operators),'induced':induced,'candidate_nodes':torch.from_numpy(candidate),'candidate_valid':torch.from_numpy(valid),
          'query_lookup':torch.from_numpy(query_lookup),'root_regulator':torch.from_numpy(root),
          'regulator_graph':torch.from_numpy(rgraph),'edge_tf':torch.tensor(edge_tf),'edge_gene':torch.tensor(edge_gene),
          'edge_sign':torch.tensor(edge_sign,dtype=torch.float32),'edge_confidence':torch.tensor(edge_conf),
          'rows':{s:torch.from_numpy(v) for s,v in rows.items()},'controls':{s:torch.from_numpy(v) for s,v in controls.items()},
          'fit_values':torch.from_numpy(data['values']),'fit_response':torch.from_numpy(data['response']),
          'tune_values':torch.from_numpy(matched_tune),'tune_truth':torch.from_numpy(data['truth']),
          'tune_shift':torch.from_numpy(data['shift']),'hold_shift':torch.from_numpy(hold['shift']),
          'mean':torch.from_numpy(data['values'].mean(0)),'output_scale':torch.from_numpy(scale),
          'ids':ids,'regulator_ids':np.asarray(regs),'gene_ids':hold['genes'],'axes':{'fit':data['axis'],'tune':data['tune_axis'],'hold':hold['axis']},
          'alphagenome':'pending_locked_gene_source'}
    torch.save(pack,out/'prepared.pt')
    receipt={'schema':'rico.regulatory-upgrade.prepared.v1','context_nodes':len(ids),'regulators':len(regs),
             'signed_output_edges':len(edge_tf),'blocks':block_receipts,'relation_nonzeros':{k:g.nnz for k,g in operators.items()},
             'complex_incidence':complex_receipt,'source_hashes':source_hashes,'benchmark_manifest':data['manifest'],
             'parent_summary_sha256':PARENT_SHA,'prepared_sha256':base.sha(out/'prepared.pt'),
             'new_preprocessing_fit_only':True,'HOLD_truth_opened':False,'selection_contract_sha256':base.sha(PLAN),
             'alphagenome_status':'pending_locked_gene_source','original_artifacts_modified':False,
             'graph_semantics':'PPI and CORUM unsigned; regulatory sign separated; outgoing direct signed readout unpruned',
             'graph_edge_budget_per_recipient':64,'candidate_context_nodes':65,
             'representation_preprocessing':'FIT-only per-block PCA64 shared by linear and nonlinear models; raw-source PCA artifacts saved',
             'old_GRN_diffusion_used':False,'old_custom_GPU_PPI_SVD_used':False,
             'whole_campaign_freeze_allowed':False,'commit':os.environ.get('GITHUB_SHA')}
    base.save_json(out/'prepared_receipt.json',receipt);base.log('UPGRADE_PREPARED',receipt)


def load_pack(out:Path,device='cuda',need_induced=False):
    p=torch.load(out/'prepared.pt',map_location='cpu',weights_only=False)
    for k,v in list(p.items()):
        if k=='induced' and not need_induced:continue
        if isinstance(v,torch.Tensor):p[k]=v.to(device)
        elif isinstance(v,list) and v and isinstance(v[0],torch.Tensor):p[k]=[x.to(device) for x in v]
        elif isinstance(v,dict) and v and all(isinstance(x,torch.Tensor) for x in v.values()):p[k]={s:x.to(device) for s,x in v.items()}
    return p

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();prepare(args.output)
