"""Immutable cloud restoration and response-independent graph construction."""
from pathlib import Path
import concurrent.futures, hashlib, shutil
import numpy as np
import scipy.sparse as sp
import torch
from rico.research.architecture_sweep.io import read,write,sha

FREEZE='0d7e85304cee1bec96f263e081f37319e0588aefc65c0dee57aea4db18f1bac7'
DATA_SHA='ba704df62ba7739a0ff74394b2dfedb3784b21fb35d93bb8ca0d0339f4cd7c47'
SEEDS=(123457,123458,123459)

def restore(root):
    from viper.gcs import GcsProvider
    from viper.references import GcsStageResultSnapshotRef
    root.mkdir(parents=True,exist_ok=True)
    ref=read('provenance/asymmetric_clean_recovery/frozen/cloud_snapshot.ref.json')
    snap=GcsStageResultSnapshotRef(**ref['snapshot']);inc=root/'incumbent';inc.mkdir(exist_ok=True)
    provider=GcsProvider(inc,snap.bucket)
    def get(rel,digest=None):
        path=inc/rel
        if path.exists() and (digest is None or sha(path)==digest):return
        raw=provider.fetch(provider.file_ref(snap,ref['model_prefix']+rel))
        if digest and hashlib.sha256(raw).hexdigest()!=digest:raise ValueError('Cloud hash: '+rel)
        path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(raw)
    get('frozen.json',FREEZE);manifest=read(inc/'frozen.json')
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(lambda item:get(*item),manifest['artifact_sha256'].items()))
    write(inc/'cloud_snapshot.ref.json',ref)
    ref=read('provenance/architecture_sweep_clean_v2/launch/data_cloud.ref.json')
    snap=GcsStageResultSnapshotRef(**ref['snapshot']);dest=root/'data';dest.mkdir(exist_ok=True)
    provider=GcsProvider(dest,snap.bucket)
    cache=Path('/home/machina/rico-controlstate-stopping-experiment/architecture_controls_audit/36159375774/data')
    for name in ('prepared.pt','prepared_receipt.json','scoring_source.json'):
        item=next(x for x in ref['files'] if x['path'].endswith('/'+name));path=dest/name
        if path.exists() and sha(path)==item['sha256']:continue
        if (cache/name).exists() and sha(cache/name)==item['sha256']:shutil.copy2(cache/name,path)
        else:
            raw=provider.fetch(provider.file_ref(snap,item['path']))
            if hashlib.sha256(raw).hexdigest()!=item['sha256']:raise ValueError('Prepared cloud hash')
            path.write_bytes(raw)
    if sha(dest/'prepared.pt')!=DATA_SHA:raise ValueError('Wrong clean prepared data')
    write(dest/'cloud_source.ref.json',ref)
    scoring=read(dest/'scoring_source.json')
    if sha(scoring['scoring_path'])!=scoring['scoring_sha256']:raise ValueError('Scoring source differs')
    return inc

def graphs(p):
    n=len(p['ids']);sources=[];codes=[];types=[]
    for i,operator in enumerate(p['operators']):
        a=operator.coalesce();ix=a.indices().numpy();val=a.values().numpy()
        csr=sp.csr_matrix((val,(ix[0],ix[1])),shape=(n,n));rr=[];cc=[]
        for row in range(n):
            lo,hi=csr.indptr[row:row+2];chosen=np.argsort(-csr.data[lo:hi],kind='stable')[:20]+lo
            rr.extend([row]*len(chosen));cc.extend(csr.indices[chosen])
        rr=np.asarray(rr,np.int64);cc=np.asarray(cc,np.int64)
        base=np.unique(np.r_[rr*n+cc,np.arange(n)*(n+1)])
        sources.append((torch.from_numpy(base//n),torch.from_numpy(base%n),None))
        codes.append(rr*n+cc);types.append(np.full(len(rr),i,np.int64))
    r=len(sources);codes.append(np.arange(n)*(n+1));types.append(np.full(n,r,np.int64))
    def union(c,t):
        unique,inverse=np.unique(np.concatenate(c),return_inverse=True)
        feature=np.zeros((len(unique),r+2),np.float32)
        feature[inverse,np.concatenate(t)]=1
        return (torch.from_numpy(unique//n),torch.from_numpy(unique%n),torch.from_numpy(feature))
    p['relation_graphs']=sources;p['union']=union(codes,types)
    rng=np.random.default_rng(52921);extra=[]
    for _ in range(2):
        order=rng.permutation(n);nxt=np.roll(order,1)
        extra.extend([order*n+nxt,nxt*n+order])
    codes.append(np.concatenate(extra));types.append(np.full(4*n,r+1,np.int64))
    p['union_shortcuts']=union(codes,types)
    dst,src,feature=p['union_shortcuts'];perm=torch.from_numpy(np.random.default_rng(71923).permutation(n))
    p['rewired']=(perm[dst],perm[src],feature)
    return p

def load(root,device='cuda'):
    if sha(root/'data/prepared.pt')!=DATA_SHA:raise ValueError('Input data drift')
    p=torch.load(root/'data/prepared.pt',map_location='cpu',weights_only=False)
    p=graphs(p)
    # This first corrective comparison is AG-off. Context AG expansion is separate.
    p.pop('ag_blocks',None);p.pop('induced',None)
    p.pop('operators',None)
    def move(x):
        if isinstance(x,torch.Tensor):return x.to(device)
        if isinstance(x,dict):return {k:move(v) for k,v in x.items()}
        if isinstance(x,(list,tuple)):return type(x)(move(v) for v in x)
        return x
    return move(p)
