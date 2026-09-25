"""One immutable AG bank; context exposure is the paired intervention."""
from pathlib import Path
import shutil
import numpy as np
import torch
from .attention import ordered_graph
from rico.research.matched_identity.inputs import DATA_SHA, graphs
from rico.research.architecture_sweep.io import read, write, sha

MODALITIES = ('CHIP_TF', 'ATAC', 'CHIP_HISTONE', 'RNA_SEQ')
REVISION = 'f22639591e5df74df8affd9e477ca85e805fdea4'


def prepare_features(root, source):
    source = Path(source)
    verified, spec = read(source/'verified.json'), read(source/'spec.json')
    if verified.get('status') != 'VERIFIED_CONTEXT_FEATURES':
        raise ValueError('Incomplete AlphaGenome bank is not eligible')
    if spec['repo'] != 'pvd232/MANTRA' or spec['revision'] != REVISION:
        raise ValueError('AlphaGenome source revision differs')
    if verified['covered_genes'] != 16358 or verified['HOLD_response_labels_read']:
        raise ValueError('AlphaGenome coverage or split contract differs')
    if sha(source/'blocks.npz') != verified['feature_sha256']:
        raise ValueError('AlphaGenome feature hash differs')
    cloud = read(source/'cloud_snapshot.ref.json')
    if not cloud['all_cloud_files_verified']:
        raise ValueError('Source must be published and byte-verified first')
    dest = root/'alphagenome'; dest.mkdir(parents=True, exist_ok=True)
    names=['blocks.npz','verified.json','spec.json','cloud_snapshot.ref.json']
    names += [m.lower()+'_pca.npz' for m in MODALITIES]
    for name in names:
        item=next(x for x in cloud['files'] if x['path'].endswith('/'+name)) if name!='cloud_snapshot.ref.json' else None
        if item and sha(source/name)!=item['sha256']:
            raise ValueError('Published source file differs: '+name)
        target=dest/name
        if target.exists() and sha(target)!=sha(source/name):
            raise ValueError('Refusing to change feature inputs for an existing run')
        shutil.copy2(source/name,target)
    write(dest/'feature_lock.json',{'source_revision':REVISION,'cloud_snapshot':cloud['snapshot'],
          'hashes':{name:sha(dest/name) for name in names},'same_transform_in_both_scopes':True})


def load(root, device='cuda', allow_fixture=False):
    if sha(root/'data/prepared.pt')!=DATA_SHA:
        raise ValueError('Prepared inputs changed')
    p=torch.load(root/'data/prepared.pt',map_location='cpu',weights_only=False)
    p=graphs(p)
    for key in ('operators','induced','ag_blocks','relation_graphs'):
        p.pop(key,None)
    n=len(p['ids'])
    for key in ('union','union_shortcuts','rewired'):
        p[key]=ordered_graph(p[key],n)
    lock=read(root/'alphagenome/feature_lock.json')
    for name,digest in lock['hashes'].items():
        if sha(root/'alphagenome'/name)!=digest:
            raise ValueError('Pinned AG input differs: '+name)
    if lock.get('test_fixture') and not allow_fixture:
        raise ValueError('Test fixture cannot enter production training')
    with np.load(root/'alphagenome/blocks.npz',allow_pickle=False) as z:
        np.testing.assert_array_equal(z['hgnc_ids'].astype(str),p['ids'].astype(str))
        coverage=z['coverage'].astype(bool)
        p['ag_blocks']={m:torch.from_numpy(z[m.lower()].copy()) for m in MODALITIES}
        for m,x in p['ag_blocks'].items():
            if x.shape!=(n,66) or not bool(torch.isfinite(x).all()):
                raise ValueError('Invalid AG shape or nonfinite feature')
            if bool(x[~coverage].any()):
                raise ValueError('Missing rows must be masked, not imputed')
    p['perturbation_mask']=torch.zeros(n,dtype=torch.bool)
    p['perturbation_mask'][torch.cat([p['rows'][s] for s in ('fit','tune','hold')])]=True
    def move(x):
        if isinstance(x,torch.Tensor):return x.to(device)
        if isinstance(x,dict):return {k:move(v) for k,v in x.items()}
        if isinstance(x,(list,tuple)):return type(x)(move(v) for v in x)
        return x
    return move(p)


def level(p,cfg):
    d=dict(p);d['blocks']=list(p['blocks'])
    for modality in MODALITIES:
        x=p['ag_blocks'][modality]
        if cfg.alphagenome=='off' or (cfg.alphagenome=='tf' and modality!='CHIP_TF'):
            x=torch.zeros_like(x)
        elif cfg.context_scope=='targets':
            x=x*p['perturbation_mask'][:,None]
        elif cfg.context_scope!='full':
            raise ValueError('Unknown context scope')
        d['blocks'].append(x)
    return d
