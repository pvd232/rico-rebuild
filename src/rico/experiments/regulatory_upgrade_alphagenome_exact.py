"""Hash-identical archived AlphaGenome; FIT-only positional PCA; matched ablations."""
from __future__ import annotations
import argparse,gc,hashlib,json,os,shutil,zipfile
from pathlib import Path
import numpy as np
import torch

SOURCE_SHA='e264975ae3d6ba58f276788a4b85d08019ef3894d16334ad9a7501c42cb297e3'
MODALITIES=('CHIP_TF','ATAC','CHIP_HISTONE','CAGE','RNA_SEQ')
LEVELS=('matched_off','tf','multimodal')
LOCK=Path('experiments/regulatory_final_sweep/alphagenome_exact_source.lock.json')


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def save(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2,sort_keys=True)+'\n');tmp.replace(p)


def restore(cache):
    from google.cloud import storage
    lock=json.loads(LOCK.read_text());cache.mkdir(parents=True,exist_ok=True)
    p=cache/'ALPHAGENOME_CIS_LOCAL_CACHE_V408_PERTS_FULL2057.npz'
    if not p.exists():
        if shutil.disk_usage(cache).free<2_000_000_000:raise RuntimeError('Insufficient space for verified source and memmap')
        ref=lock['gcs'];blob=storage.Client().bucket(ref['bucket']).blob(ref['key'],generation=int(ref['generation']))
        tmp=p.with_suffix('.download.tmp');blob.download_to_filename(str(tmp),if_generation_match=int(ref['generation']),timeout=300)
        if sha(tmp)!=SOURCE_SHA:raise ValueError('Downloaded source differs from registered original')
        tmp.replace(p)
    if p.stat().st_size!=lock['bytes'] or sha(p)!=SOURCE_SHA:raise ValueError('Original AlphaGenome source mismatch')
    return p,lock


def metadata(p):
    # Legacy object metadata is deserialized only after verifying its enclosing hash.
    if sha(p)!=SOURCE_SHA:raise ValueError('Unverified legacy archive')
    with np.load(p,allow_pickle=True) as z:
        meta={k:z[k].copy() for k in ('genes','resolved_genes','intervals','feature_names','feature_groups','track_names','output_types','coverage_mask')}
        provenance=z['metadata_json'].item()
    if isinstance(provenance,str):provenance=json.loads(provenance)
    if not isinstance(provenance,dict) or provenance.get('provider')!='alphagenome':raise ValueError('Provider metadata missing')
    names=meta['feature_names'].astype(str);groups=meta['feature_groups'].astype(str);tracks=meta['track_names'].astype(str)
    if len(meta['genes'])!=2057 or names.shape!=(171520,) or groups.shape!=names.shape or tracks.shape!=names.shape:raise ValueError('Source axes differ')
    if len(np.unique(names))!=len(names):raise ValueError('Duplicate feature IDs')
    report={'provider_metadata':provenance,'covered_genes':int(meta['coverage_mask'].sum()),'modalities':{}}
    for mod in MODALITIES:
        ix=groups=='alphagenome.'+mod;t=np.unique(tracks[ix])
        if not ix.any() or not all('EFO_0002067' in s for s in t):raise ValueError('Missing or non-K562 modality: '+mod)
        if not all('.bin_' in s and '.relbp_' in s for s in names[ix]):raise ValueError('Positional axis metadata missing')
        report['modalities'][mod]={'columns':int(ix.sum()),'track_count':len(t),'track_labels':t.tolist(),'first_feature':str(names[ix][0]),'last_feature':str(names[ix][-1])}
    covered=meta['coverage_mask'].astype(bool)
    lengths=[int(b)-int(a) for _,a,b,_ in meta['intervals'][covered]]
    if any(v!=16384 for v in lengths):raise ValueError('Source gene windows changed')
    report.update({'biosample_id':'EFO:0002067','biosample':'K562','interval_length_bp':16384,
        'aggregation':'original positions and strands retained before FIT-only PCA','track_features_are_not_signed_GRN':True})
    return meta,report


def pca(x,coverage,fit,path,seed,device='cuda',dimensions=64):
    fit=fit[coverage[fit]]
    if len(fit)<2 or len(np.unique(fit))!=len(fit):raise ValueError('PCA requires unique covered FIT rows')
    torch.manual_seed(seed)
    if device=='cuda':torch.cuda.manual_seed_all(seed);torch.backends.cuda.matmul.allow_tf32=False;torch.set_float32_matmul_precision('highest')
    f=torch.as_tensor(np.array(x[fit],dtype=np.float32),device=device);valid=torch.isfinite(f);count=valid.sum(0)
    mean=torch.where(valid,f,0).sum(0)/count.clamp_min(1)
    variance=torch.where(valid,(f-mean).square(),0).sum(0)/count.clamp_min(1);sd=variance.sqrt()
    scale=sd.clamp_min(max(float(variance.mean().sqrt())*.01,1e-6));active=(count>=2)&(sd>1e-8)
    f=torch.where(valid,(f-mean)/scale,0);f[:,~active]=0
    q=min(dimensions+16,len(fit)-1,f.shape[1]);_,singular,projection=torch.pca_lowrank(f,q=q,center=False,niter=4)
    rank=min(dimensions,q);projection=projection[:,:rank].contiguous();zfit=f@projection;ps=zfit.std(0,correction=0)
    post=ps.clamp_min(max(float(ps.square().mean().sqrt())*.01,1e-4));out=np.zeros((len(x),dimensions+2),np.float32)
    del f,valid,zfit
    for start in range(0,len(x),128):
        stop=min(start+128,len(x));a=torch.as_tensor(np.array(x[start:stop],dtype=np.float32),device=device)
        mask=torch.isfinite(a)&torch.as_tensor(coverage[start:stop],device=device)[:,None]
        a=torch.where(mask,(a-mean)/scale,0);a[:,~active]=0
        out[start:stop,:rank]=((a@projection)/post).cpu().numpy();out[start:stop,dimensions]=coverage[start:stop]
        out[start:stop,dimensions+1]=mask.float().mean(1).cpu().numpy()
    if not np.isfinite(out).all():raise ValueError('Nonfinite PCA features')
    np.savez_compressed(path,mean=mean.cpu().numpy(),scale=scale.cpu().numpy(),active=active.cpu().numpy(),
        projection=projection.cpu().numpy(),projection_scale=post.cpu().numpy(),fit_rows=fit,
        singular_values=singular.cpu().numpy(),rank=rank,features=out)
    del projection,singular,mean,scale,active,post,a,mask;gc.collect()
    if device=='cuda':torch.cuda.empty_cache()
    return out


def check(folder,base_data=None):
    m=json.loads((folder/'bundle.json').read_text())
    if m['source_sha256']!=SOURCE_SHA:raise ValueError('Wrong original AlphaGenome source')
    for name,digest in m['files'].items():
        if sha(folder/name)!=digest:raise ValueError('AlphaGenome bundle file changed: '+name)
    if base_data is not None and json.loads((base_data/'prepared_receipt.json').read_text())['prepared_sha256']!=m['base_prepared_sha256']:raise ValueError('Wrong base/FIT axis')
    return m


def prepare(base_data,out,cache):
    from rico.experiments import regulatory_source_features as sources
    from rico.experiments.regulatory_upgrade_campaign import publish
    out.mkdir(parents=True,exist_ok=True)
    if (out/'bundle.json').exists():check(out,base_data);return
    receipt=json.loads((base_data/'prepared_receipt.json').read_text())
    if sha(base_data/'prepared.pt')!=receipt['prepared_sha256']:raise ValueError('Base tensor checksum mismatch')
    pack=torch.load(base_data/'prepared.pt',map_location='cpu',weights_only=False)
    source,lock=restore(cache);meta,report=metadata(source);save(out/'source_schema.json',report)
    value_file=cache/'values.npy'
    value_receipt=cache/'values_digest.json'
    if value_file.exists() and value_receipt.exists():
        vr=json.loads(value_receipt.read_text())
        if vr['source_sha256']!=SOURCE_SHA or sha(value_file)!=vr['values_sha256']:raise ValueError('Cached raw values changed')
    else:
        tmp=value_file.with_suffix('.npy.tmp')
        with zipfile.ZipFile(source) as z,z.open('values.npy') as src,tmp.open('wb') as dst:shutil.copyfileobj(src,dst,8*1024*1024)
        tmp.replace(value_file)
        save(value_receipt,{'source_sha256':SOURCE_SHA,'values_sha256':sha(value_file)})
    raw=np.load(value_file,mmap_mode='r',allow_pickle=False)
    if raw.shape!=(2057,171520) or raw.dtype!=np.float32:raise ValueError('Wrong positional matrix')
    store=sources.Sources(out/'identity_source');registry=sources.Registry(store.get('download_hgnc_complete_set','source'))
    lookup={};covered=meta['coverage_mask'].astype(bool)
    for i,(original,resolved) in enumerate(zip(meta['genes'],meta['resolved_genes'])):
        a,_=registry.resolve(str(original));b,_=registry.resolve(str(resolved))
        if a is not None and b is not None and a!=b:raise ValueError('Gene alias disagreement: '+str(original))
        h=a if a is not None else b
        if h is None:continue
        if h in lookup and covered[i] and covered[lookup[h]]:raise ValueError('Duplicate covered canonical gene: '+h)
        if h not in lookup or covered[i]:lookup[h]=i
    ids=pack['ids'].astype(str);rowmap=np.asarray([lookup.get(h,-1) for h in ids],np.int64);fit=rowmap[pack['rows']['fit'].numpy()]
    if (fit<0).any():raise ValueError('FIT gene absent from registered full2057 cache')
    groups=meta['feature_groups'].astype(str);aligned={}
    for i,mod in enumerate(MODALITIES):
        columns=np.flatnonzero(groups=='alphagenome.'+mod);x=np.asarray(raw[:,columns],np.float32)
        f=pca(x,covered,fit,out/(mod+'_pca.npz'),92101+i);block=np.zeros((len(ids),66),np.float32);hit=rowmap>=0;block[hit]=f[rowmap[hit]];aligned[mod]=block
        print('AG_MODALITY_PREPARED',mod,x.shape,block.shape,flush=True);del x,f;gc.collect()
    np.savez_compressed(out/'blocks.npz',ids=ids,**aligned)
    np.savez_compressed(out/'source_axes.npz',genes=meta['genes'].astype(str),resolved_genes=meta['resolved_genes'].astype(str),
        feature_names=meta['feature_names'].astype(str),feature_groups=groups,track_names=meta['track_names'].astype(str),
        intervals=meta['intervals'].astype(str),coverage=covered,node_to_source_row=rowmap)
    save(out/'source_lock.json',lock)
    m={'schema':'rico.alphagenome.original-cache.bundle.v1','source_sha256':SOURCE_SHA,
        'base_prepared_sha256':receipt['prepared_sha256'],'FIT_only_PCA':True,'HOLD_truth_opened':False,
        'levels':list(LEVELS),'modalities':list(MODALITIES),'widths':{k:list(v.shape) for k,v in aligned.items()},
        'ablation_capacity_policy':'all levels have five 66-column blocks; ablated features AND masks are zeroed',
        'missing_context_nodes':int((rowmap<0).sum()),'files':{p.name:sha(p) for p in out.iterdir() if p.is_file()},
        'native_viper_stage_execution':False,'source_identical_to_registered_artifact':True}
    save(out/'bundle.json',m);publish(out,'experiments/regulatory_final_sweep/'+os.environ.get('GITHUB_RUN_ID','manual')+'/alphagenome_exact_features')
    print('ALPHAGENOME_BUNDLE_READY',json.dumps(m),flush=True)


def attach(pack,level,base_data):
    if level not in LEVELS:raise ValueError('Unsupported AlphaGenome level')
    folder=Path(os.environ['RICO_ALPHAGENOME_BUNDLE']);check(folder,base_data)
    with np.load(folder/'blocks.npz',allow_pickle=False) as z:
        np.testing.assert_array_equal(z['ids'],pack['ids'])
        for mod in MODALITIES:
            a=z[mod].copy()
            if level=='matched_off' or (level=='tf' and mod!='CHIP_TF'):a.fill(0)
            pack['blocks'].append(torch.from_numpy(a).to(pack['blocks'][0].device))
    pack['alphagenome']=level;pack['alphagenome_bundle_sha256']=sha(folder/'bundle.json');return pack


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--cache',type=Path,required=True)
    a=p.parse_args();prepare(a.data,a.output,a.cache)
