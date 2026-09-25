"""Recover context features from archived 1Mb tracks, with source-byte verification.
No AlphaGenome API calls, no response labels, no fabricated missing rows.
Each feature is a 1kb mean in a strand-oriented 16kb TSS window. TF channels keep
original numerical ordering; this module does not invent TF-to-channel labels.
"""
import argparse,collections,concurrent.futures,gzip,hashlib,json,os,shutil,time
from pathlib import Path
import numpy as np
import numcodecs
import requests
from huggingface_hub import hf_hub_url
from huggingface_hub.utils import build_hf_headers
from rico.research.architecture_sweep.io import read,write,sha,publish

SOURCE=Path('provenance/alphagenome_context_recovery')
MODALITIES=('chip_tf','atac','chip_histone','rna_seq')

def document(path):
    if path.exists():return read(path)
    with gzip.open(str(path)+'.gz','rt') as f:return json.load(f)

def download(item,source):
    url=hf_hub_url(source['repo'],item['path'],repo_type='dataset',revision=source['revision'])
    for attempt in range(6):
        try:
            response=requests.get(url,headers=build_hf_headers(),timeout=(30,180))
            if response.status_code in (429,500,502,503,504):
                time.sleep(min(120,max(float(response.headers.get('Retry-After',0)),2**attempt)));continue
            response.raise_for_status();raw=response.content
            if len(raw)!=item['bytes']:raise ValueError('Source byte count differs')
            digest=hashlib.sha256(raw).hexdigest()
            if item.get('sha256'):
                if digest!=item['sha256']:raise ValueError('Source SHA256 differs')
            elif hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()!=item['git_blob_sha1']:
                raise ValueError('Source git blob identity differs')
            return raw,digest
        except requests.RequestException:
            if attempt==5:raise
            time.sleep(2**attempt)
    raise RuntimeError('Source requests exhausted retries')

def pool_window(array,start,end,strand):
    # Fractional bin overlaps preserve coordinates when TSS is not bin-aligned.
    step=1048576//len(array);result=[]
    for a,b in zip(np.arange(start,end,1024),np.arange(start+1024,end+1,1024)):
        lo=int(a//step);hi=int((b-1)//step)+1
        edge=np.arange(lo,hi)*step
        weight=np.minimum(b,edge+step)-np.maximum(a,edge)
        result.append(np.average(array[lo:hi],axis=0,weights=weight))
    result=np.asarray(result,np.float32)
    if strand=='-':result=result[::-1]
    return result.reshape(-1)

def extract_one(index,rows,out,source,lookup,schemas):
    path=out/'windows'/f'{index}.npz';receipt=path.with_suffix('.json')
    if path.exists() and receipt.exists():
        r=read(receipt)
        if sha(path)==r['features_sha256']:return r
    values={'hgnc_ids':np.asarray([r['hgnc_id'] for r in rows],dtype=str)};checks=[]
    for modality in MODALITIES:
        item=lookup[(modality,index)];raw,digest=download(item,source)
        schema=schemas[modality]
        array=np.frombuffer(numcodecs.get_codec(schema['compressor']).decode(raw),dtype=schema['dtype']).reshape(schema['chunks'])[0]
        if not np.isfinite(array).all():raise ValueError('Nonfinite source chunk')
        values[modality]=np.stack([pool_window(array,r['extract_start'],r['extract_end'],r['strand']) for r in rows])
        checks.append({'path':item['path'],'bytes':len(raw),'sha256':digest,'source_identity_verified':True})
        del array,raw
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,**values)
    tmp.replace(path)
    record={'source_row':index,'context_genes':len(rows),'checks':checks,'features_sha256':sha(path)}
    write(receipt,record);return record

def run(out,workers=4,limit=None):
    source=document(SOURCE/'chunk_source_manifest.json');plan=document(SOURCE/'window_extraction_plan.json')
    schemas=read(SOURCE/'array_schemas.json');grouped=collections.defaultdict(list)
    for row in plan:grouped[row['source_row']].append(row)
    lookup={(r['path'].split('/')[-2],int(r['path'].rsplit('/',1)[-1].split('.')[0])):r for r in source['files']}
    out.mkdir(parents=True,exist_ok=True)
    spec={'repo':source['repo'],'revision':source['revision'],'plan_sha256':sha(SOURCE/'window_extraction_plan.json.gz'),
        'source_manifest_sha256':sha(SOURCE/'chunk_source_manifest.json.gz'),'source_windows':len(grouped),
        'output_genes':len(plan),'aggregation':'16 x 1024bp means over +/-8192bp gene-span TSS; reverse positional bins for negative-strand genes',
        'track_axis':'original modality track index; no TF label inference','HOLD_truth_read':False,
        'new_Google_API_calls':0,'raw_chunks_cached':False,'source_commit':os.environ.get('GITHUB_SHA'),
        'raw_dataset_not_modified':True,'incumbent_not_modified':True,'limit':limit}
    write(out/'spec.json',spec);shutil.copy2(Path(__file__),out/'extraction.py')
    jobs=sorted(grouped.items());jobs=jobs if limit is None else jobs[:limit]
    started=time.monotonic();receipts=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(extract_one,i,rows,out,source,lookup,schemas) for i,rows in jobs]
        failures=[]
        for f in concurrent.futures.as_completed(futures):
            try:
                receipts.append(f.result())
            except Exception as exc:
                failures.append(type(exc).__name__)
                print('AG_WINDOW_FAILURE',json.dumps({'error_type':type(exc).__name__,'failures':len(failures)}),flush=True)
            if (len(receipts)+len(failures))%25==0 or len(receipts)+len(failures)==len(jobs):
                progress={'completed_windows':len(receipts),'failed_windows':len(failures),'planned_windows':len(jobs),'seconds':time.monotonic()-started}
                write(out/'progress.json',progress);print('AG_CONTEXT_PROGRESS',json.dumps(progress),flush=True)
    if failures:
        raise RuntimeError(f'{len(failures)} source windows failed; verified outputs are resumable; no incomplete bank published')
    if limit is not None:
        write(out/'smoke.json',{'verified_windows':len(receipts),'gene_rows':sum(r['context_genes'] for r in receipts),'source_chunks_verified':len(receipts)*4,'no_API_calls':True});return
    import torch
    from .inputs import DATA_SHA
    data=Path(os.environ.get('RICO_AG_CONTEXT_DATA','/home/machina/rico-controlstate-stopping-experiment/architecture_sweep_clean_v2/36155644456/data/prepared.pt'))
    if sha(data)!=DATA_SHA:raise ValueError('Context or FIT axis drift')
    pack=torch.load(data,map_location='cpu',weights_only=False);ids=pack['ids'].astype(str);lookup_id={h:i for i,h in enumerate(ids)}
    blocks={m:np.zeros((len(ids),16*schemas[m]['shape'][-1]),np.float32) for m in MODALITIES}
    covered=np.zeros(len(ids),bool)
    for index,_ in jobs:
        with np.load(out/'windows'/f'{index}.npz',allow_pickle=False) as z:
            rows=np.asarray([lookup_id[h] for h in z['hgnc_ids']])
            if covered[rows].any():raise ValueError('Duplicate context gene extraction')
            covered[rows]=True
            for m in MODALITIES:blocks[m][rows]=z[m]
    if int(covered.sum())!=len(plan):raise ValueError('Extraction incomplete')
    export=out/'export';export.mkdir(exist_ok=True)
    np.savez_compressed(export/'full_context_tracks.npz',hgnc_ids=ids,coverage=covered,**blocks)
    write(export/'spec.json',spec)
    from sklearn.utils.extmath import randomized_svd
    fit=pack['rows']['fit'].numpy();fit=fit[covered[fit]];projected={}
    for k,m in enumerate(MODALITIES):
        x=np.log1p(blocks[m].astype(np.float64));f=x[fit]
        mean=f.mean(0);sd=f.std(0);scale=np.maximum(sd,max(.01*float(np.sqrt(np.mean(sd**2))),1e-6))
        f=(f-mean)/scale;rank=min(64,len(f)-1,f.shape[1])
        _,_,v=randomized_svd(f,n_components=rank,random_state=82731+k,n_iter=5)
        post=np.maximum((f@v.T).std(0),1e-4);features=np.zeros((len(ids),66),np.float32)
        features[covered,:rank]=(((x[covered]-mean)/scale)@v.T)/post
        features[:,64:]=covered[:,None];projected[m]=features
        np.savez_compressed(export/(m+'_pca.npz'),mean=mean,scale=scale,projection=v,projection_scale=post,fit_rows=fit,rank=rank)
        del x,f
    np.savez_compressed(export/'blocks.npz',hgnc_ids=ids,coverage=covered,**projected)
    for name in ('window_extraction_plan.json.gz','chunk_source_manifest.json.gz','coverage_report.json','array_schemas.json','missing_context.json.gz'):
        shutil.copy2(SOURCE/name,export/name)
    shutil.copy2(Path(__file__),export/'extraction.py')
    with gzip.open(export/'verified_source_chunks.json.gz','wt') as f:json.dump(receipts,f)
    result={'status':'VERIFIED_CONTEXT_FEATURES','covered_genes':int(covered.sum()),'context_genes':len(ids),
        'all_selected_source_chunks_verified':True,'source_windows':len(jobs),'source_chunk_count':4*len(jobs),
        'HOLD_response_labels_read':False,'new_Google_API_calls':0,'source_context_length':1048576,
        'feature_region_length':16384,'feature_bin_width':1024,'track_names_inferred':False,
        'preprocessing':'log1p; covered FIT-only mean/std with 1% block-RMS floor; FIT-only PCA64 per modality',
        'whole_context_coverage':False,'incumbent_modified':False,'older_2057_cache_mixed':False,
        'feature_sha256':sha(export/'blocks.npz'),'raw_profile_sha256':sha(export/'full_context_tracks.npz')}
    write(export/'verified.json',result);ref=publish(export,'features/alphagenome_context_recovered/'+os.environ.get('GITHUB_RUN_ID','manual'))
    print('AG_CONTEXT_PINNED',json.dumps({'result':result,'snapshot':ref['snapshot']}),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True,type=Path);ap.add_argument('--workers',type=int,default=4);ap.add_argument('--limit',type=int)
    a=ap.parse_args()
    if os.environ.get('RUNNER_NAME')!='mantra-rico-l4':
        raise RuntimeError('This campaign is restricted to the original mantra-rico-l4 runner; no fallback')
    run(a.output,a.workers,a.limit)
