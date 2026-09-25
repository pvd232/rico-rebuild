"""Attach verified original AlphaGenome tracks to the fixed scientific context.

No API recomputation, no historical supervised AG97 embedding, no HOLD labels.
Mean-pool all stored spatial coordinates of each named track, independently per
modality. Save track axes, region metadata, masks and FIT-only PCA transforms.
"""
from __future__ import annotations
import argparse,collections,gc,hashlib,json,os,shutil
from pathlib import Path
import numpy as np
import torch
from rico.experiments import regulatory_upgrade_data as data
from rico.experiments import regulatory_source_features as sources
from rico.experiments import regulatory_upgrade_campaign as campaign
from rico.experiments import asymmetric_family64_oof as base

SHA='e264975ae3d6ba58f276788a4b85d08019ef3894d16334ad9a7501c42cb297e3'
MODALITIES=('CHIP_TF','RNA_SEQ','ATAC','CHIP_HISTONE')


def pool(raw,groups,tracks,group):
    columns=np.flatnonzero(groups==group)
    if not len(columns):raise ValueError('missing original modality '+group)
    axis=sorted(set(tracks[columns]));lookup={t:i for i,t in enumerate(axis)}
    # Sparse reduction matrix keeps positions distinct until this declared mean.
    import scipy.sparse as sp
    ix=np.array([lookup[t] for t in tracks[columns]],dtype=np.int64)
    count=np.bincount(ix,minlength=len(axis))
    op=sp.csr_matrix((1./count[ix],(np.arange(len(columns)),ix)),shape=(len(columns),len(axis)))
    out=np.empty((len(raw),len(axis)),np.float32)
    for start in range(0,len(raw),64):out[start:start+64]=raw[start:start+64,columns]@op
    return out,np.asarray(axis),count


def prepare(source_file,base_path,out):
    out.mkdir(parents=True,exist_ok=True)
    if (out/'prepared.pt').exists():
        r=json.loads((out/'prepared_receipt.json').read_text())
        if base.sha(out/'prepared.pt')!=r['prepared_sha256']:raise ValueError('modified AG preparation')
        return
    if base.sha(source_file)!=SHA:raise ValueError('wrong original AlphaGenome bytes')
    source_receipt=json.loads((source_file.parent/'alphagenome_restoration_receipt.json').read_text())
    if source_receipt['sha256']!=SHA or not source_receipt['object_checksum_verified']:raise ValueError('unverified restore')
    pinned=json.loads((base_path/'prepared_receipt.json').read_text())
    if base.sha(base_path/'prepared.pt')!=pinned['prepared_sha256']:raise ValueError('base input checksum changed')
    p=torch.load(base_path/'prepared.pt',map_location='cpu',weights_only=False)
    store=sources.Sources(out);registry=sources.Registry(store.get('download_hgnc_complete_set','source'))
    with np.load(source_file,allow_pickle=True) as z:
        expected={'genes','resolved_genes','intervals','values','feature_names','feature_groups','track_names','output_types','coverage_mask','metadata_json'}
        if not expected.issubset(z.files):raise ValueError('incomplete original cache schema')
        genes=z['genes'].astype(str);resolved=z['resolved_genes'].astype(str);intervals=z['intervals'].copy()
        groups=z['feature_groups'].astype(str);tracks=z['track_names'].astype(str)
        coverage=z['coverage_mask'].astype(bool);metadata=str(z['metadata_json'].reshape(-1)[0]);raw=z['values']
        feature_names=z['feature_names'].astype(str);output_types=z['output_types'].astype(str)
    if raw.shape!=(2057,171520):raise ValueError('original AG dimensions changed')
    if groups.shape!=tracks.shape or groups.shape!=(raw.shape[1],):raise ValueError('AG track axes misaligned')
    if not np.isfinite(raw[coverage]).all():raise ValueError('nonfinite covered original AG values')
    # Biosample gate must be grounded in the embedded request, not the filename.
    normalized=metadata.lower().replace('_',':')
    if 'k562' not in normalized and 'efo:0002067' not in normalized:
        (out/'unresolved_biosample_metadata.txt').write_text(metadata)
        raise ValueError('K562 biosample is not documented in original request metadata')
    id_to_rows=collections.defaultdict(list)
    for i,g in enumerate(genes):
        h,_=registry.resolve(g)
        if h is None:h,_=registry.resolve(resolved[i])
        if h is not None and coverage[i]:id_to_rows[h].append(i)
    diagnostics={};new_names=[]
    for modality in MODALITIES:
        matches=[g for g in np.unique(groups) if g.split('.')[-1]==modality]
        if len(matches)!=1:raise ValueError('ambiguous modality '+modality)
        pooled,track_axis,position_count=pool(raw,groups,tracks,matches[0])
        x=np.full((len(p['ids']),pooled.shape[1]),np.nan,np.float32);mask=np.zeros(len(x),bool)
        for row,h in enumerate(p['ids']):
            source_rows=id_to_rows.get(str(h),[])
            if len(source_rows)==1:x[row]=pooled[source_rows[0]];mask[row]=True
            elif len(source_rows)>1:
                subset=pooled[source_rows]
                if np.all(subset==subset[:1]):x[row]=subset[0];mask[row]=True
        name='ag_'+modality.lower()
        encoded,receipt=data.pca_block(x,mask,p['rows']['fit'].numpy(),out/(name+'_pca.npz'),dimensions=64)
        p['blocks'].append(torch.from_numpy(encoded));p['block_names'].append(name);new_names.append(name)
        np.savez_compressed(out/(name+'_track_axis.npz'),track_names=track_axis,pooled_position_count=position_count)
        diagnostics[name]={**receipt,'tracks':len(track_axis),'stored_positions':len(np.flatnonzero(groups==matches[0])),
           'pooling':'arithmetic mean over all stored spatial coordinates per named track',
           'node_axis':'unchanged full-context canonical HGNC; missing nodes retained and explicitly masked',
           'perturbation_coverage':{s:int(mask[p['rows'][s].numpy()].sum()) for s in ('fit','tune','hold')}}
        del pooled,x;gc.collect()
    del raw;gc.collect()
    p['alphagenome_blocks']={'tf':['ag_chip_tf'],'multimodal':new_names};p['alphagenome']='verified_original_gene_track_cache'
    np.savez_compressed(out/'original_source_axes.npz',genes=genes,resolved_genes=resolved,intervals=intervals,
                        coverage_mask=coverage,feature_groups=groups,track_names=tracks,feature_names=feature_names,output_types=output_types)
    (out/'original_metadata.json').write_text(metadata+'\n')
    shutil.copy2(source_file.parent/'alphagenome_restoration_receipt.json',out/'raw_source_receipt.json')
    torch.save(p,out/'prepared.pt')
    receipt={**pinned,'prepared_sha256':base.sha(out/'prepared.pt'),'base_prepared_sha256':pinned['prepared_sha256'],
       'base_data_path':str(base_path),'alphagenome_status':'verified_original_gene_track_cache',
       'original_cache_sha256':SHA,'alphagenome_blocks':diagnostics,'raw_source_receipt':source_receipt,
       'inference_context_rows_unchanged':True,'HOLD_truth_opened':False,'whole_campaign_freeze_allowed':False}
    base.save_json(out/'prepared_receipt.json',receipt)
    campaign.publish(out,'experiments/regulatory_final_sweep/'+os.environ.get('GITHUB_RUN_ID','manual')+'/alphagenome_prepared')
    base.log('ALPHAGENOME_READY',{'modalities':diagnostics,'prepared_sha256':receipt['prepared_sha256']})


def bind_original():
    """Add source modality selection without altering the launched no-AG cohort."""
    original_load=campaign.load_data
    original_configs=campaign.configs
    def load(path,induced):
        p=original_load(path,induced);level=os.environ['RICO_ALPHA_LEVEL'];required=p.get('alphagenome_blocks',{}).get(level)
        if not required:raise ValueError('required AlphaGenome tensors absent')
        keep=[i for i,n in enumerate(p['block_names']) if not n.startswith('ag_') or n in required]
        p['blocks']=[p['blocks'][i] for i in keep];p['block_names']=[p['block_names'][i] for i in keep]
        return p
    campaign.load_data=load
    return original_configs


def main():
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=('prepare','train','verify'))
    ap.add_argument('--source',type=Path);ap.add_argument('--base',type=Path);ap.add_argument('--data',type=Path)
    ap.add_argument('--output',required=True,type=Path);ap.add_argument('--index',type=int,default=0)
    ap.add_argument('--seed',type=int,default=123457);ap.add_argument('--level',choices=('tf','multimodal'),default='tf');a=ap.parse_args()
    if a.phase=='prepare':prepare(a.source,a.base,a.output);return
    os.environ['RICO_ALPHA_LEVEL']=a.level;original=bind_original()
    if a.phase=='verify':campaign.verify(a.data,a.output);return
    # Explicit per-candidate orchestration avoids the no-AG guard in the old runner.
    cfg=original('core',a.level)[a.index];out=a.output;out.mkdir(parents=True,exist_ok=True);folder=out/cfg.name
    resolved={'config':cfg.record(),'seed':a.seed,'source_receipt':json.loads((a.data/'prepared_receipt.json').read_text()),
              'code':{**campaign.code_refs(),__file__:base.sha(Path(__file__))},'final_freeze_allowed':False}
    base.save_json(out/'resolved_sweep.json',resolved)
    p=campaign.load_data(a.data,False);r=campaign.train_one(p,cfg,a.seed,folder)
    del p;gc.collect();torch.cuda.empty_cache()
    import subprocess,sys
    subprocess.run([sys.executable,'-u','-m','rico.experiments.regulatory_upgrade_alphagenome_data','verify',
        '--data',str(a.data),'--output',str(folder),'--level',a.level],check=True)
    campaign.publish(folder,'experiments/regulatory_final_sweep/'+os.environ.get('GITHUB_RUN_ID','manual')+'/'+str(a.seed)+'/'+cfg.name)

if __name__=='__main__':main()
