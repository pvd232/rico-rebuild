"""Post-selection error profiles using FIT-defined bins and pinned HGNC groups."""
from __future__ import annotations

import csv
import json
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

HGNC_SHA='54b5b60ab82d1640a66e98fb4eec2f30ba5807c2d5c684150f17f72554cd39aa'


def prepare_profiles(out, previous):
    c,stage=previous.c,previous.stage
    root=stage.ROOT/'graph_context_cloud_features/fixed_intrinsics_v1'
    manifest=c.panel.read_json(root/'source_manifest.json')
    rec=manifest['download_hgnc_complete_set/source']
    from pathlib import Path
    hgnc=Path(rec.get('materialized_path') or rec['local'])
    assert c.base.sha(hgnc)==HGNC_SHA==rec['identity']['sha256']
    docs={r['hgnc_id']:r for r in json.loads(hgnc.read_text())['response']['docs']}
    catalog=c.panel.read_json(root/'full_catalog.json')['genes']
    lookup={}
    for row in catalog:
        for name in [row['symbol'],*row['aliases']]:
            key=name.upper()
            assert key not in lookup or lookup[key]==row['hgnc_id']
            lookup[key]=row['hgnc_id']
        lookup[row['hgnc_id']]=row['hgnc_id']
    ctx,_,_,_=previous.load()
    fit_truth=c.load(previous.SOURCE/'active/parent/labels/fit.npz')
    np.testing.assert_array_equal(ctx['perts']['fit'],fit_truth['perts'])
    magnitudes=np.sqrt(np.mean(fit_truth['gene_delta'].astype(np.float64)**2,axis=1))
    boundaries=np.quantile(magnitudes,[.2,.4,.6,.8])
    features=F.normalize(ctx['student_features']['fit'][:,:64],dim=1)
    # Spherical k-means++ and Lloyd updates use FIT identity only, never errors or TUNE/HOLD responses.
    generator=torch.Generator(device='cuda').manual_seed(previous.SEED+932)
    indices=[int(torch.randint(len(features),(1,),generator=generator,device='cuda'))]
    distance=(features-features[indices[0]]).square().sum(1)
    for _ in range(7):
        i=int(torch.multinomial(distance.clamp_min(1e-12),1,generator=generator))
        indices.append(i);distance=torch.minimum(distance,(features-features[i]).square().sum(1))
    centers=features[indices].clone()
    for _ in range(50):
        labels=(features@centers.T).argmax(1)
        updated=torch.stack([F.normalize(features[labels==i].mean(0),dim=0) if (labels==i).any() else centers[i] for i in range(8)])
        if torch.equal(updated,centers):break
        centers=updated
    records={};arrays={'centers':centers.cpu().numpy()}
    for split in stage.SPLITS:
        labels=(F.normalize(ctx['student_features'][split][:,:64],dim=1)@centers.T).argmax(1).cpu().numpy()
        arrays['cluster_'+split]=labels;arrays['perts_'+split]=ctx['perts'][split]
        for pert,cluster in zip(ctx['perts'][split],labels):
            key=str(pert);h=lookup.get(key.upper(),lookup.get(key))
            groups=docs.get(h,{}).get('gene_group',[])
            records[key]=dict(hgnc_id=h,symbol=docs.get(h,{}).get('symbol'),groups=groups,cluster=int(cluster))
    c.save(out/'profile_groups.npz',**arrays)
    c.write(out/'profile_definition.json',dict(FIT_response_RMS_quintile_boundaries=boundaries.tolist(),
        response_magnitude='RMS of observed 5000-gene delta; fixed FIT boundaries applied to all splits',
        relative_error='RMSE divided by observed response RMS, epsilon1e-12',
        HGNC_source=rec,HGNC_sha256=HGNC_SHA,catalog_sha256=c.base.sha(root/'full_catalog.json'),
        group_file_sha256=c.base.sha(out/'profile_groups.npz'),
        neighborhoods='8 spherical Family64 clusters, FIT-only k-means++; not named biological families',
        records=records,reporting='Counts, paired deltas and descriptive normal95 intervals; overlapping HGNC groups, no multiple-testing claims',
        error_bands='Per-split quintiles of parent full304 error (1-Pearson); diagnostic only, after selection'))


def metrics(pred,true):
    from rico.eval.metrics import pearson_rows
    p,y=pred.astype(np.float64),true.astype(np.float64)
    rms=np.sqrt(np.mean(y*y,axis=1));prms=np.sqrt(np.mean(p*p,axis=1))
    rmse=np.sqrt(np.mean((p-y)**2,axis=1))
    return dict(PearsonDelta=np.asarray(pearson_rows(p,y)),RMSE=rmse,
        relative_RMSE=rmse/np.maximum(rms,1e-12),observed_RMS=rms,predicted_RMS=prms,
        magnitude_ratio=prms/np.maximum(rms,1e-12),
        target_direction_gain=np.sum(p*y,axis=1)/np.maximum(np.sum(y*y,axis=1),1e-12))


def summary(values,mask):
    n=int(mask.sum())
    if not n:return None
    result={'n':n,'small_group':n<10}
    for name,x in values.items():
        v=x[mask];v=v[np.isfinite(v)]
        if not len(v):result[name]=None;continue
        row=dict(mean=float(v.mean()),median=float(np.median(v)))
        if name.startswith('delta_') and len(v)>1:
            radius=1.96*float(v.std(ddof=1))/np.sqrt(len(v))
            row['paired_normal95']=[float(v.mean()-radius),float(v.mean()+radius)]
        result[name]=row
    return result


def profile_results(out,previous,parent_folder,rows):
    from scipy.stats import spearmanr
    c,stage=previous.c,previous.stage
    definition=c.panel.read_json(out/'profile_definition.json');groups=c.load(out/'profile_groups.npz')
    directory=out/'error_profiles';directory.mkdir()
    frozen192=previous.CALIBRATED/'arms/teacher25_H0p3/epoch16'
    screen_control=out/'screen/A_control/epoch16'
    all_summaries=[]
    for split in stage.SPLITS:
        truth=c.load(previous.SOURCE/'active/parent/labels'/f'{split}.npz')
        perts=truth['perts'];np.testing.assert_array_equal(perts,groups['perts_'+split])
        references={}
        for name,folder in dict(parent304=parent_folder,frozen192=frozen192,screen_control=screen_control).items():
            p=c.load(folder/f'{split}.npz');np.testing.assert_array_equal(perts,p['perts'])
            references[name]=metrics(p['gene_delta'],truth['gene_delta'])
        magnitude_bins=np.searchsorted(definition['FIT_response_RMS_quintile_boundaries'],references['parent304']['observed_RMS'],side='right')
        baseline_error=1-references['parent304']['PearsonDelta']
        error_bounds=np.quantile(baseline_error[np.isfinite(baseline_error)],[.2,.4,.6,.8])
        error_bins=np.searchsorted(error_bounds,baseline_error,side='right')
        family_members=defaultdict(list)
        for i,pert in enumerate(perts):
            for family in definition['records'][str(pert)]['groups']:family_members[family].append(i)
        masks={'all':np.ones(len(perts),bool)}
        masks.update({f'response_magnitude_Q{i+1}':magnitude_bins==i for i in range(5)})
        masks.update({f'parent_error_Q{i+1}':error_bins==i for i in range(5)})
        masks.update({f'Family64_neighborhood_{i}':groups['cluster_'+split]==i for i in range(8)})
        for family,idx in family_members.items():
            mask=np.zeros(len(perts),bool);mask[idx]=True;masks['HGNC: '+family]=mask
        for row in rows:
            prediction=c.load((out/row['model_path']).parent/f'{split}.npz')
            np.testing.assert_array_equal(perts,prediction['perts'])
            values=metrics(prediction['gene_delta'],truth['gene_delta'])
            assert abs(float(np.nanmean(values['PearsonDelta']))-c.panel.pearson_delta(prediction['gene_delta'],truth['gene_delta']))<1e-7
            for ref,rv in references.items():
                values['delta_PD_vs_'+ref]=values['PearsonDelta']-rv['PearsonDelta']
                values['delta_relative_RMSE_vs_'+ref]=values['relative_RMSE']-rv['relative_RMSE']
            name=f"{row['phase']}_{row['arm']}_{split}"
            with (directory/(name+'.csv')).open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=['perturbation','HGNC_groups','Family64_neighborhood','magnitude_quintile','parent_error_quintile',*values])
                writer.writeheader()
                for i,pert in enumerate(perts):
                    writer.writerow(dict(perturbation=str(pert),HGNC_groups=' | '.join(definition['records'][str(pert)]['groups']),
                        Family64_neighborhood=int(groups['cluster_'+split][i]),magnitude_quintile=int(magnitude_bins[i])+1,
                        parent_error_quintile=int(error_bins[i])+1,**{k:float(v[i]) for k,v in values.items()}))
            associations={}
            for v in ('PearsonDelta','RMSE','relative_RMSE','delta_PD_vs_parent304','magnitude_ratio'):
                rho=spearmanr(values['observed_RMS'],values[v]).statistic
                associations[v]=float(rho) if np.isfinite(rho) else None
            result=dict(phase=row['phase'],arm=row['arm'],split=split,observed_magnitude_spearman=associations,
                parent_error_quintile_boundaries=error_bounds.tolist(),
                groups={n:s for n,m in masks.items() if (s:=summary(values,m)) is not None},
                limitations='Descriptive, unadjusted normal intervals; groups overlap; this seed and development population only')
            c.write(directory/(name+'.json'),result)
            all_summaries.append(dict(phase=row['phase'],arm=row['arm'],split=split,
                all=result['groups']['all'],observed_magnitude_spearman=associations,
                summary_file=str((directory/(name+'.json')).relative_to(out)),
                per_perturbation_file=str((directory/(name+'.csv')).relative_to(out))))
    c.write(directory/'index.json',dict(profiles=all_summaries,definitions_sha256=c.base.sha(out/'profile_definition.json')))
