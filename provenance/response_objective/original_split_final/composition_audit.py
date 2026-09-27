"""Describe original/released test composition using immutable previously scored runs.

No new candidates or hyperparameters are selected here. A common-train mean
predictor isolates composition for that fixed predictor, not for learned models.
"""
from __future__ import annotations
import json
import hashlib
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits


def digest(path):
    """Hash a file used by the descriptive audit."""
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def corr(prediction, truth):
    """Compute row Pearson in float64; support a shared fixed mean prediction."""
    x=np.asarray(prediction, dtype=np.float64)
    y=np.asarray(truth, dtype=np.float64)
    x=x-x.mean(axis=-1, keepdims=True)
    y=y-y.mean(axis=-1, keepdims=True)
    return (x*y).sum(axis=-1)/np.maximum(np.linalg.norm(x,axis=-1)*np.linalg.norm(y,axis=-1),1e-30)


def main():
    """Audit membership, fixed-threshold strength and common-cohort scores."""
    threadpool_limits(1)
    base=Path('/home/machina/rico-controlstate-stopping-experiment/response_objective')
    out=base/'original_split_final_composition_36295144375'
    out.mkdir(exist_ok=False)
    runs={'original':base/'36203989308','released':base/'36274213230','expanded':base/'36277943726'}
    paths={k:p/('data.pt' if k=='original' else 'data/data.pt') for k,p in runs.items()}
    data={k:torch.load(p,map_location='cpu',weights_only=True) for k,p in paths.items()}
    for k,p in paths.items():
        expected=json.loads((p.parent/'spec.json').read_text())['dataset_sha256']
        assert digest(p)==expected
    original=data['original']; released=data['released']; expanded=data['expanded']
    assert original['gene_ids']==released['gene_ids']==expanded['gene_ids']
    scoring=json.loads((runs['original']/'scoring_source.json').read_text())
    assert digest(scoring['scoring_path'])==scoring['scoring_sha256']
    with np.load(scoring['scoring_path']) as z:
        original_truth=z['global_delta_hold'].copy()
        global_ids=sum([z['perts_'+s].astype(str).tolist() for s in ('fit','tune','hold')],[])
        global_truth=np.concatenate([z['global_delta_'+s] for s in ('fit','tune','hold')])
        counts=np.concatenate([z['counts_'+s] for s in ('fit','tune','hold')])
        np.testing.assert_array_equal(z['perts_hold'],original['ids_hold'])
    with np.load(runs['released']/'data/test_truth.npz') as z:
        released_truth=z['truth'].copy()
        np.testing.assert_array_equal(z['ids'],released['ids_hold'])
    with np.load(runs['expanded']/'data/test_truth.npz') as z:
        np.testing.assert_array_equal(z['truth'],released_truth)
        np.testing.assert_array_equal(z['ids'],released['ids_hold'])
    lookup={name:i for i,name in enumerate(global_ids)}
    np.testing.assert_array_equal(global_truth[[lookup[g] for g in released['ids_hold']]],released_truth)
    ids={'original':original['ids_hold'],'released':released['ids_hold']}
    truth={'original':original_truth,'released':released_truth}
    common=sorted(set(ids['original'])&set(ids['released']))
    cuts=np.quantile(np.linalg.norm(original['truth_fit'].numpy().astype(np.float64),axis=1),[.25,.5,.75])
    records={}
    for name in ids:
        r=np.linalg.norm(truth[name].astype(np.float64),axis=1)
        bins=np.digitize(r,cuts)
        cellcounts=counts[[lookup[g] for g in ids[name]]]
        records[name]={'n':len(r),'norm_quantiles':np.quantile(r,[0,.25,.5,.75,1]).tolist(),
                       'strength_counts':np.bincount(bins,minlength=4).tolist(),
                       'cells_total':int(cellcounts.sum()),'cells_median':float(np.median(cellcounts)),
                       'unique_to_this_test':sorted(set(ids[name])-set(common))}
    common_train=sorted(set(original['ids_fit'])&set(released['ids_fit']))
    assert len(common_train)==456
    fixed_mean=global_truth[[lookup[g] for g in common_train]].mean(0,dtype=np.float64)
    records['fixed_common_training_mean']={'training_genes':len(common_train),
        **{name:float(corr(fixed_mean,truth[name]).mean()) for name in ids},
        'interpretation':'Same predictor and shared training genes; descriptive composition effect for this baseline only'}
    rows=[]
    for name,run,arm in [('original',runs['original'],'kl_only'),('released',runs['released'],'kl_only'),
                         ('expanded',runs['expanded'],'kl_only'),('expanded_lower_mse',base/'36282149206','kl_plus_mse_0p1')]:
        cohort='original' if name=='original' else 'released'
        t=truth[cohort]; labels=ids[cohort]
        mask=np.array([g in set(common) for g in labels])
        scores=[]
        for seed in (123457,123458,123459):
            with np.load(run/arm/str(seed)/'predictions.npz') as z:
                scores.append(corr(z['hold'],t))
        scores=np.stack(scores)
        rows.append({'model':name,'test_set':cohort,'all_mean_PD':float(scores.mean()),
                     'shared79_mean_PD':float(scores[:,mask].mean()),
                     'unique_mean_PD':float(scores[:,~mask].mean()),
                     'per_seed_shared79':[float(x) for x in scores[:,mask].mean(1)]})
    records['scored_models']=rows
    records['overlap']={'intersection':len(common),'union':len(set(ids['original'])|set(ids['released'])),
                        'jaccard':len(common)/len(set(ids['original'])|set(ids['released'])),
                        'original_only':len(set(ids['original'])-set(ids['released'])),
                        'released_only':len(set(ids['released'])-set(ids['original'])),
                        'shared_genes':common}
    records['fixed_original_FIT_strength_thresholds']=cuts.tolist()
    records['source_hashes']={k:digest(p) for k,p in paths.items()}
    records['all_scoring_targets_same_gene_axis_and_values']=True
    (out/'composition.json').write_text(json.dumps(records,indent=2,allow_nan=False)+'\n')
    (out/'audit.py').write_text(Path(__file__).read_text())
    print(json.dumps({k:v for k,v in records.items() if k not in ('original','released')},indent=2))
    print('ORIGINAL', {k:v for k,v in records['original'].items() if k!='unique_to_this_test'})
    print('RELEASED', {k:v for k,v in records['released'].items() if k!='unique_to_this_test'})


if __name__=='__main__':
    main()
