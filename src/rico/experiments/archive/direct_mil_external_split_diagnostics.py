"""Frozen-checkpoint diagnostics for the marginal benefit of added FIT donors."""
from __future__ import annotations
import argparse
import gc
import json
import os
import socket
from pathlib import Path
import numpy as np
import torch
from rico.experiments.archive import direct_mil_external_splits as x


def stats(a):
    a=np.asarray(a,np.float64)
    return dict(mean=float(a.mean()),median=float(np.median(a)),q10=float(np.quantile(a,.1)),q90=float(np.quantile(a,.9)))


def weight_stats(w,added=None):
    entropy=-(w*w.clamp_min(1e-30).log()).sum(1)
    result=dict(effective_donors=stats(entropy.exp().cpu().numpy()),top1_mass=stats(w.max(1).values.cpu().numpy()))
    if added is not None:
        result['added_donor_mass']=stats(w[:,added].sum(1).cpu().numpy())
        result['queries_with_added_top1']=int(added[w.argmax(1)].sum())
    return result


def run(args):
    assert os.environ.get('GITHUB_ACTIONS')=='true' and socket.gethostname()=='mantra-rico-l4'
    assert x.c.panel.read_json(args.source/'runner_verification.json')['verified']
    args.out.mkdir(parents=True,exist_ok=False)
    x.c.base.seed_all(x.SEEDS[0]);x.stage.d.PRESERVE_QUERY_CORE=True
    torch.backends.mha.set_fastpath_enabled(False)
    strict=x.c.load(args.source/'strict/inputs.npz')['perts_fit']
    summaries={};donor_profiles={};errors={};replays=[]
    for split in ('strict','expanded'):
        source=args.source/split;z=x.c.load(source/'inputs.npz')
        ctx,fit,bags,episode=x.load(source)
        keys=x.tensor(x.c.load(source/'teacher25/keys.npz')['keys'])
        truth=x.c.load(source/'truth/hold.npz')
        train_truth=x.c.load(source/'truth/fit.npz')['historical']
        added=np.array([p not in set(strict) for p in z['perts_fit']])
        assert int(added.sum())==(970 if split=='expanded' else 0)
        if split=='expanded':np.testing.assert_array_equal(z['perts_fit'][:733],strict)
        donor_profiles[split]={}
        for label,mask in (('original733',~added),('added970',added)):
            if not mask.any():continue
            donor_profiles[split][label]=dict(n=int(mask.sum()),
                global_response_RMS=stats(np.sqrt(np.mean(train_truth[mask].astype(np.float64)**2,axis=1))),
                matched_response_RMS=stats(np.sqrt(np.mean(z['matched'][mask].astype(np.float64)**2,axis=1))),
                coefficient_norm=stats(np.linalg.norm(z['memory'][mask].astype(np.float64),axis=1)),
                cells=stats(bags['counts'][mask]))
        summaries[split]=[];errors[split]=[]
        for seed in x.SEEDS:
            folder=source/'students'/f's{seed}';row=x.c.panel.read_json(folder/'result.json')
            assert x.c.base.sha(folder/'model.pt')==row['checkpoint_sha256']
            model=x.model_for(source,seed)
            model.load_state_dict(torch.load(folder/'model.pt',map_location='cpu',weights_only=True)['state_dict']);model.eval()
            with torch.no_grad():
                features=ctx['student_features']['hold'];query=model.query(features,ctx['graph']['hold'])
                coef,w=model.retrieve(query,features,ctx['student_features']['fit'],keys,ctx['memory'])
                pred=coef.cpu().numpy()@ctx['decoder'].T+ctx['shifts']['hold']
                frozen=x.c.load(folder/'hold.npz')
                np.testing.assert_array_equal(pred,frozen['gene_delta']);replays.append(dict(split=split,seed=seed,max_error=0.))
                full_pd=float(x.c.panel.pearson_delta(pred,truth['historical']))
                item=dict(seed=seed,test_PD=full_pd,weights=weight_stats(w,x.tensor(added)),
                    temperature=float(model.log_temperature.exp()),family_interaction_ratio=float(model.scales()[0]/model.scales()[64]))
                if split=='expanded':
                    restricted=w.clone();restricted[:,x.tensor(added)]=0.
                    restricted/=restricted.sum(1,keepdim=True)
                    p=(restricted@ctx['memory']).cpu().numpy()@ctx['decoder'].T+ctx['shifts']['hold']
                    item['retrieval_without_added970_PD']=float(x.c.panel.pearson_delta(p,truth['historical']))
                    item['direct_added_donor_PD_effect']=full_pd-item['retrieval_without_added970_PD']
                summaries[split].append(item)
                with np.load(folder/'errors_hold_historical.npz') as e:errors[split].append(e['pearson_delta'].astype(np.float64))
            del model;gc.collect();torch.cuda.empty_cache()
        del ctx,fit,bags,episode,keys;gc.collect();torch.cuda.empty_cache()
    strict_truth=x.c.load(args.source/'strict/truth/hold.npz')
    expanded_truth=x.c.load(args.source/'expanded/truth/hold.npz')
    for key in ('perts','historical'):np.testing.assert_array_equal(strict_truth[key],expanded_truth[key])
    delta=np.mean(errors['expanded'],axis=0)-np.mean(errors['strict'],axis=0)
    rms=np.sqrt(np.mean(strict_truth['historical'].astype(np.float64)**2,axis=1))
    bins=np.searchsorted(np.quantile(rms,[.25,.5,.75]),rms,side='right')
    grouped=[dict(quartile=i+1,n=int((bins==i).sum()),mean_observed_RMS=float(rms[bins==i].mean()),
                  expansion_PD_effect=float(delta[bins==i].mean())) for i in range(4)]
    diagnostics={}
    for split in ('strict','expanded'):
        values=[]
        for seed in x.SEEDS:
            d=x.c.panel.read_json(args.source/split/'students'/f's{seed}'/'diagnostics.json')[-1]
            a=d['gradient_groups']['alignment']['student']['norm'];r=d['gradient_groups']['retrieval']['student']['norm']
            values.append(dict(seed=seed,student_alignment_gradient=a,student_retrieval_gradient=r,
                alignment_to_retrieval_gradient_ratio=a/r,scorer_input_gradient_rms=d['scorer_input_gradient_rms'],
                diagnostic_donors=d['donors'],gram_retrieval_gradient_ratio=d['gram_retrieval_gradient_ratio']))
        diagnostics[split]=values
    result=dict(authoritative_population='Historical treated cells + current 5-MAD-QC controls',
        source_run='36560927982',no_training=True,no_policy_or_checkpoint_selection=True,
        source_snapshot=x.c.panel.read_json(args.source/'cloud_results.ref.json'),
        donor_profiles=donor_profiles,seed_results=summaries,gradient_diagnostics=diagnostics,
        magnitude_quartile_effects=grouped,paired_per_perturbation=dict(improved=int((delta>0).sum()),
            worsened=int((delta<0).sum()),mean=float(delta.mean())),
        interpretation='Retrieval restriction holds expanded learned parameters, teacher, preprocessing, graph observations and readout fixed. It tests direct inference donor use, not the causal effect of removing those donors during training.',
        limitations='FIT gradient probes and response coordinates differ across splits; descriptive gradient comparisons are not controlled loss-weight ablations.')
    x.c.write(args.out/'diagnostics.json',result)
    x.c.write(args.out/'runner_verification.json',dict(verified=True,prediction_replays=replays,maximum_error=0.,no_training=True))
    x.recipe.emit('DIAGNOSTIC_RESULTS',result)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    run(p.parse_args())


if __name__=='__main__':main()
