"""Read-only matched error and gradient summary for the typed relation sprint."""
from __future__ import annotations
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
import torch
from rico.experiments.archive import direct_mil_ag_relations as run


def analyze(roots, out):
    c=run.c
    by_key={}
    for root in roots:
        for row in c.panel.read_json(root/'results.json'):
            if not row['failed']:
                key=row['arm'],row['seed']
                assert key not in by_key,key
                by_key[key]=(root,row)
    family=run.r.family_definitions()
    entries=[]
    for (arm,seed),(root,row) in by_key.items():
        folder=root/arm/f's{seed}'
        control=by_key.get(('control',seed))
        cf=control[0]/'control'/f's{seed}' if control else None
        frozen=arm.endswith('_frozen')
        control_type='archived_frozen_baseline' if frozen or control is None else 'matched_continued_control'
        base_scores={};archived_scores={}
        profiles={}
        assets=torch.load(root/'assets/relations.pt',map_location='cpu',weights_only=True)
        for split in ('tune','hold'):
            errors=c.load(folder/f'errors_{split}.npz')
            saved=c.load(run.root_for(seed)/run.parent.ARM/f's{seed}'/'current_policy'/f'{split}.npz')
            truth=c.load(run.r.SOURCE/'truth'/f'{split}.npz')['historical'].astype(np.float64)
            bp=saved['gene_delta'].astype(np.float64);bp-=bp.mean(1,keepdims=True)
            yt=truth-truth.mean(1,keepdims=True)
            archive_pd=(bp*yt).sum(1)/(np.linalg.norm(bp,axis=1)*np.linalg.norm(yt,axis=1)+1e-8)
            archived_scores[split]=float(c.panel.pearson_delta(saved['gene_delta'],truth))
            base=dict(perts=saved['perts'],pearson_delta=archive_pd) if frozen or cf is None else c.load(cf/f'errors_{split}.npz')
            base_scores[split]=archived_scores[split] if frozen or cf is None else control[1][split+'_PD']
            np.testing.assert_array_equal(errors['perts'],base['perts'])
            pd=errors['pearson_delta'];delta=pd-base['pearson_delta'];mag=errors['truth_RMS']
            bins=np.searchsorted(np.quantile(mag,[.25,.5,.75]),mag,side='right')
            masks={f'response_Q{i+1}':bins==i for i in range(4)}
            local=assets['roots'][split]
            weights=assets['weights'][local].numpy()
            pairs=assets['ag_pair'][local].numpy()
            masks.update(GRN_connected=weights[:,:6].sum((1,2))>0,
                         GRN_isolated=weights[:,:6].sum((1,2))==0,
                         AG_edge_covered=(pairs[:,:6]>=0).any((1,2)),
                         AG_edge_uncovered=~(pairs[:,:6]>=0).any((1,2)),
                         DepMap_connected=weights[:,6].sum(1)>0,
                         DepMap_isolated=weights[:,6].sum(1)==0)
            gs=defaultdict(list)
            for i,p in enumerate(errors['perts']):
                for g in family.get(str(p).upper(),[]):gs[g].append(i)
            for g,ix in gs.items():
                mask=np.zeros(len(pd),bool);mask[ix]=True;masks['HGNC: '+g]=mask
            groups=[]
            for name,mask in masks.items():
                if not mask.any():continue
                groups.append(dict(group=name,n=int(mask.sum()),PD=float(pd[mask].mean()),
                    delta_reference=float(delta[mask].mean()),reference=control_type,
                    truth_RMS=float(mag[mask].mean()),
                    predicted_RMS=float(errors['predicted_RMS'][mask].mean()),
                    small_group=int(mask.sum())<10))
            order=np.argsort(delta)
            profiles[split]=dict(groups=groups,
                largest_regressions=[dict(pert=str(errors['perts'][i]),delta=float(delta[i]),PD=float(pd[i]),truth_RMS=float(mag[i])) for i in order[:10]],
                largest_gains=[dict(pert=str(errors['perts'][i]),delta=float(delta[i]),PD=float(pd[i]),truth_RMS=float(mag[i])) for i in order[-10:][::-1]])
        steps=c.panel.read_json(folder/'step_gradients.json')
        diag=c.panel.read_json(folder/'diagnostics.json')
        initial=diag[0]['total']['total_norm'];norms=[v['gradient']['total_norm'] for v in steps]
        relation_names=[n for n in steps[-1]['gradient']['groups'] if n.startswith('relation/')]
        maxima={n:max(s['gradient']['groups'][n]['norm'] for s in steps) for n in relation_names}
        ratios=np.array([v['residual_to_base'] for s in steps for v in s['magnitude_watch']])
        eta_grad=[s['gradient']['groups']['AG_strength']['signed_gradient'] for s in steps if 'AG_strength' in s['gradient']['groups']]
        tele=dict(initial_total_gradient=initial,max_total_gradient=max(norms),
            max_gradient_multiple_of_initial=max(norms)/initial,
            clipped_steps=sum(s['clipping_factor']<1 for s in steps),steps=len(steps),
            maximum_branch_gradient=maxima,
            maximum_branch_to_base_norm=dict(zip(run.RELATIONS,ratios.max(0).tolist())),
            final_eta=row['eta'],max_AG_multiplier=max(v['AG_multiplier_max'] for s in steps for v in s['magnitude_watch']),
            eta_signed_gradient_range=[min(eta_grad),max(eta_grad)] if eta_grad else None,
            diagnostics_epochs=[d['epoch'] for d in diag])
        # Rank channels by standardized-feature sensitivity on the fixed final probe.
        channels=c.panel.read_json(root/'assets/channels.json')
        path=folder/'channels_epoch8.npz'
        if path.exists():
            channel=c.load(path);ranks={}
            for name,values in channel.items():
                if name.endswith('ag_standardized_grad_rms'):
                    ix=np.argsort(values)[-10:][::-1]
                    ranks[name]=[dict(channel=int(i),label=channels[i]['label'],gradient_rms=float(values[i])) for i in ix]
            tele['top_AG_channels']=ranks
        entries.append(dict(**row,control_type=control_type,
                            matched_control_delta={s:row[s+'_PD']-base_scores[s] for s in ('tune','hold')},
                            archived_baseline_PD=archived_scores,
                            archived_baseline_delta={s:row[s+'_PD']-archived_scores[s] for s in ('tune','hold')},
                            telemetry=tele,error_profiles=profiles))
    aggregate={}
    for arm in sorted({e['arm'] for e in entries}):
        es=[e for e in entries if e['arm']==arm]
        aggregate[arm]=dict(seeds=[e['seed'] for e in es],
            control_type=es[0]['control_type'],
            **{s+'_PD':float(np.mean([e[s+'_PD'] for e in es])) for s in ('tune','hold')},
            **{s+'_delta_control':float(np.mean([e['matched_control_delta'][s] for e in es])) for s in ('tune','hold')},
            **{s+'_delta_archived':float(np.mean([e['archived_baseline_delta'][s] for e in es])) for s in ('tune','hold')})
    c.write(out,dict(roots=[str(r) for r in roots],aggregate=aggregate,models=entries,
                     no_ensemble=True,HOLD_is_development=True))
    print(json.dumps(aggregate,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--roots',nargs='+',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);args=p.parse_args();analyze(args.roots,args.out)
