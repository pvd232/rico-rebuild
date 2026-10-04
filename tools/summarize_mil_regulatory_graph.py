"""Summarize the completed pilot and its existing gradient/error logs."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd


def read(path):return json.loads(path.read_text())


def main(args):
    root=args.out;folder=root/'regulatory/s123460';rows=read(root/'results.json')
    result=next(v for v in rows if v['arm']=='regulatory')
    protocol=read(root/'protocol.json')
    comparison=protocol.get('comparison_reference',dict(
        root='/home/machina/rico-controlstate-stopping-experiment/direct_mil_joint_hetero/36659796544-1',arm='hetero'))
    reference=read(Path(comparison['root'])/comparison['arm']/'s123460/result.json')
    full_hetero=read(Path('/home/machina/rico-controlstate-stopping-experiment/direct_mil_joint_hetero/36659796544-1/hetero/s123460/result.json'))
    steps=read(folder/'step_gradients.json');diagnostics=read(folder/'diagnostics.json')
    diagnostics=[v for v in diagnostics if 'per_loss' in v]
    group_names=steps[-1]['gradient']['groups']
    selected=[k for k in group_names if k.startswith(('AG_','region_','measured_','cis_','occupancy_','layers/','GenePT','graph_to_student'))]
    gradients={k:dict(first_nonzero_step=next((i+1 for i,v in enumerate(steps) if v['gradient']['groups'][k]['norm']>0),None),
        max_gradient_norm=max(v['gradient']['groups'][k]['norm'] for v in steps),
        max_gradient_RMS=max(v['gradient']['groups'][k]['rms'] for v in steps),
        last=v['gradient']['groups'][k] if (v:=steps[-1]) else None,
        final_by_loss={loss:data['groups'][k] for loss,data in diagnostics[-1]['per_loss'].items()},
        final_retrieval_cosines=diagnostics[-1]['retrieval_gradient_cosines'][k]) for k in selected}
    receipt=read(root/'regulatory_assets/asset_receipt.json')
    features=np.load(root/'regulatory_assets/regulatory_features.npz');names=features['names'].astype(str)
    regions=pd.read_csv(root/'regulatory_assets/regions.tsv.gz',sep='\t')
    edges=pd.read_csv(root/'regulatory_assets/region_gene_edges.tsv.gz',sep='\t')
    occupancy=pd.read_csv(root/'regulatory_assets/regulator_region_edges.tsv.gz',sep='\t')
    available=regions.AG_available.to_numpy(bool)
    targets_with_missing=set(edges.gene[~available[edges.region]])
    regulators=set(occupancy.gene)
    groups={}
    for split in ('tune','hold'):
        saved=np.load(folder/f'errors_{split}.npz');perts=saved['perts'].astype(str)
        ix=np.array([np.flatnonzero(names==p)[0] for p in perts]);delta=saved['pearson_delta']-saved['baseline_PD']
        masks={'tracked_regulator':np.isin(ix,list(regulators)),
            'other_gene':~np.isin(ix,list(regulators)),
            'has_missing_AG_region':np.isin(ix,list(targets_with_missing)),
            'all_linked_regions_AG_covered':~np.isin(ix,list(targets_with_missing))}
        groups[split]={k:dict(n=int(m.sum()),PD=float(saved['pearson_delta'][m].mean()),
            delta_reference=float(delta[m].mean())) for k,m in masks.items() if m.any()}
    activations=[a for v in steps for a in v['activations']]
    payload=dict(result=result,reference=reference,comparison_reference=comparison,
        full_hetero_reference=full_hetero,
        delta_full_hetero={s:result[s+'_PD']-full_hetero[s+'_PD'] for s in ('tune','hold')},
        promoter_selection=receipt.get('promoter_selection'),
        delta={s:result[s+'_PD']-reference[s+'_PD'] for s in ('tune','hold')},
        shared_initialization_matches=result['initial_shared_sha256']==reference['initial_shared_sha256'],
        training_stream_matches=result['training_stream_sha256']==reference['training_stream_sha256'],
        coverage=receipt['coverage'],coordinates=receipt['coordinates'],
        max_total_gradient=max(v['gradient']['total_norm'] for v in steps),
        clipped_steps=sum(v['clip_factor']<1 for v in steps),steps=len(steps),gradients=gradients,
        gate_range=[min(v['gate_summary']['min'] for v in activations),max(v['gate_summary']['max'] for v in activations)],
        max_gate_saturation=max(v['gate_summary']['fraction_saturated'] for v in activations),
        final_modalities={k:v for k,v in diagnostics[-1]['activations'][0].items() if k.startswith('modality_')},
        final_relation_contributions={k:v for k,v in diagnostics[-1]['activations'][0].items() if k in ('layer0_contribution','layer1_contribution')},
        coverage_error_profiles=groups,error_profiles=read(folder/'error_profiles.json'),
        claims=dict(no_ensemble=True,three_seed_confirmation=False,new_AG_predictions=False,
            architecture_variant=protocol.get('architecture_variant','legacy'),
            uses_fresh_AG_cache=protocol.get('architecture_variant')=='typed',
            distillation_weight=protocol.get('distillation_weight',1.),
            isolated_AG_benefit_established=False,checkpoint_replay_performed=False,production_changed=False))
    path=root/'analysis.json';path.write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
    print(json.dumps({k:payload[k] for k in ('result','delta','shared_initialization_matches','training_stream_matches','max_total_gradient','clipped_steps','gate_range','coverage_error_profiles')}))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True)
    main(parser.parse_args())
