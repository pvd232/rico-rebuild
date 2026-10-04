"""Apply the frozen two-seed decision rule; never open HOLD predictions."""
import argparse
import json
from pathlib import Path

PLAN = Path('configs/final_rico_ablation_plan_20261001.json')


def score(root, seed, arm):
    value=json.loads((root/f's{seed}'/arm/'training.json').read_text())
    assert value['epoch']==16 and value['status']=='complete'
    assert value['HOLD_outcome_access'] is False
    row=value['history'][-1]
    assert row['epoch']==16
    return row['scores']['tune_PD']


def primary(root, plan):
    seed=plan['training']['primary_seed']
    scores={a['id']:score(root,seed,a['id']) for a in plan['arms']}
    eligible=[]
    for arm in plan['selection']['challengers']:
        if scores[arm]-scores['A1']<.001:continue
        if arm=='A11' and not (scores[arm]>scores['A10'] and scores[arm]>scores['A12']):continue
        initial=json.loads((root/f's{seed}'/arm/'initial.json').read_text())
        # Inference timing is needed only for an exact score-and-parameter tie.
        eligible.append((arm,scores[arm],initial['trainable_parameters']))
    eligible.sort(key=lambda a:(-a[1],a[2],int(a[0][1:])))
    if len(eligible)>1 and eligible[0][1:]==eligible[1][1:]:
        raise RuntimeError('Exact score/parameter tie: apply the predeclared measured inference-time tie break before selection.')
    challenger=eligible[0][0] if eligible else None
    null='A7' if challenger=='A6' else ('A13' if challenger else None)
    confirm=['A0','A1','A2']
    if challenger:confirm += [challenger,null]
    if challenger=='A11':confirm += ['A10','A12']
    null_spec=None
    if null=='A13':
        parent=next(a for a in plan['arms'] if a['id']==challenger)
        null_spec=dict(parent,id='A13',name=parent['name']+'_membership_rewired',assignments='rewired',null_of=challenger)
    return dict(phase='primary_complete',primary_seed=seed,primary_scores=scores,
        sole_challenger=challenger,matched_null=null,conditional_A13=null_spec,
        primary_additional_training=['A13'] if null=='A13' else [],
        confirmation_seed=plan['training']['confirmation_seed'],confirmation_arms=confirm,
        threshold=.001,HOLD_outcome_access=False,no_runner_up_after_confirmation=True)


def confirmation(root, plan, decision):
    seed0,seed1=plan['training']['primary_seed'],plan['training']['confirmation_seed']
    arms=decision['confirmation_arms']
    values={str(seed):{arm:score(root,seed,arm) for arm in arms} for seed in (seed0,seed1)}
    reference=all(v['A1']>v['A0'] and v['A1']>v['A2'] for v in values.values())
    challenger,null=decision['sole_challenger'],decision['matched_null']
    qualifies=False;gaps=[]
    if challenger:
        gaps=[v[challenger]-v['A1'] for v in values.values()]
        qualifies=all(v[challenger]>v['A1'] and v[challenger]>v['A0'] and v[challenger]>v[null] for v in values.values())
        qualifies=qualifies and sum(gaps)/2>=.001
        if challenger=='A11':qualifies=qualifies and all(v['A11']>v['A10'] and v['A11']>v['A12'] for v in values.values())
    winner=challenger if qualifies else ('A1' if reference else 'A0')
    final=['A0','A1','A2','established_heterogeneous'] if winner=='A0' else [winner,'A0',null if qualifies else 'A2','established_heterogeneous']
    if winner=='A11':final += ['A10','A12']
    spec=next(a for a in plan['arms'] if a['id']==winner)
    return dict(phase='architecture_frozen',winner=winner,winner_spec=spec,
        reference_qualifies=reference,challenger_qualifies=qualifies,challenger_gaps=gaps,
        confirmation_scores=values,final_arms=list(dict.fromkeys(final)),
        pipeline_seeds=plan['final_rebuild']['pipeline_seeds'],raw_rebuild_required=True,
        HOLD_outcome_access=False,HOLD_is_untouched=False)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['primary','confirmation']);ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args();plan=json.loads(PLAN.read_text())
    if a.phase=='primary':value=primary(a.out,plan);name='primary_decision.json'
    else:value=confirmation(a.out,plan,json.loads((a.out/'primary_decision.json').read_text()));name='architecture_freeze.json'
    path=a.out/name
    if path.exists():assert json.loads(path.read_text())==value,'Do not overwrite a conflicting decision'
    else:path.write_text(json.dumps(value,indent=2)+'\n')
    print(json.dumps(value),flush=True)


if __name__=='__main__':main()
