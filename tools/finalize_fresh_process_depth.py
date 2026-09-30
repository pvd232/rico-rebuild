"""Pair verification and predeclared comparisons; no model fitting."""
import argparse
import json
from pathlib import Path
import numpy as np


def paired(left, right):
    d=left-right
    rng=np.random.default_rng(77812)
    ci=np.quantile(d[rng.integers(len(d),size=(2000,len(d)))].mean(1),[.025,.975])
    return dict(mean=float(d.mean()),conditional_CI95=ci.tolist())


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    direct=json.loads((a.out/'direct.json').read_text());prop=json.loads((a.out/'propagated.json').read_text())
    assert direct['status']==prop['status']=='complete'
    for key in ('revision','run_id','manifest_sha256','zero_update_initialization_sha256','program_basis_sha256','rewired_seed_sha256'):
        assert direct[key]==prop[key],key
    arms={**direct['arms'],**prop['arms']}
    for key in ('base_common_sha256','stream_sha256','parameter_count','updates','FIT_examples_seen'):
        assert len({v[key] for v in arms.values()})==1,key
    # Expanded decoder starts from the same function in all four fresh arms.
    reference=next(iter(arms.values()))['initial_program_disabled']
    assert all(max(abs(v['initial_program_disabled'][s]-reference[s]) for s in reference)<4e-7 for v in arms.values())
    values={}
    for name in ('direct','propagated'):
        values.update(dict(np.load(a.out/(name+'_scores.npz'))))
    out=dict(status='complete',revision=direct['revision'],run_id=direct['run_id'],
        manifest=direct['manifest'],protocol=direct['protocol'],
        common_zero_update_sha256=direct['zero_update_initialization_sha256'],
        program_basis_sha256=direct['program_basis_sha256'],rewired_seed_sha256=direct['rewired_seed_sha256'],
        all_pairing_checks_passed=True,arms=arms,comparisons={},
        pair_seconds=dict(direct=direct['seconds'],propagated=prop['seconds']),
        completion_run=prop.get('completion_run'),
        runtime_note=prop.get('seconds_scope','Uninterrupted pair invocation durations.'),
        interpretation='One full FIT pass from fresh predictor initialization with pre-existing upstream FIT inputs. These endpoints test early learning, not convergence. Existing process grouping includes graph refinement; depth zero is not raw independent biological membership. Conditional intervals do not quantify across-seed uncertainty.')
    for left,right in (('direct_real','direct_rewired'),('propagated_real','propagated_rewired'),('propagated_real','direct_real'),('propagated_rewired','direct_rewired')):
        out['comparisons'][left+'__minus__'+right]={s:paired(values[left+'_'+s],values[right+'_'+s]) for s in ('tune','hold')}
    out['propagation_change_in_real_advantage']={s:paired(values['propagated_real_'+s]-values['propagated_rewired_'+s],values['direct_real_'+s]-values['direct_rewired_'+s]) for s in ('tune','hold')}
    (a.out/'comparison.json').write_text(json.dumps(out,indent=2)+'\n')
    print('FRESH_DEPTH_COMPARISON',json.dumps(out),flush=True)


if __name__=='__main__':main()
