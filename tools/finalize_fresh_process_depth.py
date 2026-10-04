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
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--graph-run',type=Path);a=ap.parse_args()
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
    if a.graph_run is not None:
        import hashlib
        import os
        import torch
        from rico.domain.archive.mechanism_activity import MechanismActivity
        from rico.domain.archive.shared_process_programs import ProcessPrograms
        torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
        gp=a.graph_run/'mechanism_graph.npz'
        assert hashlib.sha256(gp.read_bytes()).hexdigest()==out['manifest']['graph_sha256']
        graph=dict(np.load(gp,allow_pickle=False));masks={};coverage={}
        with torch.no_grad():
            for label,arm in arms.items():
                cp=a.out/(label+'.pt')
                assert hashlib.sha256(cp.read_bytes()).hexdigest()==arm['checkpoint_sha256']
                saved=torch.load(cp,map_location='cuda',weights_only=True)
                base=MechanismActivity(graph);base.execution='fused'
                model=ProcessPrograms(base,graph,saved['rank']);model.program_depth=saved['program_depth']
                model.load_state_dict({n[len('activity.'):]:v for n,v in saved['state_dict'].items() if n.startswith('activity.')},strict=True)
                q=torch.arange(base.n_queries,device='cuda')
                mask=torch.cat([model.activities(ix).norm(dim=1).gt(1e-8) for ix in q.split(128)]).cpu().numpy()
                masks[label]=mask
                coverage[label]={s:dict(nonzero=int(mask[graph['splits']==s].sum()),total=int((graph['splits']==s).sum())) for s in ('fit','tune','hold')}
                del model,base,saved
            mismatch={}
            for depth in ('direct','propagated'):
                mismatch[depth]={s:graph['hgnc_ids'][(graph['splits']==s)&(masks[depth+'_real']!=masks[depth+'_rewired'])].astype(str).tolist() for s in ('fit','tune','hold')}
        out['effective_activity_coverage']=dict(after_one_FIT_pass=coverage,real_rewired_mismatches=mismatch,
            threshold='L2 norm of pooled activity > 1e-8; membership degrees remain exactly matched. Signed role combination and pooling can cancel an activity.',
            revision=os.environ.get('GITHUB_SHA'),run_id=os.environ.get('GITHUB_RUN_ID'))
    (a.out/'comparison.json').write_text(json.dumps(out,indent=2)+'\n')
    print('FRESH_DEPTH_COMPARISON',json.dumps(out),flush=True)


if __name__=='__main__':main()
