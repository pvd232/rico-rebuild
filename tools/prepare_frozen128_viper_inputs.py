"""One-time export of trusted prepared external inputs and checkpoint parity."""
import argparse
import copy
import json
from pathlib import Path
import signal
import numpy as np
import torch
from rico.domain.frozen128_runtime import legacy, PreparedRunner, configure, save_model, infer_recipe


def main(a):
    configure(deterministic=False)
    original = legacy.Runner(argparse.Namespace(out=a.source))
    initial = legacy.load(a.source/'upstream/128/latest.pt')['dependency']
    _, pool = original.builder.materialize(initial['basis'], initial['encoder'], previous=initial)
    pool = original.pool_for_state(initial, pool)
    # These are data objects, never teacher or predictor checkpoints.
    original.builder.ep.cache.clear()
    env = list(original.original)
    tune = env[7]['tune'].cpu().numpy()
    env[7] = {'fit': env[7]['fit']}
    env[5] = None
    initial = dict(initial)
    initial.pop('keys')
    runtime = dict(environment=env, z=original.builder.z, y=original.builder.y,
        n=original.builder.n, all_templates=original.builder.all_templates,
        normalized=original.normalized, mse_scale=original.mse_scale,
        gene_ids=original.builder.z['genes'],
        initializer_metadata=legacy.x.c.panel.read_json(legacy.f.j.r.SOURCE/'active/identities/split_go_learned/metadata.json'))
    a.out.mkdir(parents=True, exist_ok=True)
    for name, value in [('runtime', runtime), ('dependency', initial), ('cell_pool', pool)]:
        torch.save(value, a.out/f'{name}.pt')
    np.savez_compressed(a.out/'tune_truth.npz', historical=tune, perts=env[2]['perts']['tune'])
    files = {name: dict(path=f'{name}.pt', sha256=legacy.f.sha(a.out/f'{name}.pt')) for name in ('runtime','dependency','cell_pool')}
    files['tune_truth'] = dict(path='tune_truth.npz', sha256=legacy.f.sha(a.out/'tune_truth.npz'))
    manifest = dict(schema_version=1, K=128, activity_rank=32,
        scope='Prepared FIT-derived data, biological priors, basis, main/control Family64, control predictions and cell pool are external; teacher and predictor are trained fresh.',
        files=files, source_method=original.method,
        source_recipe=json.loads((a.source/'source_recipe.json').read_text()),
        split_sizes={s:len(env[2]['perts'][s]) for s in ('fit','tune','hold')},
        trained_teacher_or_predictor_imported=False)
    (a.out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    # Export the old accepted checkpoint only for separate inference parity.
    old = legacy.load(a.source/'frozen_initial_basis_probe_v1/best.pt')
    save_model(a.out/'parity_model.pt', dict(schema_version=1, seed=123460, epoch=old['epoch'],
        model=old['model'], dependency=old['dependency'], config=old['config'],
        input_manifest_sha256=legacy.f.sha(a.out/'manifest.json')))
    paths={name:a.out/item['path'] for name,item in files.items()}
    paths.update(manifest=a.out/'manifest.json', model=a.out/'parity_model.pt')
    pred, perts, genes = infer_recipe(paths)
    with np.load(a.source/'frozen_initial_basis_probe_v1/predictions.npz') as z:
        np.testing.assert_array_equal(perts, z['hold_perts'])
        delta=float(np.max(np.abs(pred-z['selected_hold'])))
        np.testing.assert_allclose(pred,z['selected_hold'],rtol=0,atol=1e-6)
    (a.out/'parity.json').write_text(json.dumps(dict(passed=True, max_abs_prediction_difference=delta,
        comparison='Canonical frozen seed 123460 selected HOLD predictions; no HOLD truth read.',
        checkpoint_sha256=legacy.f.sha(a.source/'frozen_initial_basis_probe_v1/best.pt')),indent=2)+'\n')
    signal.alarm(0)
    print('VIPER_EXTERNAL_PREPARATION_COMPLETE', str(a.out), flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source', type=Path, required=True);p.add_argument('--out', type=Path, required=True)
    main(p.parse_args())
