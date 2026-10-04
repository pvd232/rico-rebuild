"""Three matched rank64 V=Q C fits; reuse the original zero-update common states."""
import argparse
import gc
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace
from run_final_ablations_resident import emit, supervise, EXPECTED_CODE_HASH

CONFIG = Path('configs/rank64_basis_tests_20261001.json')


def worker(a):
    emit('STAGE', phase='environment')
    import numpy as np
    import torch
    import run_final_ablations as f
    from evaluate_final_pass8_hold import predict_split
    started = time.perf_counter()
    cfg = json.loads(CONFIG.read_text())
    assert f.code_hash() == EXPECTED_CODE_HASH == cfg['base_scientific_hash']
    assert a.through == 8 and a.arms == 'S64'
    root = a.out/'rank64_basis_tests'
    root.mkdir(exist_ok=True)
    wrapper_hash = f.sha(Path(__file__))
    config_hash = f.sha(CONFIG)
    receipt_path = root/'fixed_span_run.json'
    if receipt_path.exists():
        old = json.loads(receipt_path.read_text())
        assert old['wrapper_hash'] == wrapper_hash and old['config_hash'] == config_hash
    f.fresh.write(receipt_path,dict(wrapper_hash=wrapper_hash,config_hash=config_hash,
        source_revision=os.environ['GITHUB_SHA'],run_id=os.environ['GITHUB_RUN_ID']))
    env = f.load_environment()
    idx = torch.randperm(len(env[5]),device='cuda',generator=torch.Generator(device='cuda').manual_seed(142161))[:128]
    monitor = (idx,f.prepare(env[4],env[4].roots['fit'][idx]))
    spec = cfg['fixed_span_spec']
    plan = dict(arms=[spec])
    seals = []

    def stage(phase, **extra):
        if time.time()+90 >= a.deadline:
            raise SystemExit(124)
        emit('STAGE',phase=phase,seed=a.seed,**extra)

    for seed in cfg['seeds']:
        a.seed = seed
        a.folder = root/f's{seed}'
        a.folder.mkdir(exist_ok=True)
        reference = a.out/f's{seed}'
        # Symlinks are read-only inputs here; all new outputs stay in the new tree.
        for name in ('common.pt','assets.pt','manifest.json'):
            link = a.folder/name
            if not link.exists(): link.symlink_to(reference/name)
            assert f.sha(link) == f.sha(reference/name)
        manifest = json.loads((reference/'manifest.json').read_text())
        common = torch.load(a.folder/'common.pt',map_location='cpu',weights_only=True)
        assets = torch.load(a.folder/'assets.pt',map_location='cuda',weights_only=True)
        assert common['training_updates'] == 0 and common['seed'] == seed
        assert f.sha(a.folder/'common.pt') == manifest['common_sha256']
        assert f.sha(a.folder/'assets.pt') == manifest['assets_sha256']
        # The original A5 initializer accepts an in-span basis. Use its nested
        # leading 64 columns, preserving the original ridge and all training code.
        assets = dict(assets,shared_basis=assets['shared_basis'][:,:64])
        a.armdir = a.folder/'S64'
        a.armdir.mkdir(exist_ok=True)
        stage('initialize')
        f.initialize_arm(a,env,monitor,common,assets,spec)
        f.target_stage(a,plan)
        assert abs(json.loads((a.folder/'calibration_target.json').read_text())['target']-.05) < 1e-10
        gate = a.armdir/'integration.json'
        if not gate.exists():
            stage('integration')
            f.integration(a,env,monitor,common,assets,spec)
        assert json.loads(gate.read_text())['passed']
        for through in (1,2,4,6,8):
            history_path = a.armdir/'training.json'
            if history_path.exists() and json.loads(history_path.read_text())['epoch'] >= through:
                continue
            stage('train',through=through)
            a.through = through
            f.train_stage(a,env,monitor,common,assets,spec)
            gc.collect()
        history = json.loads((a.armdir/'training.json').read_text())
        baseline = json.loads((reference/'A3/training.json').read_text())
        assert history['epoch'] == baseline['epoch'] == 8
        assert [h['stream_sha256'] for h in history['history']] == [h['stream_sha256'] for h in baseline['history']]
        assert sum(h['updates'] for h in history['history']) == 112
        stage('seal_predictions')
        with torch.no_grad():
            model,_,saved = f.load_arm(a,env,monitor,common,assets,spec)
            state = f.j.state_hash(model.state_dict().items())
            checkpoint_hash = f.sha(a.armdir/'latest.pt')
            tune = predict_split(model,env,'tune').cpu().numpy()
            with np.load(a.armdir/'epoch8.npz') as prior:
                error = float(np.max(np.abs(tune-prior['tune_prediction'])))
                np.testing.assert_allclose(tune,prior['tune_prediction'],rtol=0,atol=1e-6)
            hold = predict_split(model,env,'hold').cpu().numpy()
            v = model.activity.gene_basis()
            outside = float((v-model.activity.Q@(model.activity.Q.T@v)).abs().max())
            assert outside < 2e-6 and hold.shape == (272,5000)
            assert f.j.state_hash(model.state_dict().items()) == state
            assert f.sha(a.armdir/'latest.pt') == checkpoint_hash == history['checkpoint_sha256']
            path = a.armdir/'hold_predictions.npz'
            np.savez_compressed(path,prediction=hold,perts=np.asarray(env[2]['perts']['hold']).astype(str))
        row = dict(seed=seed,arm='S64',epoch=8,checkpoint_sha256=checkpoint_hash,
            common_sha256=f.sha(a.folder/'common.pt'),prediction_sha256=f.sha(path),
            max_tune_replay_error=error,max_outside_span_entry=outside,
            tune_PD=history['history'][-1]['scores']['tune_PD'],
            training_seconds=sum(h['training_seconds'] for h in history['history']),
            matched_streams=True,HOLD_outcome_access=False)
        seals.append(row)
        f.fresh.write(a.armdir/'prediction_seal.json',row)
        f.fresh.write(root/'fixed_span_progress.json',dict(status='training',rows=seals,
            elapsed_seconds=time.perf_counter()-started,environment_loads=1,HOLD_outcome_access=False))
        emit('PROGRESS',**row)
        del model,saved,common,assets,tune,hold,v
        gc.collect()
    f.fresh.write(root/'fixed_span_progress.json',dict(status='all_predictions_sealed',rows=seals,
        elapsed_seconds=time.perf_counter()-started,environment_loads=1,HOLD_outcome_access=False))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seed',type=int,default=123460)
    p.add_argument('--through',type=int,default=8)
    p.add_argument('--arms',default='S64')
    p.add_argument('--deadline',type=float,required=True)
    p.add_argument('--worker',action='store_true')
    a=p.parse_args()
    if a.worker: worker(a)
    else:
        a.worker_script=__file__
        raise SystemExit(supervise(a))


if __name__=='__main__': main()
