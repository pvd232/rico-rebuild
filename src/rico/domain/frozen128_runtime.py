"""Frozen 128/32 recipe operating exclusively on prepared in-memory inputs.

The historical numerical kernels are imported from the frozen repository source.
External preparation is deliberately outside this first VIPER training contract.
"""
from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

TOOLS = Path(__file__).resolve().parents[3] / 'tools'
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
import run_full_basis_sweep as legacy
from full_basis_dependencies import DependencyBuilder, digest
from resume_full_basis_sweep import scalar_dumps


def configure(seed=123460, deterministic=True):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.mha.set_fastpath_enabled(False)
    torch.use_deterministic_algorithms(deterministic)
    legacy.f.j.stage.d.PRESERVE_QUERY_CORE = True
    legacy.f.j.c.base.seed_all(seed)


def cpu_tree(value):
    if torch.is_tensor(value):
        return value.detach().cpu().contiguous().clone()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (tuple, list)):
        return type(value)(cpu_tree(v) for v in value)
    return value


def save_model(path, payload):
    # BytesIO fixes the torch ZIP member prefix; timers and run IDs are excluded.
    buffer = io.BytesIO()
    torch.save(cpu_tree(payload), buffer)
    Path(path).write_bytes(buffer.getvalue())


def read_prepared(inputs):
    manifest = json.loads(inputs['manifest'].read_text())
    for name in ('runtime', 'dependency', 'cell_pool', 'tune_truth'):
        assert legacy.f.sha(inputs[name]) == manifest['files'][name]['sha256'], name
    runtime = torch.load(inputs['runtime'], map_location='cuda', weights_only=False)
    state = torch.load(inputs['dependency'], map_location='cuda', weights_only=False)
    pool = torch.load(inputs['cell_pool'], map_location='cuda', weights_only=False)
    with np.load(inputs['tune_truth']) as z:
        np.testing.assert_array_equal(z['perts'], runtime['environment'][2]['perts']['tune'])
        runtime['environment'][7]['tune'] = torch.as_tensor(z['historical'], device='cuda')
    assert 'keys' not in state and runtime['environment'][5] is None
    assert 'hold' not in runtime['environment'][7]
    return runtime, state, pool, manifest


class PreparedRunner(legacy.Runner):
    def __init__(self, runtime, seed=123460):
        # Do not call the historical initializer: it opens machine-local files.
        self.seed = seed
        self.initializer_metadata = runtime['initializer_metadata']
        self.original = runtime['environment']
        self.plan = {'basis_learning_rate': 0.0}
        self.idx = torch.randperm(runtime['n'], device='cuda', generator=torch.Generator(device='cuda').manual_seed(142161))[:128]
        self.normalized = runtime['normalized']
        self.mse_scale = runtime['mse_scale']
        self.builder = DependencyBuilder.__new__(DependencyBuilder)
        for name in ('z', 'y', 'n', 'all_templates'):
            setattr(self.builder, name, runtime[name])
        self.builder.original = self.original
        self.builder.ep = self.original[4]
        self.builder.stage = lambda name, **kw: print('VIPER_FROZEN128', scalar_dumps({'stage': name, **kw}), flush=True)

    def construct(self, env, k, rank):
        def metadata(path):
            if str(path).endswith('/identities/split_go_learned/metadata.json'):
                return self.initializer_metadata
            raise RuntimeError('Undeclared initializer metadata: ' + str(path))
        with patch.object(legacy.x.c.panel, 'read_json', metadata):
            return super().construct(env, k, rank)


def train_recipe(inputs, outputs, *, seed=123460, record=None):
    configure(seed)
    runtime, state, pool, manifest = read_prepared(inputs)
    runner = PreparedRunner(runtime, seed)
    builder = runner.builder
    origin = digest(state['basis'])
    teacher, teacher_opt = builder.teacher(128, seed)
    initial_teacher = legacy.f.j.state_hash(teacher.state_dict().items())
    teacher_history = builder.train_teacher(state, pool, teacher, teacher_opt, 0, 25, seed)
    env = builder.environment(state)
    model, cfg, optimizer, gain_optimizer, initialization = runner.construct(env, 128, 32)
    best = -float('inf')
    history = []
    for epoch in range(1, 9):
        tick = time.monotonic()
        # Preserve the original warmup calculation and discard basis gradients.
        model.shared_decoder.basis.requires_grad_(epoch <= 4)
        row = runner.one_pass(model, cfg, optimizer, gain_optimizer, env, epoch)
        assert digest(model.shared_decoder.basis) == origin
        teacher_history += builder.train_teacher(state, pool, teacher, teacher_opt, 25 + epoch - 1, 1, seed)
        env = builder.environment(state)
        scores, arrays, _ = legacy.f.evaluate(model, runner.dynamic(model, env), runner.monitor(env), full=epoch % 4 == 0)
        assert np.isfinite(list(scores.values())).all()
        row.update(epoch=epoch, scores=scores, pass_seconds=time.monotonic() - tick)
        history.append(row)
        if record is not None:
            record(scores['tune_PD'], epoch)
        if scores['tune_PD'] > best:
            best = scores['tune_PD']
            save_model(outputs['model'], dict(schema_version=1, seed=seed, epoch=epoch,
                model=model.state_dict(), dependency=state, config=cfg,
                input_manifest_sha256=legacy.f.sha(inputs['manifest'])))
        print('VIPER_FROZEN128_EPOCH', scalar_dumps(row), flush=True)
    # Resume evidence is separate from the deterministic accepted model.
    import random
    torch.save(cpu_tree(dict(schema_version=1, completed_epoch=8, model=model.state_dict(),
        optimizer=optimizer.state_dict(), gain_optimizer=gain_optimizer.state_dict(),
        teacher=teacher.state_dict(), teacher_optimizer=teacher_opt.state_dict(), dependency=state,
        torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
        numpy_rng=np.random.get_state(), python_rng=random.getstate(), pool_seen=pool.seen,
        epoch_addressed_batch_and_hiding_seed=seed, dropout_schedule_base=343434)), outputs['training_snapshot'])
    from viper.resume import ResumeState, DataLoaderResumeState, DataLoaderConfiguration, save_resume_state
    from viper.randomness import capture_main_process_rng
    # This recipe uses an epoch-addressed resident sampler, with no loader workers.
    # The companion snapshot retains dependencies and legacy NumPy state as well.
    resume = ResumeState(
        optimizer_state=cpu_tree(dict(predictor=optimizer.state_dict(),
            gain=gain_optimizer.state_dict(), teacher=teacher_opt.state_dict(),
            model=model.state_dict(), teacher_model=teacher.state_dict())),
        main_process_rng=capture_main_process_rng({}, capture_legacy_global=False),
        dataloader=DataLoaderResumeState(configuration=DataLoaderConfiguration(workers=0),
            state_dict=dict(completed_epoch=8, next_epoch=9,
                pool_seen=torch.as_tensor(pool.seen).clone(), seed=seed,
                dropout_schedule_base=343434)))
    save_resume_state(outputs['resume_state'], resume)
    accepted = torch.load(outputs['model'], map_location='cuda', weights_only=False)
    report = dict(seed=seed, selected_epoch=accepted['epoch'], selected_TUNE=best,
        fresh_teacher=True, teacher_initial_sha256=initial_teacher, fresh_predictor=True,
        initialization=initialization, history=history, teacher_history=teacher_history,
        basis_sha256=origin, external_preparation=manifest['scope'],
        deterministic_algorithms=True, HOLD_outcome_access=False)
    outputs['training_record'].write_text(scalar_dumps(report, indent=2) + '\n')


def infer_recipe(inputs):
    configure()
    runtime, _, _, _ = read_prepared(inputs)
    saved = torch.load(inputs['model'], map_location='cuda', weights_only=False)
    assert saved['input_manifest_sha256'] == legacy.f.sha(inputs['manifest'])
    runner = PreparedRunner(runtime, saved['seed'])
    env = runner.builder.environment(saved['dependency'])
    model, _, opt, gain, _ = runner.construct(env, 128, 32)
    model.load_state_dict(saved['model'], strict=True)
    model.shared_decoder.basis.requires_grad_(False)
    current = runner.dynamic(model, env)
    prediction = legacy.predict_split(model, current, 'hold').cpu().numpy()
    return prediction, np.asarray(env[2]['perts']['hold']).astype(str), np.asarray(runtime['gene_ids']).astype(str)
