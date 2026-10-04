"""One full FIT pass: fresh direct/propagated programs with paired rewires.

Run each depth pair in a separate <=90 s Actions step. Only the zero-update
initialization created by THIS run may be loaded; no trained predictor is read.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from diagnose_decoder_pressure import load_environment
from train_fresh_unified import initialize, optimizers, constrain, write
from probe_shared_process_programs import (
    response_basis, fit_program, rewired_table, calibrate_gain, all_activities,
)
from check_shared_mechanism_decoder import j, objective, evaluate, mechanisms
from probe_joint_process_activity import prepare, PreparedEpisodes, sha
from rico.domain.archive.shared_process_programs import ProcessPrograms, ProgramSharedDecoder


RANK = 128


def array_hash(x):
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


@torch.no_grad()
def geometry(program, rows):
    x = all_activities(program, rows)
    eig = torch.linalg.eigvalsh(x @ x.T).clamp_min(0)
    weights = eig / eig.sum().clamp_min(1e-20)
    return dict(groups=x.shape[1], rank_parameter=program.U.shape[1],
        queries=len(rows), nonzero_queries=int(x.norm(dim=1).gt(1e-8).sum()),
        nonzero_groups=int(x.norm(dim=0).gt(1e-8).sum()),
        kernel_effective_rank=float(torch.exp(-(weights * weights.clamp_min(1e-20).log()).sum())),
        kernel_rank_relative_1e_6=int((eig > eig[-1] * 1e-6).sum()))


def main():
    ap = argparse.ArgumentParser()
    for name in ('run', 'graph-run', 'regulatory-assets', 'out'):
        ap.add_argument('--' + name, type=Path, required=True)
    ap.add_argument('--pair', choices=('direct', 'propagated'), required=True)
    ap.add_argument('--resume-pair', action='store_true')
    ap.add_argument('--parent-revision')
    ap.add_argument('--parent-run-id')
    ap.add_argument('--stop-after-arm', choices=('real', 'rewired'))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    env = load_environment(a, 'integration.json')
    record, graph, ctx, fit, ep, keys, shift, truth, offsets = env
    idx = torch.randperm(len(keys), device='cuda', generator=torch.Generator(device='cuda').manual_seed(142161))[:128]
    monitor = (idx, prepare(ep, ep.roots['fit'][idx]))
    rows = torch.arange(len(keys), device='cuda')
    manifest = dict(graph_sha256=record['graph_sha256'],
        AG_sha256=sha(a.regulatory_assets/'regulatory_features.npz'),
        upstream=ctx.get('input_references', {}), context_hashes=ctx.get('hashes', {}),
        split_identity_hashes={s: hashlib.sha256('\n'.join(map(str, ctx['perts'][s])).encode()).hexdigest() for s in j.x.SPLITS})
    manifest_hash = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    common_path = a.out/'zero_update_initialization.pt'
    if common_path.exists():
        common = torch.load(common_path, map_location='cpu', weights_only=True)
        assert common['training_updates'] == 0
        assert common['input_manifest_sha256'] == manifest_hash
        assert common['revision'] == (a.parent_revision if a.resume_pair else os.environ['GITHUB_SHA'])
        assert common['run_id'] == (a.parent_run_id if a.resume_pair else os.environ['GITHUB_RUN_ID'])
    else:
        assert a.pair == 'direct'
        m, _, initial = initialize(env, monitor, 'real')
        common = dict(state_dict=j.stage.cpu(m.state_dict()), calibration=initial['calibration'],
            initial_receipt=initial, training_updates=0, input_manifest_sha256=manifest_hash,
            revision=os.environ['GITHUB_SHA'], run_id=os.environ['GITHUB_RUN_ID'])
        torch.save(common, common_path)
        del m
        gc.collect()
        torch.cuda.empty_cache()
    # SVD-like basis reconstructed from FIT truth, not a learned checkpoint.
    basis = response_basis(truth['fit'], RANK)
    result = dict(status='running', revision=os.environ['GITHUB_SHA'], run_id=os.environ['GITHUB_RUN_ID'],
        pair=a.pair, manifest=manifest, manifest_sha256=manifest_hash,
        zero_update_initialization_sha256=sha(common_path),
        upstream_initialization_receipt=common['initial_receipt'],
        program_basis_sha256=array_hash(basis),
        protocol=dict(FIT_passes=1, FIT_examples=len(keys), batch=128, rank=RANK,
            predictor_checkpoint_loads=0, optimizer_moments='Fresh AdamW/Adam in every arm.',
            program_init='Rebuild U,V from direct FIT response ridge and FIT-only rank-128 basis for each representation; never fit backbone errors.',
            shared_init='Exactly matched random predictor, decoder and activity parameters, saved at zero updates by this run only.',
            common_inputs='Previously constructed FIT-derived teacher keys, Family64, response basis, donor values and control predictions are reused. This is fresh predictor training, not a rebuild of upstream learned assets.',
            intervention='Program depth 0 versus 12; original terminal route disabled in all arms; AG context retained and jointly trainable.',
            capacity='Same graph-derived process grouping, U,V shapes and shared decoder width in all arms; grouping is held fixed and includes two-round typed FIT graph refinement.',
            null='Same role/split-specific degree-preserving membership rewiring for both depths; equal node/query degrees and per-query seed weights. Grouped effective rank and weighted group mass may differ.',
            loss='Complete shared objective including teacher alignment 1 and full-FIT reconstruction at every step; prediction loss uses deployed shared decoder.',
            optimizer='Backbone, activity, AG context, decoder and U,V learn jointly at .001 with original backbone multipliers; gain Adam .05 takes one example-weighted mean-gradient update after the complete FIT pass.',
            bounds='Same 5% initial FIT input-relative prediction RMS, .25 per-query program bound and 1.5 U/V spectral caps.',
            selection='Rank, gains, budget and endpoint fixed before scores. TUNE/HOLD do not select a model. One-pass screen; HOLD is development evidence.'),
        arms={})
    path = a.out/(a.pair+'.json')
    if a.resume_pair:
        previous=json.loads(path.read_text())
        assert previous['status']=='running'
        assert previous['revision']==a.parent_revision and previous['run_id']==a.parent_run_id
        for key in ('manifest_sha256','zero_update_initialization_sha256','program_basis_sha256'):
            assert previous[key]==result[key],key
        result=previous
        result['completion_run']=dict(revision=os.environ['GITHUB_SHA'],run_id=os.environ['GITHUB_RUN_ID'],
            scope='Reuse completed arm by verified checkpoint replay; train only the unfinished arm from the same zero-update initialization. No additional updates to completed arms.')
    scores = {}; arrays = {}
    for assignment in ('real', 'rewired'):
        label = a.pair+'_'+assignment
        tick = time.perf_counter()
        model, cfg, initial = initialize(env, monitor, 'real', common)
        model.shared_decoder = ProgramSharedDecoder.expand(model.shared_decoder)
        null, rewiring = rewired_table(model.activity, graph)
        null_hash = array_hash(null)
        result['rewiring'] = rewiring
        result['rewired_seed_sha256'] = null_hash
        model.activity = ProcessPrograms(model.activity, graph, RANK, null if assignment == 'rewired' else None)
        model.activity.base.enabled = False
        model.activity.program_depth = 0 if a.pair == 'direct' else 12
        if a.resume_pair and label in result['arms'] and result['arms'][label].get('checkpoint_replay_verified'):
            checkpoint=a.out/(label+'.pt');arm=result['arms'][label]
            assert sha(checkpoint)==arm['checkpoint_sha256']
            saved=torch.load(checkpoint,map_location='cuda',weights_only=True)
            assert saved['initial_sha256']==result['zero_update_initialization_sha256']
            assert saved['manifest_sha256']==manifest_hash
            model.load_state_dict(saved['state_dict'],strict=True)
            replay,after=evaluate(model,ctx,keys,shift,truth,monitor,offsets)
            assert max(abs(replay[k]-arm['after'][k]) for k in replay)<3e-7
            for s in truth:
                scores[label+'_'+s]=after[s]['pd'].detach().clone()
                arrays[label+'_'+s]=after[s]['pd'].cpu().numpy()
            print('FRESH_DEPTH_REUSED',label,json.dumps(replay),flush=True)
            del model,after,null,saved
            gc.collect();torch.cuda.empty_cache()
            continue
        with torch.no_grad():
            model.shared_decoder.activity_gain[:-1].zero_()
        arm = result['arms'][label] = dict(initialization=initial,training_revision=os.environ['GITHUB_SHA'],
            base_common_sha256=initial['common_core_sha256'],
            parameter_count=sum(p.numel() for p in model.parameters()),
            U_shape=list(model.activity.U.shape), V_shape=list(model.activity.V.shape),
            program_depth=model.activity.program_depth)
        arm['FIT_activity_geometry'] = geometry(model.activity, rows)
        arm['FIT_initialization'] = fit_program(model.activity, rows, truth['fit'], basis)
        cache = {}
        model.activity.program_enabled = False
        arm['initial_program_disabled'], _ = evaluate(model, ctx, keys, shift, truth, monitor, offsets, cache=cache)
        model.activity.program_enabled = True
        with torch.no_grad():
            arm['calibration'] = calibrate_gain(model, cache['fit'], mechanisms(model, idx))
        arm['initial'], _ = evaluate(model, ctx, keys, shift, truth, monitor, offsets, cache=cache)
        opt, gain_opt = optimizers(model, cfg, 'real')
        for group in opt.param_groups: group['lr'] = .001*group.get('multiplier', 1.)
        gain_opt.param_groups[0]['lr'] = .05
        assert all(p.is_cuda for p in model.parameters())
        assert all(b.is_cuda for b in model.activity.buffers())
        assert len(opt.state) == 0 and len(gain_opt.state) == 0
        tracked = ('activity.U', 'activity.V', 'activity.base.seed_logits', 'activity.base.relation_logits',
                   'activity.base.propagation_logit', 'activity.base.process_source_logits')
        before = {n:p.detach().clone() for n,p in model.named_parameters() if n in tracked or n.endswith('.context_weight')}
        order = torch.randperm(len(keys), device='cuda', generator=torch.Generator(device='cuda').manual_seed(123490))
        hiding = torch.Generator(device='cuda').manual_seed(130902)
        torch.cuda.manual_seed(343435)
        streams=[]; norms=[]; loss_rows=[]; loss_names=None
        gain_sum = torch.zeros_like(model.shared_decoder.activity_gain)
        model.train(); torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
        train_started = time.perf_counter()
        for step, batch in enumerate(order.split(128)):
            hidden = j.r.hide_for(ep, batch, hiding, cfg)
            streams.append((batch, hidden))
            prepared = PreparedEpisodes(ep, [(batch, hidden)])
            with model.core.reuse_evidence():
                total, parts = objective(model, ctx, fit, keys, batch, prepared, hidden, cfg, shift)
            if step == 0:
                names = ('activity.U', 'activity.V', 'activity.base.seed_logits', 'activity.base.relation_logits', 'activity.base.propagation_logit')
                parameters = dict(model.named_parameters())
                grads = torch.autograd.grad(parts['gene_correlation'], [parameters[n] for n in names], retain_graph=True, allow_unused=True)
                arm['prediction_loss_gradient_norms'] = {n:0. if g is None else float(g.norm()) for n,g in zip(names,grads)}
                assert arm['prediction_loss_gradient_norms']['activity.U'] > 0
                assert arm['prediction_loss_gradient_norms']['activity.V'] > 0
                if a.pair == 'direct':
                    assert grads[-1] is None and grads[-2] is None
                else:
                    assert arm['prediction_loss_gradient_norms']['activity.base.propagation_logit'] > 0
            opt.zero_grad(set_to_none=True); gain_opt.zero_grad(set_to_none=True)
            total.backward()
            assert model.activity.base.output_logits.grad is None
            torch._assert_async((model.shared_decoder.activity_gain.grad[:-1]==0).all(), 'Inactive terminal gain gradient')
            gain_sum.add_(model.shared_decoder.activity_gain.grad.detach(), alpha=len(batch))
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=False)
            torch._assert_async(torch.isfinite(norm), 'Nonfinite gradient')
            norms.append(norm.detach())
            if loss_names is None: loss_names = ['total']+list(parts)
            loss_rows.append(torch.stack([total.detach()]+[parts[n].detach() for n in loss_names[1:]]))
            opt.step(); constrain(model, 'real'); model.activity.constrain()
            del total, parts, prepared
        model.shared_decoder.activity_gain.grad = gain_sum / len(order)
        gain_opt.step(); constrain(model, 'real')
        torch.cuda.synchronize()
        arm['training_seconds'] = time.perf_counter()-train_started
        arm['peak_allocated_cuda_bytes'] = torch.cuda.max_memory_allocated()
        arm['updates'] = len(norms); arm['FIT_examples_seen'] = len(order)
        n = torch.stack(norms)
        arm['max_gradient_norm'] = float(n.max()); arm['clipped_steps'] = int((n>5).sum())
        arm['loss_columns'] = loss_names; arm['loss_curve'] = torch.stack(loss_rows).cpu().tolist()
        digest = hashlib.sha256()
        for batch, hidden in streams:
            digest.update(batch.cpu().numpy().tobytes()); digest.update(hidden.cpu().numpy().tobytes())
        arm['stream_sha256'] = digest.hexdigest()
        arm['parameter_update_norms'] = {n:float((p-before[n]).norm()) for n,p in model.named_parameters() if n in before}
        assert arm['parameter_update_norms']['activity.U'] > 0 and arm['parameter_update_norms']['activity.V'] > 0
        cache = {}
        arm['after'], after = evaluate(model, ctx, keys, shift, truth, monitor, offsets, cache=cache)
        model.activity.program_enabled = False
        arm['program_disabled'], off = evaluate(model, ctx, keys, shift, truth, monitor, offsets, cache=cache)
        model.activity.program_enabled = True
        arm['program_prediction_RMS'] = {s:float((after[s]['prediction']-off[s]['prediction']).square().mean().sqrt()/model.shared_decoder.response_rms) for s in truth}
        arm['max_query_program_prediction_RMS'] = {s:float((after[s]['prediction']-off[s]['prediction']).square().mean(1).sqrt().max()/model.shared_decoder.response_rms) for s in truth}
        assert max(arm['max_query_program_prediction_RMS'].values()) <= .2501
        arm['decoder_geometry'] = model.shared_decoder.geometry()
        if a.pair == 'propagated':
            model.activity.program_depth = 0
            arm['depth_disabled'], _ = evaluate(model, ctx, keys, shift, truth, monitor, offsets, cache=cache)
            model.activity.program_depth = 12
        checkpoint = a.out/(label+'.pt')
        torch.save(dict(state_dict=j.stage.cpu(model.state_dict()), optimizer=j.stage.cpu(opt.state_dict()),
            gain_optimizer=j.stage.cpu(gain_opt.state_dict()), cfg=cfg, rank=RANK, program_depth=model.activity.program_depth,
            terminal_enabled=False, ag_route='context_modulation', context_cap=.1, core_active=model.core.active,
            fresh_predictor_initialization=True, updates=arm['updates'], FIT_passes=1,
            manifest_sha256=manifest_hash, initial_sha256=result['zero_update_initialization_sha256'],
            revision=result['revision'], run_id=result['run_id']), checkpoint)
        arm['checkpoint_sha256'] = sha(checkpoint)
        model.load_state_dict(torch.load(checkpoint, map_location='cuda', weights_only=True)['state_dict'], strict=True)
        replay, _ = evaluate(model, ctx, keys, shift, truth, monitor, offsets)
        assert max(abs(replay[k]-arm['after'][k]) for k in replay) < 3e-7
        arm['checkpoint_replay_verified'] = True
        for s in truth:
            scores[label+'_'+s] = after[s]['pd'].detach().clone()
            arrays[label+'_'+s] = after[s]['pd'].cpu().numpy()
        arm['seconds'] = time.perf_counter()-tick
        write(path, result); print('FRESH_DEPTH_ARM', label, json.dumps(arm), flush=True)
        del model, opt, gain_opt, cache, after, off, before, streams, null
        gc.collect(); torch.cuda.empty_cache()
        if a.stop_after_arm==assignment:
            print('FRESH_DEPTH_STAGED',label,'saved; remaining arm is untrained',flush=True)
            return
    assert len({x['stream_sha256'] for x in result['arms'].values()}) == 1
    result['real_minus_rewired'] = {}
    for s in ('tune', 'hold'):
        d = scores[a.pair+'_real_'+s]-scores[a.pair+'_rewired_'+s]
        ix = torch.randint(len(d), (2000,len(d)), device='cuda', generator=torch.Generator(device='cuda').manual_seed(77812))
        result['real_minus_rewired'][s] = dict(mean=float(d.mean()), conditional_CI95=torch.quantile(d[ix].mean(1), d.new_tensor([.025,.975])).cpu().tolist())
    result.update(status='complete', seconds=time.perf_counter()-started)
    if a.resume_pair:result['seconds_scope']='Completion invocation only; original interrupted pair has a separate ninety-second wall budget.'
    np.savez_compressed(a.out/(a.pair+'_scores.npz'), **arrays)
    write(path, result); print('FRESH_DEPTH_RESULT', json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
