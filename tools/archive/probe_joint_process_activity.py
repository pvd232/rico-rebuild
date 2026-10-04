"""Capped three-arm, jointly trained process integration experiment on L4."""
import argparse
import copy
import hashlib
import inspect
import json
from pathlib import Path
import time

import numpy as np
import torch

from rico.domain.archive.joint_process_activity import JointProcessCore, ProcessActivity
from rico.experiments.archive import direct_mil_joint_hetero as j


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(ep, roots, hidden=None, chunk=64):
    return dict(roots=roots, hidden=hidden, pack_chunk=chunk,
                packs=[ep.prepare(roots[i:i + chunk], hidden) for i in range(0, len(roots), chunk)])


class PreparedEpisodes:
    def __init__(self, original, batches):
        self.packs = {(idx.data_ptr(), hidden.data_ptr()): prepare(original, original.roots['fit'][idx], hidden)
                      for idx, hidden in batches}

    def build(self, idx, hidden):
        return self.packs[idx.data_ptr(), hidden.data_ptr()]


def objective(model, ctx, fit, keys, idx, prepared, hidden, cfg, shift):
    total, parts, _, weights = j.r.objective(model, ctx, fit, keys, idx, prepared, hidden, cfg)
    calibrated = weights.pow(1. / j.a.POLICY['temperature_multiplier'])
    calibrated = calibrated / calibrated.sum(1, keepdim=True)
    prediction = 2. * ((calibrated @ fit['memory']) @ fit['decoder'].T) + shift['fit'][idx]
    weight = j.r.weights_for(fit, cfg, idx) if cfg.get('reliability') == 'all' else 1.
    actual_gene = cfg['gene_corr'] * (weight * (1. - j.r.row_pd(prediction, fit['global_truth'][idx]))).mean()
    total = total - parts['gene_correlation'] + actual_gene
    parts['gene_correlation'] = actual_gene
    return total, parts


@torch.no_grad()
def evaluate(model, ctx, keys, shift, truth, monitor):
    model.eval()
    saved = model.log_temperature.clone()
    result, arrays = {}, {}
    try:
        model.log_temperature.add_(np.log(j.a.POLICY['temperature_multiplier']))
        for split in ('fit', 'tune', 'hold'):
            if split == 'fit':
                idx, desc = monitor
                identity, target = ctx['student_features'][split][idx], truth[split][idx]
                offset = shift[split][idx]
            else:
                idx, desc = None, ctx['graph'][split]
                identity, target, offset = ctx['student_features'][split], truth[split], shift[split]
            query = model.query(identity, desc)
            coefficient, _ = model.retrieve(query, identity, ctx['student_features']['fit'], keys, ctx['memory'], idx)
            prediction = 2. * (coefficient @ ctx['decoder'].T) + offset
            pd = j.r.row_pd(prediction, target)
            result[split + ('_monitor_PD' if split == 'fit' else '_PD')] = float(pd.mean())
            arrays[split] = dict(pd=pd, prediction=prediction, query=query)
    finally:
        model.log_temperature.copy_(saved)
    return result, arrays


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--assets', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--steps', type=int, default=3)
    args = p.parse_args()
    start = time.perf_counter()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.mha.set_fastpath_enabled(False)
    j.stage.d.PRESERVE_QUERY_CORE = True
    j.c.base.seed_all(123460)
    receipt = json.loads((args.assets / 'intervention_receipt.json').read_text())
    assert sha(args.assets / 'process_interventions.npz') == receipt['graph_sha256']
    z = np.load(args.assets / 'process_interventions.npz', allow_pickle=False)
    ctx, _, fit, ep, keys, shift, _ = j.context(j.ASSETS)
    ctx = dict(ctx, graph={s: prepare(ep, ep.roots[s]) for s in j.x.SPLITS})
    ctx['decoder'] = torch.as_tensor(ctx['decoder'], device='cuda')
    shift = {s: torch.as_tensor(v, device='cuda') for s, v in shift.items()}
    for s in j.x.SPLITS:
        np.testing.assert_array_equal(z['perturbations'][z['splits'] == s], ctx['perts'][s])
    all_roots = torch.cat([ep.roots[s] for s in j.x.SPLITS])
    root_to_row = torch.full((len(ep.row),), -1, dtype=torch.long, device='cuda')
    root_to_row[all_roots] = torch.arange(len(all_roots), device='cuda')
    assert bool((root_to_row[all_roots] >= 0).all())
    real = torch.as_tensor(z['values'], device='cuda')
    permutation = torch.as_tensor(z['permutation'], device='cuda')
    banks = dict(real=real, shuffled=real[permutation])
    channels = torch.as_tensor(z['group_channels'], device='cuda')
    # Keep real intervention severity attached to each query in the null, so
    # alternative availability is respected without introducing a scale mismatch.
    channel_mass = torch.stack([real[:, channels == c].sum(1) for c in range(7)], 1)
    exposure_strength = (channel_mass.sum(1) / channel_mass.gt(0).sum(1).clamp_min(1)).clamp(0., 1.)
    torch.testing.assert_close(real.ne(0).any(1), banks['shuffled'].ne(0).any(1))
    truth = {}
    for s in j.x.SPLITS:
        target = j.c.load(j.r.SOURCE / 'truth' / f'{s}.npz')
        np.testing.assert_array_equal(target['perts'], ctx['perts'][s])
        truth[s] = torch.as_tensor(target['historical'], device='cuda')
    saved = torch.load(args.checkpoint, map_location='cuda', weights_only=True)
    result = dict(status='in_progress', graph_sha256=receipt['graph_sha256'],
                  checkpoint_sha256=sha(args.checkpoint), script_sha256=sha(__file__),
                  module_sha256=sha(inspect.getfile(ProcessActivity)),
                  protocol=dict(steps=args.steps, batch_size=128, learning_rate=.0003, seed=123460,
                      all_backbone_parameters_trainable=True, teacher_alignment='inherited unchanged',
                      prediction_objective='deployed gain2 / shift100 / temperature0.975 gene-Pearson in every arm',
                      other_losses='inherited coefficient, alignment, VarPro reconstruction and metric penalty',
                      selection='fixed step count; no TUNE/HOLD selection; HOLD is development evidence',
                      initial_contribution='2% of FIT median backbone preactivation norm times known exposure strength (<=1)',
                      maximum_contribution='10% of same fixed FIT norm; unit-norm messages; projection Frobenius <=1',
                      null=receipt['null']), coverage=receipt['coverage'], arms={})
    output = args.assets / 'comparison.json'
    write = lambda: output.write_text(json.dumps(result, indent=2) + '\n')
    baseline_initial_arrays = None
    score_arrays = {}
    batches = None
    initial_message_norm = None
    for label in ('hetero_continuation', 'real', 'shuffled'):
        arm_start = time.perf_counter()
        model, cfg = j.model_for(123460, 'hetero', fit, ep, 64)
        model.load_state_dict(saved['state_dict'], strict=True)
        opt = j.optimizer(model, cfg)
        opt.load_state_dict(copy.deepcopy(saved['optimizer']))
        original = {n: v.detach().clone() for n, v in model.named_parameters() if v.requires_grad}
        JointProcessCore.attach(model.core, None, root_to_row)
        if batches is None:
            order = torch.randperm(len(keys), device='cuda', generator=torch.Generator(device='cuda').manual_seed(142161))
            gen = torch.Generator(device='cuda').manual_seed(142331)
            batches = [(order[i * 128:(i + 1) * 128], None) for i in range(args.steps)]
            batches = [(idx, j.r.hide_for(ep, idx, gen, cfg)) for idx, _ in batches]
            prepared = PreparedEpisodes(ep, batches)
            monitor = (batches[0][0], prepare(ep, ep.roots['fit'][batches[0][0]]))
            model.eval()
            with torch.no_grad():
                hidden = model.core.preactivation(ctx['student_features']['fit'], ctx['graph']['fit'])
                reference_norm = float(hidden.norm(dim=1).median())
            result['fit_calibration'] = dict(median_hidden_norm=reference_norm, statistic_rows=len(keys))
        if label != 'hetero_continuation':
            activity = ProcessActivity(banks[label], channels, model.core.graph_input.out_features, reference_norm, exposure_strength)
            model.core.process_activity, model.core.process_enabled = activity, True
            opt.add_param_group(dict(params=list(activity.parameters()), lr=.0003, multiplier=1., weight_decay=0.))
            with torch.no_grad():
                message = activity(torch.arange(len(real), device='cuda'))
                norms = message.norm(dim=1)
                covered = real.ne(0).any(1)
                torch.testing.assert_close(norms[covered], .02 * reference_norm * exposure_strength[covered], atol=1e-6, rtol=1e-5)
                assert bool((norms[~covered] == 0).all())
                if initial_message_norm is None:
                    initial_message_norm = norms.clone()
                else:
                    torch.testing.assert_close(norms, initial_message_norm, atol=1e-6, rtol=1e-5)
            assert all(v.is_cuda for v in activity.parameters()) and all(v.is_cuda for v in activity.buffers())
        actual = [id(v) for group in opt.param_groups for v in group['params'] if v.requires_grad]
        expected = {id(v) for v in model.parameters() if v.requires_grad}
        assert len(actual) == len(set(actual)) and set(actual) == expected
        for group in opt.param_groups:
            group['lr'] = .0003 * group['multiplier']
        initial, initial_arrays = evaluate(model, ctx, keys, shift, truth, monitor)
        if label == 'hetero_continuation':
            assert abs(initial['tune_PD'] - .6625077597087649) < 2e-7
            assert abs(initial['hold_PD'] - .6188527202431726) < 2e-7
            baseline_initial_arrays = initial_arrays
        arm = result['arms'][label] = dict(initial=initial, steps=[])
        if label != 'hetero_continuation':
            arm['initial_prediction_rms_change'] = {s: float((initial_arrays[s]['prediction'] - baseline_initial_arrays[s]['prediction']).square().mean().sqrt()) for s in j.x.SPLITS}
            assert arm['initial_prediction_rms_change']['fit'] > 1e-6, 'Silent process branch'
            arm['process_parameters'] = sum(v.numel() for v in activity.parameters())
        torch.cuda.manual_seed(343434)
        for step, (idx, hidden) in enumerate(batches):
            model.train()
            total, parts = objective(model, ctx, fit, keys, idx, prepared, hidden, cfg, shift)
            gain_before = model.core.process_activity.gain_logit.detach().clone() if label != 'hetero_continuation' else None
            if step == 0 and label != 'hetero_continuation':
                pressure = {}
                for name, term in parts.items():
                    grad, = torch.autograd.grad(term, activity.gain_logit, retain_graph=True, allow_unused=True)
                    pressure[name] = float(-grad.detach()) if grad is not None else 0.
                arm['signed_gain_pressure_negative_dL_dlogit'] = pressure
            opt.zero_grad(set_to_none=True)
            total.backward()
            grad_names = ('core.student.', 'core.layers.', 'matrix', 'core.process_activity.')
            grad_stats = {prefix: torch.stack([v.grad.detach().square().sum() for n, v in model.named_parameters()
                          if n.startswith(prefix) and v.grad is not None]).sum().sqrt()
                          for prefix in grad_names if prefix != 'core.process_activity.' or label != 'hetero_continuation'}
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            opt.step()
            model.core.constrain()
            row = dict(step=step + 1, total=float(total.detach()), losses={k: float(v.detach()) for k, v in parts.items()},
                       gradient_norm=float(norm), gradient_groups={k: float(v) for k, v in grad_stats.items()})
            assert all(v > 0 for v in row['gradient_groups'].values())
            if gain_before is not None:
                row.update(gain_fraction=float(.1 * activity.gain_logit.sigmoid()),
                           actual_gain_logit_update=float(activity.gain_logit.detach() - gain_before),
                           process_gradient_norms={n: float(v.grad.detach().norm())
                                                   for n, v in activity.named_parameters()})
            arm['steps'].append(row)
            print(label, json.dumps(row), flush=True)
            write()
        arm['after'], after_arrays = evaluate(model, ctx, keys, shift, truth, monitor)
        arm['shared_parameter_update_norm'] = float(torch.stack([(v.detach() - original[n]).square().sum()
                                                     for n, v in model.named_parameters() if n in original]).sum().sqrt())
        assert arm['shared_parameter_update_norm'] > 0
        for s in j.x.SPLITS:
            score_arrays[label + '_' + s] = after_arrays[s]['pd'].cpu().numpy()
        if label != 'hetero_continuation':
            model.core.process_enabled = False
            arm['disabled'], disabled_arrays = evaluate(model, ctx, keys, shift, truth, monitor)
            arm['prediction_rms_change_when_disabled'] = {s: float((after_arrays[s]['prediction'] - disabled_arrays[s]['prediction']).square().mean().sqrt()) for s in j.x.SPLITS}
            for s in j.x.SPLITS:
                score_arrays[label + '_disabled_' + s] = disabled_arrays[s]['pd'].cpu().numpy()
            model.core.process_enabled = True
            arm['final_gain_fraction'] = float(.1 * activity.gain_logit.sigmoid())
            arm['final_channel_weights'] = activity.channel_logits.softmax(0).detach().cpu().tolist()
            arm['bounds'] = dict(program_row_norm_max=float(activity.program.norm(dim=1).max()),
                                 projection_frobenius=float(activity.projection.weight.norm()))
        torch.save(dict(state_dict=j.stage.cpu(model.state_dict()), optimizer=j.stage.cpu(opt.state_dict()),
                        graph_sha256=receipt['graph_sha256'], steps=args.steps, arm=label), args.assets / (label + '.pt'))
        arm['seconds'] = time.perf_counter() - arm_start
        print('ARM_COMPLETE', label, json.dumps(arm['after']), flush=True)
        write()
        del model, opt, original
    np.savez_compressed(args.assets / 'per_perturbation_scores.npz', **score_arrays)
    result.update(status='complete', seconds=time.perf_counter() - start,
                  gpu_max_allocated_bytes=torch.cuda.max_memory_allocated(),
                  integration_checks=dict(reference_checkpoint_reproduced=True, matched_coverage=True,
                       matched_initial_contribution_norm=True, finite_nonzero_joint_gradients=True,
                       optimizer_coverage=True, active_prediction_sensitivity=True,
                       process_parameters_and_buffers_on_cuda=True, no_process_host_transfers_in_forward=True))
    write()
    print('COMPLETE', result['seconds'], flush=True)


if __name__ == '__main__':
    main()
