"""Fresh, staged, full-FIT training of the unified regulatory activity model."""
import argparse
import copy
import gc
import hashlib
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from diagnose_decoder_pressure import load_environment, coefficient_query
from check_shared_mechanism_decoder import j, rg, MechanismActivity, objective, evaluate
from probe_joint_process_activity import prepare, PreparedEpisodes, sha
from rico.domain.ag_context_route import configure_ag_route
from rico.domain.archive.shared_mechanism_decoder import SignedActivitySharedDecoder
from rico.domain.regulatory_gain_control import evidence_maps, project_spectral_ball_

ARMS = ('heterogeneous_baseline', 'real', 'target_shuffled')
SEED = 123460
TARGET_EPOCHS = 16


class BasisSum(nn.Module):
    """The heterogeneous baseline's fixed response-basis readout."""
    def __init__(self, basis):
        super().__init__()
        self.register_buffer('basis', basis.detach().clone())

    def forward(self, coefficient, activity):
        return 2 * coefficient @ self.basis.T


def initialize(env, monitor, label, common=None):
    _, graph, ctx, fit, ep, keys, *_ = env
    original_load = torch.load
    loads = []
    def checked_load(*args, **kwargs):
        value = original_load(*args, **kwargs)
        loads.append(str(args[0]))
        if isinstance(value, dict) and 'state_dict' in value:
            raise AssertionError('Fresh initializer attempted to load trained model state: ' + str(args[0]))
        return value
    with patch('torch.load', checked_load):
        model, cfg = rg.model_for(SEED, 'regulatory', fit, ep, 64,
            architecture='typed', distillation_weight=1., initial_regulatory_share=.05, execution='resident')
        configure_ag_route(model.core, 'context_modulation', .1)
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(718181); torch.cuda.manual_seed(718181)
            model.activity = MechanismActivity(graph)
            if common is None:model.activity.calibrate(monitor[0])
            model.shared_decoder = SignedActivitySharedDecoder(ctx['decoder'], len(model.activity.outputs))
        model.eval()
        if common is None:
            with torch.no_grad():
                coefficient, _ = coefficient_query(model, ctx, ep, keys, monitor[0])
                calibration = model.shared_decoder.calibrate(coefficient, model.activity(monitor[0]))
        else:
            assert common['training_updates'] == 0
            model.load_state_dict(common['state_dict'], strict=True)
            calibration = common['calibration']
    initial = dict(predictor_checkpoint_loads=0, initializer_input_loads=loads,
        common_core_sha256=j.state_hash(model.core.state_dict().items()),
        unified_state_sha256=j.state_hash(model.state_dict().items()), calibration=calibration)
    model.activity.execution = 'fused'
    model.shared_decoder.execution = 'contracted'
    model.activity.enabled = label != 'heterogeneous_baseline'
    model.activity.shuffled = label == 'target_shuffled'
    if label == 'heterogeneous_baseline':
        model.core.active[8:] = [False] * 4
        model.activity.requires_grad_(False)
        model.shared_decoder = BasisSum(ctx['decoder'])
        for encoder in (model.core.region_encoder, model.core.occupancy_encoder, model.core.cis_encoder):
            encoder.requires_grad_(False)
        for layer in model.core.layers:
            layer.context_weight.requires_grad_(False)
            layer.region_self_projection.requires_grad_(False)
            layer.region_mix_logit.requires_grad_(False)
            for operator in list(layer.messages.values())[8:]:
                operator.requires_grad_(False)
    initial['arm_initial_state_sha256'] = j.state_hash(model.state_dict().items())
    assert all(p.is_cuda for p in model.parameters())
    assert all(b.is_cuda for b in model.activity.buffers())
    return model, cfg, initial


def optimizers(model, cfg, label):
    activity, decoder = model.activity, model.shared_decoder
    del model.activity, model.shared_decoder
    try:
        opt = j.optimizer(model, cfg)
    finally:
        model.activity, model.shared_decoder = activity, decoder
    for group in opt.param_groups:
        group['params'] = [p for p in group['params'] if p.requires_grad]
        group['role'] = 'backbone'
    gain_opt = None
    if label != 'heterogeneous_baseline':
        gain = decoder.activity_gain
        context = [p for n,p in model.named_parameters() if n.endswith('.context_weight')]
        ids = {id(p) for p in context}
        for group in opt.param_groups:
            group['params'] = [p for p in group['params'] if id(p) not in ids]
        opt.add_param_group(dict(params=list(activity.parameters()) +
            [p for n,p in decoder.named_parameters() if n != 'activity_gain'],
            lr=.001, multiplier=1., weight_decay=0., role='mechanism'))
        opt.add_param_group(dict(params=context, lr=.001, multiplier=1., weight_decay=0., role='context'))
        gain_opt = torch.optim.Adam([gain], lr=.05)
    actual = [id(p) for optimizer in (opt,gain_opt) if optimizer is not None
              for group in optimizer.param_groups for p in group['params']]
    assert len(actual) == len(set(actual))
    assert set(actual) == {id(p) for p in model.parameters() if p.requires_grad}
    return opt, gain_opt


def constrain(model, label):
    model.core.constrain()
    if label != 'heterogeneous_baseline':
        project_spectral_ball_(evidence_maps(model.core), 1.)
        model.shared_decoder.constrain()


def write(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def main():
    p = argparse.ArgumentParser()
    for key in ('run','graph-run','regulatory-assets','out'):
        p.add_argument('--'+key, type=Path, required=True)
    p.add_argument('--through-epoch', type=int, required=True)
    p.add_argument('--integration-check',action='store_true',help='Two one-minibatch rounds per arm; execution validation only, never an accuracy run.')
    a = p.parse_args()
    assert 1 <= a.through_epoch <= TARGET_EPOCHS
    if a.integration_check:assert a.through_epoch==2
    target_epochs=2 if a.integration_check else TARGET_EPOCHS
    a.out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    env = load_environment(a, 'integration.json')
    input_record, graph, ctx, fit, ep, keys, shift, truth, offsets = env
    idx = torch.randperm(len(keys), device='cuda',
        generator=torch.Generator(device='cuda').manual_seed(142161))[:128]
    monitor = (idx, prepare(ep, ep.roots['fit'][idx]))
    input_manifest = dict(integration_check=a.integration_check,graph_sha256=input_record['graph_sha256'],
        AG_assets_sha256=sha(a.regulatory_assets/'regulatory_features.npz'),
        source_hashes=ctx.get('input_references', {}),
        context_hashes=ctx.get('hashes', {}),
        split_sizes={s:len(ctx['perts'][s]) for s in j.x.SPLITS},
        split_identity_hashes={s:hashlib.sha256('\n'.join(map(str,ctx['perts'][s])).encode()).hexdigest() for s in j.x.SPLITS},
        upstream='Existing FIT-derived teacher keys, Family64, response basis, donor memory and control prediction inputs; reused with declared lineage. Upstream teacher is not retrained in this comparison.',
        builder_entrypoints=['src/rico/experiments/archive/direct_mil_external_splits.py',
            'src/rico/experiments/archive/direct_mil_teacher_input_probes.py',
            'src/rico/experiments/archive/direct_mil_ag_relations.py',
            'tools/compile_directed_process_graph.py', 'tools/compile_mechanism_graph.py',
            'tools/build_mil_regulatory_assets.py', 'tools/fetch_mechanism_sources.py'],
        cached_response_predictor_predictions_used=False,
        cached_upstream_control_state_predictions_used=True)
    input_hash = hashlib.sha256(json.dumps(input_manifest, sort_keys=True).encode()).hexdigest()
    target = a.out/'fresh_training.json'
    if target.exists():
        result = json.loads(target.read_text())
        assert result['input_manifest_sha256'] == input_hash
        assert result['code_revision'] == os.environ['GITHUB_SHA']
        assert result['fresh_predictor_initialization'] and result['seed'] == SEED
    else:
        result = dict(status='running', code_revision=os.environ['GITHUB_SHA'], run_id=os.environ['GITHUB_RUN_ID'],
            seed=SEED, fresh_predictor_initialization=True, input_manifest_sha256=input_hash,
            input_manifest=input_manifest, graph_sha256=input_record['graph_sha256'],
            protocol=dict(target_epochs=target_epochs, integration_check=a.integration_check, batch_size=128, FIT_per_epoch=128 if a.integration_check else len(keys),
                baseline='The established eight heterogeneous relations and original fixed basis-sum readout; resident typed implementation with added AG relations disabled.',
                real='Bounded AG context plus full directed activity and signed shared decoder, all predictor parameters freshly initialized.',
                shuffled='Same fresh initialization, coverage and per-query channel scale; terminal gene axis permuted with the pinned seed. AG context is common to real and shuffled.',
                loss='Common full objective; gene-Pearson is computed through the evaluated readout in every arm, alignment remains 1. Historical baseline used a different training readout; this is a matched architecture comparison under the common deployed objective.',
                reconstruction='Complete FIT ordinary leave-one-out reconstruction each minibatch, no subsampling.',
                optimizer='Fresh AdamW: backbone .001 epochs1-8 then .0003 epochs9-16, original group multipliers; AG context and activity/directions .001 then .0003.',
                shared_gains='Fresh Adam on the 13 signed gains, .05 then .015; one step per epoch using the example-weighted mean of gradients from all FIT minibatches. Other parameters update jointly each minibatch.',
                selection=('Execution check only: two rounds, one minibatch per arm per round; scores validate execution and are not an accuracy comparison.' if a.integration_check else 'Fixed epoch16 endpoint, no outcome-based stopping or checkpoint selection; TUNE/HOLD reported each epoch. HOLD remains development evidence.'),
                calibration='FIT input statistics only; context cap .1 per layer, activity bound .25 of fixed FIT response reference; inherited factor gains fixed at one.',
                training_from_inputs_scope='Fresh predictor; upstream learned FIT inputs reused explicitly. Full upstream rebuild has not been performed here.'),
            arms={label:dict(history=[]) for label in ARMS}, completed_epochs=0)
        write(target,result)
    # A common zero-update initialization belongs to THIS fresh run. It enforces
    # exact paired weights/calibration despite nondeterministic CUDA scatter sums.
    initial_path = a.out/'fresh_initialization.pt'
    if initial_path.exists():
        assert sha(initial_path) == result['fresh_initialization_sha256']
        common = torch.load(initial_path, map_location='cpu', weights_only=True)
        assert common['training_updates'] == 0 and common['input_manifest_sha256'] == input_hash
    else:
        assert result['completed_epochs'] == 0
        initial_model,_,initial_receipt = initialize(env,monitor,'real')
        common = dict(state_dict=j.stage.cpu(initial_model.state_dict()),
            calibration=initial_receipt['calibration'], training_updates=0, seed=SEED,
            input_manifest_sha256=input_hash, code_revision=os.environ['GITHUB_SHA'])
        torch.save(common,initial_path)
        result['fresh_initialization_sha256'] = sha(initial_path)
        result['fresh_initialization'] = initial_receipt
        write(target,result)
        del initial_model;gc.collect();torch.cuda.empty_cache()
    begin = result['completed_epochs'] + 1
    live = {}  # Retain models and optimizer state on CUDA across epochs.
    for epoch in range(begin, a.through_epoch+1):
        streams = {}
        for label in ARMS:
            arm = result['arms'][label]
            if arm['history'] and arm['history'][-1]['epoch'] == epoch:
                streams[label] = arm['history'][-1]['training_stream_sha256']
                continue
            was_resident = label in live
            if label in live:
                model,cfg,opt,gain_opt = live[label]
            else:
                model,cfg,initial = initialize(env,monitor,label,common)
                opt,gain_opt = optimizers(model,cfg,label)
                if epoch == 1:
                    arm['initialization'] = initial
                    arm['initial_scores'],_ = evaluate(model,ctx,keys,shift,truth,monitor,offsets)
                else:
                    checkpoint = a.out/(label+'_latest.pt')
                    assert sha(checkpoint) == arm['checkpoint_sha256']
                    saved = torch.load(checkpoint,map_location='cuda',weights_only=True)
                    assert saved['epoch'] == epoch-1 and saved['input_manifest_sha256'] == input_hash
                    assert saved['fresh_predictor_initialization']
                    model.load_state_dict(saved['state_dict'],strict=True)
                    opt.load_state_dict(saved['optimizer'])
                    if gain_opt is not None:gain_opt.load_state_dict(saved['gain_optimizer'])
                live[label] = (model,cfg,opt,gain_opt)
            lr = .001 if epoch <= 8 else .0003
            for group in opt.param_groups:group['lr'] = lr*group['multiplier']
            if gain_opt is not None:gain_opt.param_groups[0]['lr'] = .05 if epoch <= 8 else .015
            order = torch.randperm(len(keys),device='cuda',
                generator=torch.Generator(device='cuda').manual_seed(SEED+29+epoch))
            if a.integration_check:order=order[:128]
            hiding = torch.Generator(device='cuda').manual_seed(SEED+7441+epoch)
            torch.cuda.manual_seed(343434+epoch)
            stream = hashlib.sha256(); sums={}; norms=[]; group_max={}; stream_rows=[]
            prefixes=('core.graph_input.','core.region_encoder.','core.occupancy_encoder.','activity.','shared_decoder.')
            gradient_groups={prefix:[v for n,v in model.named_parameters() if n.startswith(prefix)] for prefix in prefixes}
            gain_sum = torch.zeros_like(model.shared_decoder.activity_gain) if gain_opt is not None else None
            tick=time.perf_counter(); model.train()
            for batch in order.split(128):
                hidden=j.r.hide_for(ep,batch,hiding,cfg)
                prepared=PreparedEpisodes(ep,[(batch,hidden)])
                stream_rows.append((batch,hidden))
                with model.core.reuse_evidence():
                    total,parts=objective(model,ctx,fit,keys,batch,prepared,hidden,cfg,shift)
                opt.zero_grad(set_to_none=True)
                if gain_opt is not None:gain_opt.zero_grad(set_to_none=True)
                total.backward()
                if gain_sum is not None:
                    gain_sum += len(batch)*model.shared_decoder.activity_gain.grad.detach()
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=False)
                torch._assert_async(torch.isfinite(norm),'Nonfinite gradient norm')
                norms.append(norm.detach())
                for prefix,parameters in gradient_groups.items():
                    squared=[v.grad.detach().square().sum() for v in parameters if v.grad is not None]
                    g=torch.stack(squared).sum().sqrt() if squared else norm.new_zeros(())
                    group_max[prefix]=torch.maximum(group_max.get(prefix,g),g)
                opt.step();constrain(model,label)
                for name,value in parts.items():sums[name]=sums.get(name,0.)+len(batch)*value.detach().double()
                del total,parts,prepared
            if gain_opt is not None:
                model.shared_decoder.activity_gain.grad=gain_sum/len(order)
                torch.nn.utils.clip_grad_norm_([model.shared_decoder.activity_gain],5.,error_if_nonfinite=True)
                gain_opt.step();constrain(model,label)
            # Drain diagnostics once per epoch; preserve the exact byte order of
            # the earlier stream hash without synchronizing every minibatch.
            batches=torch.cat([b for b,h in stream_rows]).cpu().numpy()
            masks=torch.stack([h for b,h in stream_rows]).cpu().numpy()
            start=0
            for i,(batch,_) in enumerate(stream_rows):
                stream.update(batches[start:start+len(batch)].tobytes());stream.update(masks[i].tobytes());start+=len(batch)
            norms=torch.stack(norms).cpu().tolist()
            names=list(sums);values=torch.stack([sums[n] for n in names]).cpu().tolist();sums=dict(zip(names,values))
            names=list(group_max);values=torch.stack([group_max[n] for n in names]).cpu().tolist();group_max=dict(zip(names,values))
            row=dict(epoch=epoch,reused_resident_model=was_resident,examples=len(order),updates=len(norms),losses={k:v/len(order) for k,v in sums.items()},
                training_seconds=time.perf_counter()-tick,max_gradient_norm=max(norms),
                clipped_steps=sum(n>5 for n in norms),gradient_max=group_max,training_stream_sha256=stream.hexdigest())
            readout_cache={}
            row['scores'],arrays=evaluate(model,ctx,keys,shift,truth,monitor,offsets,cache=readout_cache)
            if label != 'heterogeneous_baseline':
                model.activity.enabled=False
                row['activity_disabled'],off=evaluate(model,ctx,keys,shift,truth,monitor,offsets,cache=readout_cache)
                model.activity.enabled=True
                row['activity_RMS']={s:float((arrays[s]['prediction']-off[s]['prediction']).square().mean().sqrt()) for s in truth}
                row['activity_relative_FIT_RMS']=row['activity_RMS']['fit']/float(model.shared_decoder.response_rms)
                row['gain_gradient_full_epoch']=(gain_sum/len(order)).cpu().tolist()
                row['decoder_geometry']=model.shared_decoder.geometry()
                assert max(row['decoder_geometry'][k] for k in ('input_spectral','output_spectral')) <= 1.50001
                if epoch in (1,4,8,16):
                    model.core.active[8:]=[False]*4
                    row['AG_context_disabled'],_=evaluate(model,ctx,keys,shift,truth,monitor,offsets)
                    model.core.active[8:]=[True]*4
            if epoch in (1,4,8,16):
                np.savez_compressed(a.out/(label+f'_epoch{epoch}_scores.npz'),
                    **{s:arrays[s]['pd'].cpu().numpy() for s in j.x.SPLITS})
            arm['history'].append(row);streams[label]=stream.hexdigest()
            checkpoint=a.out/(label+'_latest.pt')
            torch.save(dict(state_dict=j.stage.cpu(model.state_dict()),optimizer=j.stage.cpu(opt.state_dict()),
                gain_optimizer=j.stage.cpu(gain_opt.state_dict()) if gain_opt is not None else None,
                epoch=epoch,config=cfg,seed=SEED,arm=label,fresh_predictor_initialization=True,integration_check=a.integration_check,
                initial_state_sha256=arm['initialization']['arm_initial_state_sha256'],
                input_manifest_sha256=input_hash,graph_sha256=input_record['graph_sha256'],
                ag_route='context_modulation',context_cap=.1,core_active=model.core.active,
                activity_enabled=model.activity.enabled,activity_shuffled=model.activity.shuffled,
                decoder_mode='basis_sum' if label=='heterogeneous_baseline' else 'signed_activity_unit_directions'),
                checkpoint)
            arm['checkpoint_sha256']=sha(checkpoint)
            if epoch in (1,16):
                model.load_state_dict(torch.load(checkpoint,map_location='cuda',weights_only=True)['state_dict'],strict=True)
                replay,_=evaluate(model,ctx,keys,shift,truth,monitor,offsets)
                assert max(abs(replay[k]-row['scores'][k]) for k in replay)<3e-7
                row['checkpoint_replay_verified']=True
            write(target,result)
            print('FRESH_EPOCH '+json.dumps(dict(arm=label,**row)),flush=True)
            del model,opt,gain_opt,arrays,readout_cache
        assert len(set(streams.values())) == 1
        assert len({v['initialization']['common_core_sha256'] for v in result['arms'].values()}) == 1
        assert result['arms']['real']['initialization']['unified_state_sha256'] == result['arms']['target_shuffled']['initialization']['unified_state_sha256']
        result['completed_epochs']=epoch
        result['status']='complete' if epoch==target_epochs else 'stage_complete'
        result['peak_cuda_bytes']=torch.cuda.max_memory_allocated()
        write(target,result)
    if a.integration_check:
        assert all(v['history'][1]['reused_resident_model'] for v in result['arms'].values())
        result['interpretation']='Execution validation only: two 128-query minibatches per arm, full FIT reconstruction each step. Scores are not an accuracy comparison.'
    result['last_stage_seconds']=time.perf_counter()-started
    write(target,result)
    print('FRESH_STAGE_RESULT '+json.dumps(result),flush=True)


if __name__ == '__main__':
    main()

