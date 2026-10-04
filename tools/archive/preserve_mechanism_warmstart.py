"""Restore the successful backbone without discarding learned activity state."""
import argparse
import copy
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from audit_baseline_recovery import transplant_shared
from diagnose_decoder_pressure import load_environment, load_model, coefficient_query
from check_shared_mechanism_decoder import j, rg, evaluate, mechanisms
from probe_joint_process_activity import prepare, sha


def source_optimizer(model, cfg, saved):
    activity, decoder = model.activity, model.shared_decoder
    del model.activity, model.shared_decoder
    try:
        opt = j.optimizer(model, cfg)
    finally:
        model.activity, model.shared_decoder = activity, decoder
    opt.add_param_group(dict(params=list(activity.parameters()) + [p for n,p in decoder.named_parameters() if n!='activity_gain'],
                             lr=.001, multiplier=1., weight_decay=0.))
    opt.add_param_group(dict(params=[decoder.activity_gain], lr=.05, multiplier=1., weight_decay=0.))
    opt.load_state_dict(copy.deepcopy(saved['optimizer']))
    return opt


def mechanism_hash(model):
    return j.state_hash((n,v) for n,v in model.state_dict().items() if n.startswith(('activity.', 'shared_decoder.')))


def main():
    p = argparse.ArgumentParser()
    for k in ('run','graph-run','regulatory-assets','baseline','out'):
        p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
    env=load_environment(a,'integration.json')
    training,graph,ctx,fit,ep,keys,shift,truth,offsets=env
    source,cfg,saved=load_model(a,env,'real','');source.eval()
    source_opt=source_optimizer(source,cfg,saved)
    baseline=torch.load(a.baseline,map_location='cuda',weights_only=True)
    assert sha(a.baseline)=='764476081e97ac69e1509ca5bfaee28f5d277a6ddcf3c573959d026a9c0b2c12'
    original,base_cfg=j.model_for(123460,'hetero',fit,ep.original,64)
    original.load_state_dict(baseline['state_dict'],strict=True)
    original_opt=j.optimizer(original,base_cfg);original_opt.load_state_dict(copy.deepcopy(baseline['optimizer']))
    idx=torch.randperm(len(keys),device='cuda',generator=torch.Generator(device='cuda').manual_seed(142161))[:128]
    monitor=(idx,prepare(ep,ep.roots['fit'][idx]))
    with torch.no_grad():
        fixed_coeff,_=coefficient_query(source,ctx,ep,keys,idx)
        fixed_activity=mechanisms(source,idx)
        fixed_prediction=source.shared_decoder(fixed_coeff,fixed_activity)
    learned_hash=mechanism_hash(source)
    result=dict(status='in_progress',execution={k:os.environ.get(k) for k in ('GITHUB_SHA','GITHUB_RUN_ID')},
        source_checkpoint_sha256=sha(a.run/'real.pt'),baseline_sha256=sha(a.baseline),graph_sha256=training['graph_sha256'],
        protocol='Checkpoint-only warm start, no training/held-out gradients or outcome-based calibration. Retain learned signed activity and decoder exactly. Restore verified heterogeneous weights. Compare the old trained AG response route to its original seeded initialization with the same topology and assay inputs.',
        learned_mechanism_sha256=learned_hash,scores={})
    def write():
        (a.out/'warmstart.json').write_text(json.dumps(result,indent=2)+'\n')
    def score(label,model):
        scores,arrays=evaluate(model,ctx,keys,shift,truth,monitor,offsets)
        result['scores'][label]=scores;write();print('WARMSTART_SCORE',label,json.dumps(scores),flush=True)
        return arrays
    source_arrays=score('source_trained_AG_and_learned_mechanism',source)
    assert max(abs(result['scores']['source_trained_AG_and_learned_mechanism'][k]-training['arms']['real']['after'][k])
               for k in training['arms']['real']['after'])<3e-7
    source.activity.enabled=False;source_off=score('source_activity_disabled',source);source.activity.enabled=True
    source_rms=float((source_arrays['fit']['prediction']-source_off['fit']['prediction']).square().mean().sqrt())
    result['transplant']=transplant_shared(source,baseline['state_dict'])
    score('baseline_with_trained_AG_and_learned_mechanism',source)

    # Only old AG-specific parameters receive their original seeded values.
    # The process model, signed gains, learned output maps and calibration never
    # call reset_parameters or calibrate and are copied from the learned source.
    warm,cfg=rg.model_for(123460,'regulatory',fit,ep,64,architecture='typed',distillation_weight=1.,initial_regulatory_share=.05,execution='resident')
    transplant_shared(warm,baseline['state_dict'])
    opt=j.optimizer(warm,cfg)
    for target,prior in zip(opt.param_groups,original_opt.param_groups,strict=True):
        for key,value in prior.items():
            if key!='params':target[key]=copy.deepcopy(value)
    # CSR tensors do not support Python deepcopy in this runtime. Rebuild only
    # immutable buffers from the same pinned graph, then strictly restore every
    # learned parameter and calibration buffer before any evaluation.
    warm.activity=type(source.activity)(graph)
    warm.activity.load_state_dict(source.activity.state_dict(),strict=True)
    warm.shared_decoder=copy.deepcopy(source.shared_decoder)
    opt.add_param_group(dict(params=list(warm.activity.parameters())+[p for n,p in warm.shared_decoder.named_parameters() if n!='activity_gain'],
                             lr=.001,multiplier=1.,weight_decay=0.))
    opt.add_param_group(dict(params=[warm.shared_decoder.activity_gain],lr=.05,multiplier=1.,weight_decay=0.))
    base_named=dict(original.named_parameters());source_named=dict(source.named_parameters())
    restored=[];fresh=[]
    for name,param in warm.named_parameters():
        if not param.requires_grad:continue
        prior=source_named.get(name) if name.startswith(('activity.','shared_decoder.')) else base_named.get(name)
        prior_opt=source_opt if name.startswith(('activity.','shared_decoder.')) else original_opt
        if prior is not None and prior.shape==param.shape and prior in prior_opt.state:
            opt.state[param]=copy.deepcopy(prior_opt.state[prior]);restored.append(name)
        else:
            fresh.append(name)
    actual=[id(p) for g in opt.param_groups for p in g['params'] if p.requires_grad]
    assert len(actual)==len(set(actual)) and set(actual)=={id(p) for p in warm.parameters() if p.requires_grad}
    assert mechanism_hash(warm)==learned_hash
    with torch.no_grad():
        for name,value in source.activity.named_buffers():
            other=dict(warm.activity.named_buffers())[name]
            if value.layout==torch.sparse_csr:
                assert torch.equal(value.crow_indices(),other.crow_indices())
                assert torch.equal(value.col_indices(),other.col_indices())
                assert torch.equal(value.values(),other.values())
            else:assert torch.equal(value,other),name
        transferred=mechanisms(warm,idx)
        repeated=mechanisms(source,idx)
        # CUDA index_add uses atomic sums. Even repeated calls on the untouched
        # source can differ by float32 reduction order; state/buffers stay exact.
        torch.testing.assert_close(transferred,fixed_activity,atol=2e-6,rtol=2e-5)
        torch.testing.assert_close(repeated,fixed_activity,atol=2e-6,rtol=2e-5)
        torch.testing.assert_close(warm.shared_decoder(fixed_coeff,fixed_activity),fixed_prediction,atol=0,rtol=0)
        transferred_prediction=warm.shared_decoder(fixed_coeff,transferred)
        torch.testing.assert_close(transferred_prediction,fixed_prediction,atol=2e-6,rtol=2e-5)
    result['preservation']=dict(learned_parameters_and_calibration_bitwise_equal=True,
        graph_buffers_bitwise_equal=True,fixed_decoder_inputs_prediction_bitwise_equal=True,
        source_activity_repeat_max_abs=float((repeated-fixed_activity).abs().max()),
        transferred_activity_max_abs=float((transferred-fixed_activity).abs().max()),
        transferred_prediction_max_abs=float((transferred_prediction-fixed_prediction).abs().max()),
        activity_replay_tolerance=dict(atol=2e-6,rtol=2e-5,reason='CUDA atomic scatter reduction order; source-repeat error measured separately'),
        optimizer_restored_names=restored,optimizer_fresh_names=fresh,
        expanded_gate_optimizer='Fresh moments for 12-row gates; original weights copied into first eight rows. One Adam counter cannot represent old and new rows separately.',
        all_parameters_covered_once=True,all_backbone_and_activity_parameters_trainable=True)
    warm.eval();real=score('baseline_fresh_AG_learned_mechanism',warm)
    warm.activity.enabled=False;off=score('baseline_fresh_AG_activity_disabled',warm);warm.activity.enabled=True
    warm.activity.shuffled=True;score('baseline_fresh_AG_checkpoint_target_shuffle',warm);warm.activity.shuffled=False
    rms={s:float((real[s]['prediction']-off[s]['prediction']).square().mean().sqrt()) for s in j.x.SPLITS}
    result['preservation'].update(mechanism_prediction_RMS=rms,FIT_effect_RMS_ratio_to_source=rms['fit']/source_rms,
                                  mechanism_relative_FIT_reference_RMS=rms['fit']/float(warm.shared_decoder.response_rms))
    # A separate old-route-off diagnostic keeps the learned activity intact.
    warm.core.active[8:]=[False]*4
    score('baseline_old_AG_off_learned_mechanism',warm)
    warm.activity.enabled=False;inherited=warm.shared_decoder.forward
    warm.shared_decoder.forward=lambda coeff,activity:2*coeff@ctx['decoder'].T
    replay=score('historical_baseline_replay',warm)
    result['baseline_prediction_max_abs_error']={}
    for s in ('tune','hold'):
        archive=np.load(a.baseline.parent/(s+'.npz'),allow_pickle=False)
        np.testing.assert_array_equal(archive['perts'],ctx['perts'][s])
        error=float((replay[s]['prediction']-torch.as_tensor(archive['gene_delta'],device='cuda')).abs().max())
        assert error<5e-6;result['baseline_prediction_max_abs_error'][s]=error
    warm.shared_decoder.forward=inherited;warm.activity.enabled=True;warm.core.active[8:]=[True]*4
    path=a.out/'baseline_learned_mechanism_fresh_AG.pt'
    torch.save(dict(state_dict=j.stage.cpu(warm.state_dict()),optimizer=j.stage.cpu(opt.state_dict()),config=cfg,
        graph_sha256=training['graph_sha256'],activity_enabled=True,activity_shuffled=False,
        decoder_mode='signed_activity_unit_directions',warmstart=result['preservation'],
        baseline_sha256=result['baseline_sha256'],mechanism_source_sha256=result['source_checkpoint_sha256']),path)
    warm.load_state_dict(torch.load(path,map_location='cuda',weights_only=True)['state_dict'],strict=True)
    replay_scores,_=evaluate(warm,ctx,keys,shift,truth,monitor,offsets)
    assert max(abs(replay_scores[k]-result['scores']['baseline_fresh_AG_learned_mechanism'][k]) for k in replay_scores)<3e-7
    assert mechanism_hash(warm)==learned_hash
    result.update(status='complete',checkpoint_sha256=sha(path),checkpoint_replay_verified=True,
                  seconds=time.perf_counter()-start,peak_cuda_bytes=torch.cuda.max_memory_allocated(),training_updates=0)
    write();print('PRESERVED_MECHANISM_RESULT '+json.dumps(result),flush=True)


if __name__=='__main__':main()
