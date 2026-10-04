"""Matched shared-K64 frozen/learned basis screen using the original update loop."""
import argparse
import copy
import gc
import hashlib
import json
import os
from pathlib import Path
import time
from run_final_ablations_resident import emit,supervise,EXPECTED_CODE_HASH

CONFIG=Path('configs/learned_shared_basis_screen_20261001.json')


def worker(a):
    emit('STAGE',phase='environment')
    import numpy as np
    import torch
    from unittest.mock import patch
    import run_final_ablations as f
    from rico.domain.archive.shared_mechanism_decoder import SignedActivitySharedDecoder
    from rico.domain.archive.shared_process_programs import ProgramSharedDecoder
    from rico.domain.archive.shared_response_basis import AdaptiveProgramDecoder, SharedBasisPrograms, fixed_target_varpro
    from evaluate_final_pass8_hold import predict_split
    start=time.perf_counter();cfg0=json.loads(CONFIG.read_text())
    assert cfg0['rank']==cfg0['program_rank']==64 and cfg0['seed']==a.seed and a.through==8
    assert f.code_hash()==EXPECTED_CODE_HASH==cfg0['base_scientific_hash']
    root=a.out/'rank64_basis_tests/learned_k64'
    root.mkdir(parents=True,exist_ok=True)
    source_paths=[CONFIG,Path(__file__),Path('src/rico/domain/archive/shared_response_basis.py')]
    method_hash=hashlib.sha256(''.join(f.sha(p) for p in source_paths).encode()).hexdigest()
    receipt=root/'method_receipt.json'
    if receipt.exists():assert json.loads(receipt.read_text())['method_hash']==method_hash
    f.fresh.write(receipt,dict(method_hash=method_hash,config=cfg0,base_scientific_hash=f.code_hash(),
        source_revision=os.environ['GITHUB_SHA'],run_id=os.environ['GITHUB_RUN_ID']))
    env=f.load_environment();ctx,fit,ep,keys=env[2:6]
    idx=torch.randperm(len(keys),device='cuda',generator=torch.Generator(device='cuda').manual_seed(142161))[:128]
    monitor=(idx,f.prepare(ep,ep.roots['fit'][idx]))
    a.folder=root/f's{a.seed}';a.folder.mkdir(exist_ok=True)
    reference=a.out/f's{a.seed}'
    for name in ('common.pt','assets.pt','manifest.json'):
        link=a.folder/name
        if not link.exists():link.symlink_to(reference/name)
        assert f.sha(link)==f.sha(reference/name)
    common=torch.load(a.folder/'common.pt',map_location='cpu',weights_only=True)
    assets=torch.load(a.folder/'assets.pt',map_location='cuda',weights_only=True)
    assert common['training_updates']==0 and common['seed']==a.seed

    def stage(phase,**extra):
        if time.time()+90>=a.deadline:raise SystemExit(124)
        emit('STAGE',phase=phase,**extra)

    stage('basis_and_fixed_targets')
    y=fit['matched'].detach().float()
    assert y.shape==(1703,5000) and torch.isfinite(y).all()
    initial_basis=f.response_basis(y,64).flip(1).contiguous()
    with torch.no_grad():
        q,r=torch.linalg.qr(initial_basis,mode='reduced')
        initial_basis=q*torch.where(torch.diagonal(r)<0,-1.,1.)[None]
    normalized=y-y.mean(0,keepdim=True)
    normalized=(normalized/normalized.square().mean().sqrt().clamp_min(1e-8)).detach()
    mse_scale=(fit['memory'].square().mean()/y.square().mean().clamp_min(1e-12)).detach()
    initial_memory=y@initial_basis
    fixed_ctx=dict(ctx,memory=initial_memory,decoder=initial_basis)
    specs=[dict(id=name,name=name,program_enabled=True,rank=64,depth=0,assignments='real',
                basis='joint_shared_response',learned_basis=name.endswith('learned'),K=64)
           for name in cfg0['arms']]
    plan=dict(arms=specs)
    original_objective,original_evaluate=f.objective,f.evaluate

    def construct(_env,_monitor,seed,_common,_assets,spec):
        model,cfg,initial=f.initialize(env,monitor,seed,common)
        base=model.activity
        with torch.no_grad(),torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(771199+seed-123460);torch.cuda.manual_seed(771199+seed-123460)
            coefficient,_=f.coefficient_query(model,fixed_ctx,ep,keys,monitor[0])
            signed=SignedActivitySharedDecoder(initial_basis,len(base.outputs),64)
            signed.calibrate(coefficient,base(monitor[0]))
            expanded=ProgramSharedDecoder.expand(signed)
            expanded.activity_gain.zero_()
            head=AdaptiveProgramDecoder.from_decoder(expanded,spec['learned_basis'])
            model.shared_decoder=head
            model.activity=SharedBasisPrograms(base,env[1],spec,assets,model.core,head)
        cfg=dict(cfg,reconstruction_frame='decoded_gene')
        assert cfg['coef_corr']==0 and cfg['mse']==.1 and cfg['gene_corr']==.2 and cfg['alignment']==1
        initial.update(shared_basis_sha256=f.digest(initial_basis),method_hash=method_hash)
        return model,cfg,initial

    def dynamic_env(model):
        d=model.shared_decoder.basis
        memory=model.shared_decoder.donor_values(y)
        current_fit=dict(fit,memory=memory,decoder=d,mean=torch.zeros(64,device='cuda'),
            std=torch.ones(64,device='cuda'),gene_reconstruction=normalized,gene_mse_scale=mse_scale)
        value=list(env);value[2]=dict(ctx,memory=memory,decoder=d);value[3]=current_fit
        return tuple(value)

    def gene_prediction_terms(pred,current_fit,rows,cfg):
        weight=f.j.r.weights_for(current_fit,cfg,rows) if cfg.get('reliability')=='all' else 1.
        error=(pred@current_fit['decoder'].T-current_fit['matched'][rows]).square().mean(1)
        return dict(coefficient=cfg['mse']*(weight*error*current_fit['gene_mse_scale']).mean(),
                    gene_correlation=pred.sum()*0.)

    def objective(model,_ctx,_fit,_keys,rows,prepared,hidden,cfg,shift):
        current=dynamic_env(model)
        if model.shared_decoder.learned_basis:assert current[3]['memory'].requires_grad
        assert not current[3]['matched'].requires_grad and not current[3]['gene_reconstruction'].requires_grad
        with patch.object(f.j.r,'prediction_terms',gene_prediction_terms),patch.object(f.j.r.recipe,'varpro',fixed_target_varpro):
            return original_objective(model,current[2],current[3],keys,rows,prepared,hidden,cfg,shift)

    @torch.no_grad()
    def evaluate(model,_env,_monitor,full=False,diagnostics=False):
        return original_evaluate(model,dynamic_env(model),monitor,full=full,diagnostics=diagnostics)

    initial_hashes=[]
    with patch.object(f,'construct',construct),patch.object(f,'objective',objective),patch.object(f,'evaluate',evaluate):
        for spec in specs:
            a.armdir=a.folder/spec['id'];a.armdir.mkdir(exist_ok=True)
            stage('initialize',arm=spec['id'])
            path=a.armdir/'initial.pt'
            if not path.exists():
                model,cfg,initial=construct(env,monitor,a.seed,common,assets,spec)
                p=model.activity
                with torch.no_grad():
                    x=f.all_activities(p,torch.arange(len(keys),device='cuda'))
                    u=x.T@f.ridge(x,env[7]['fit'].float()@initial_basis)
                    p.U.copy_(u/f.spectral(u).clamp_min(1e-12))
                    p.V.copy_(torch.eye(64,device='cuda'))
                    raw=(x@p.U)@p.gene_basis().T
                    rms=raw.square().mean(1).sqrt()
                    p.field_scale.copy_(rms[rms>1e-12].median().clamp_min(1e-12));p.constrain()
                    coeff,_=f.coefficient_query(model,fixed_ctx,ep,keys,monitor[0])
                    assets['monitor_coefficient']=coeff
                    ac=p(monitor[0]);head=model.shared_decoder;before=copy.deepcopy(head.state_dict())
                    head.activity_gain[13]=1;head.constrain()
                    maximum=float((head(coeff,ac)-head(coeff,torch.zeros_like(ac))).square().mean().sqrt()/head.response_rms)
                    head.load_state_dict(before)
                state=dict(state_dict=model.state_dict(),config=cfg,code_hash=f.code_hash(),spec=spec,
                    seed=a.seed,epoch=0,maximum_influence=maximum,initialization=initial,
                    common_sha256=f.sha(a.folder/'common.pt'),assets_sha256=f.sha(a.folder/'assets.pt'))
                f.save_pt(path,state)
                f.fresh.write(a.armdir/'initial.json',dict(arm=spec['id'],maximum_influence=maximum,
                    trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                    learned_basis_parameters=5000*64 if spec['learned_basis'] else 0,
                    mixing_shape=[64,64],checkpoint_sha256=f.sha(path)))
                del model,state,p,head,raw,x,u,ac,before
                gc.collect()
            saved=torch.load(path,map_location='cpu',weights_only=True)
            initial_hashes.append(f.j.state_hash(saved['state_dict'].items()))
            del saved
        assert len(set(initial_hashes))==1,'Frozen and learned arms must start with identical state'
        # Regenerate monitor coefficients also on resumed runs.
        m,_,_=construct(env,monitor,a.seed,common,assets,specs[0])
        with torch.no_grad():assets['monitor_coefficient']=f.coefficient_query(m,fixed_ctx,ep,keys,monitor[0])[0]
        del m;gc.collect()
        f.target_stage(a,plan)
        assert abs(json.loads((a.folder/'calibration_target.json').read_text())['target']-.05)<1e-10
        f.fresh.write(root/'input_receipt.json',dict(FIT_matched_sha256=f.digest(y),
            basis_initial_sha256=f.digest(initial_basis),fixed_reconstruction_sha256=f.digest(normalized),
            fixed_gene_MSE_scale=float(mse_scale),identical_initial_state_sha256=initial_hashes[0],
            common_sha256=f.sha(a.folder/'common.pt'),HOLD_outcome_access=False,
            note='Upstream teacher, graph observations, identities and control shifts remain pinned.'))
        for spec in specs:
            a.armdir=a.folder/spec['id']
            gate=a.armdir/'integration.json'
            if not gate.exists():
                stage('integration',arm=spec['id']);f.integration(a,env,monitor,common,assets,spec)
            assert json.loads(gate.read_text())['passed']
            gc.collect()
        for epoch in range(1,9):
            for spec in specs:
                a.armdir=a.folder/spec['id']
                path=a.armdir/'training.json'
                if path.exists() and json.loads(path.read_text())['epoch']>=epoch:continue
                stage('train',arm=spec['id'],through=epoch);a.through=epoch
                f.train_stage(a,env,monitor,common,assets,spec)
                hist=json.loads(path.read_text());geometry=hist['history'][-1]['decoder']
                if spec['learned_basis']:
                    assert geometry['basis_gradient_norm']>0 and geometry['basis_change_frobenius']>1e-6
                else:assert geometry['basis_change_frobenius']==0
                f.fresh.write(root/'progress.json',dict(status='training',arm=spec['id'],epoch=epoch,
                    elapsed_seconds=time.perf_counter()-start,HOLD_outcome_access=False))
                gc.collect()
        histories=[json.loads((a.folder/s['id']/'training.json').read_text()) for s in specs]
        assert all(h['epoch']==8 for h in histories)
        assert [r['stream_sha256'] for r in histories[0]['history']]==[r['stream_sha256'] for r in histories[1]['history']]
        scores=[h['history'][-1]['scores']['tune_PD'] for h in histories]
        free=json.loads((reference/'A3/training.json').read_text())['history'][-1]['scores']['tune_PD']
        gate_cfg=cfg0['gate_before_HOLD']
        gate=dict(fixed_TUNE=scores[0],learned_TUNE=scores[1],learned_minus_fixed=scores[1]-scores[0],
            reference_A3_TUNE=free,passed=scores[1]-scores[0]>=gate_cfg['minimum_TUNE_learned_minus_fixed']
            and scores[1]>=free-gate_cfg['maximum_TUNE_drop_from_reused_A3'],HOLD_outcome_access=False)
        f.fresh.write(root/'TUNE_gate.json',gate)
        seals=[]
        for spec,hist in zip(specs,histories):
            a.armdir=a.folder/spec['id'];stage('seal_predictions',arm=spec['id'])
            with torch.no_grad():
                model,_,saved=f.load_arm(a,env,monitor,common,assets,spec)
                d_env=dynamic_env(model);before=f.j.state_hash(model.state_dict().items())
                checkpoint=f.sha(a.armdir/'latest.pt')
                tune=predict_split(model,d_env,'tune').cpu().numpy()
                with np.load(a.armdir/'epoch8.npz') as prior:
                    error=float(np.max(np.abs(tune-prior['tune_prediction'])))
                    np.testing.assert_allclose(tune,prior['tune_prediction'],rtol=0,atol=1e-6)
                hold=predict_split(model,d_env,'hold').cpu().numpy()
                assert hold.shape==(272,5000) and before==f.j.state_hash(model.state_dict().items())
                assert checkpoint==f.sha(a.armdir/'latest.pt')==hist['checkpoint_sha256']
                path=a.armdir/'hold_predictions.npz'
                np.savez_compressed(path,prediction=hold,perts=np.asarray(ctx['perts']['hold']).astype(str))
                geom=model.shared_decoder.geometry()
                d=model.shared_decoder.basis;Q=assets['Q']
                geom['basis_outside_old210_span_frobenius']=float((d-Q@(Q.T@d)).norm())
            seals.append(dict(arm=spec['id'],seed=a.seed,epoch=8,checkpoint_sha256=checkpoint,
                prediction_sha256=f.sha(path),tune_PD=hist['history'][-1]['scores']['tune_PD'],
                max_tune_replay_error=error,basis_geometry=geom,
                training_seconds=sum(h['training_seconds'] for h in hist['history']),HOLD_outcome_access=False))
            del model,saved,tune,hold,d_env,d
            gc.collect()
        f.fresh.write(root/'prediction_seal.json',dict(status='complete',rows=seals,TUNE_gate=gate,
            method_hash=method_hash,source_revision=os.environ['GITHUB_SHA'],run_id=os.environ['GITHUB_RUN_ID'],
            worker_seconds=time.perf_counter()-start,environment_loads=1,HOLD_outcome_access=False))
        f.fresh.write(root/'progress.json',dict(status='all_predictions_sealed',rows=seals,TUNE_gate=gate,
            elapsed_seconds=time.perf_counter()-start,HOLD_outcome_access=False))
        emit('COMPLETE',rows=seals,TUNE_gate=gate)


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seed',type=int,default=123460);p.add_argument('--through',type=int,default=8)
    p.add_argument('--arms',default='K64_fixed,K64_learned');p.add_argument('--deadline',type=float,required=True)
    p.add_argument('--worker',action='store_true');a=p.parse_args()
    if a.worker:worker(a)
    else:
        a.worker_script=__file__
        raise SystemExit(supervise(a))


if __name__=='__main__':main()
