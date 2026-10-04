"""Resume matched annealed/frozen basis forks without repeating their training prefix."""
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import time
import numpy as np
import torch
import run_full_basis_sweep as d
from resume_full_basis_sweep import scalar_dumps

CONFIG=Path('configs/basis_anneal_continuation_20261001.json')

def relative_change(new,old):
    return float((new-old).norm()/old.norm().clamp_min(1e-12))

@torch.no_grad()
def basis_movement(old,new):
    orth=float((new.T@new-torch.eye(new.shape[1],device=new.device)).abs().max())
    assert orth<2e-5
    if torch.equal(old,new):
        return dict(coordinate_relative_step=0.,subspace_rms_sine=0.,max_principal_angle_deg=0.,orthogonality_max=orth)
    before=torch.linalg.qr(old.double(),mode='reduced')[0]
    after=torch.linalg.qr(new.double(),mode='reduced')[0]
    cross=before.T@after
    outside=after-before@cross
    sine=torch.linalg.svdvals(outside).clamp(0,1)
    return dict(coordinate_relative_step=relative_change(new,old),
        subspace_rms_sine=float(outside.norm()/math.sqrt(new.shape[1])),
        max_principal_angle_deg=float(torch.asin(sine.max())*180/math.pi),orthogonality_max=orth)

class Continuation(d.Runner):
    def __init__(self,a):
        super().__init__(a)
        self.parent_out=self.out;self.parent_method=self.method
        self.out=self.parent_out/'anneal_continuation_v1';self.out.mkdir(exist_ok=True)
        self.protocol=json.loads(CONFIG.read_text())
        self.method=hashlib.sha256((self.parent_method+d.f.sha(CONFIG)+d.f.sha(Path(__file__))).encode()).hexdigest()
        receipt=dict(method_hash=self.method,parent_method_hash=self.parent_method,protocol=self.protocol,
            source_revision=os.environ['GITHUB_SHA'],HOLD_outcome_access=False)
        path=self.out/'method_receipt.json'
        if path.exists():assert json.loads(path.read_text())['method_hash']==self.method
        else:d.f.fresh.write(path,receipt)

    def initial_dependencies(self,k):
        destination,method=self.out,self.method
        try:
            self.out,self.method=self.parent_out,self.parent_method
            assert (self.out/'upstream'/str(k)/'latest.pt').exists()
            return super().initial_dependencies(k)
        finally:self.out,self.method=destination,method

    def basis_lr(self,epoch,mode):
        if mode=='frozen':return 0.
        fraction=(epoch-self.protocol['start_epoch']-1)/(self.protocol['end_epoch']-self.protocol['start_epoch']-1)
        lo,hi=self.protocol['basis_lr_end'],self.protocol['basis_lr_start']
        return lo+(hi-lo)*.5*(1+math.cos(math.pi*fraction))

    def measured_pass(self,model,cfg,opt,gain,env,epoch,mode):
        basis=model.shared_decoder.basis;before=basis.detach().clone();norms=[]
        def record(gradient):
            with torch.no_grad():
                cross=basis.T@gradient
                projected=gradient-basis@((cross+cross.T)*.5)
                norms.append(float(projected.norm()))
            return gradient
        hook=basis.register_hook(record) if basis.requires_grad else None
        self.plan['basis_learning_rate']=self.basis_lr(epoch,mode)
        try:row=super().one_pass(model,cfg,opt,gain,env,epoch)
        finally:
            if hook is not None:hook.remove()
        movement=basis_movement(before,basis.detach())
        if mode=='frozen':assert torch.equal(before,basis) and basis.grad is None
        else:assert norms and np.isfinite(norms).all() and movement['coordinate_relative_step']>0
        row.update(basis_lr=self.basis_lr(epoch,mode),backbone_base_lr=.0001,gain_lr=.005,
            projected_gradient_rms=float(np.sqrt(np.mean(np.square(norms)))) if norms else None,
            projected_gradient_max=max(norms) if norms else None,basis_movement=movement)
        return row

    def arm(self,k,rank,mode):
        f=d.f;base=f'B{k}_S{rank}';name=base+'_'+mode;folder=self.out/name;folder.mkdir(exist_ok=True)
        summary=folder/'training.json';seal_path=folder/'seal.json'
        if seal_path.exists():
            receipt=json.loads(seal_path.read_text());assert receipt['method_hash']==self.method
            assert f.sha(folder/'sealed_predictions.npz')==receipt['prediction_sha256']
            print('ANNEAL_REUSE',name,flush=True);return
        original=self.parent_out/base/'latest.pt';original_sha=f.sha(original)
        source=d.load(original);assert source['method_hash']==self.parent_method and source['epoch']==16
        assert (source['K'],source['rank'])==(k,rank)
        parent_best=json.loads((self.parent_out/base/'seal.json').read_text())
        assert f.sha(self.parent_out/base/'sealed_predictions.npz')==parent_best['prediction_sha256']
        # Reconstruct the known architecture, then restore every model/optimizer state.
        initial,teacher,topt,_=self.initial_dependencies(k)
        model,cfg,opt,gain,_=self.construct(self.builder.environment(initial),k,rank)
        latest=folder/'latest.pt';saved=d.load(latest) if latest.exists() else source
        if latest.exists():
            assert saved['method_hash']==self.method and saved['source_checkpoint_sha256']==original_sha
        model.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);gain.load_state_dict(saved['gain_optimizer'])
        teacher.load_state_dict(saved['teacher']);topt.load_state_dict(saved['teacher_optimizer'])
        state=saved['dependency'];cfg=saved['config'];history=list(saved['history']);epoch=saved['epoch']
        best=saved.get('best_late_score',source['history'][-1]['scores']['tune_PD'])
        best_epoch=saved.get('best_late_epoch',16)
        model.shared_decoder.basis.requires_grad_(mode=='annealed')
        d.stage('restore_continuation_pool',arm=name,epoch=epoch)
        _,pool=self.builder.materialize(state['basis'],state['encoder'],previous=state);pool=self.pool_for_state(state,pool)
        env=self.builder.environment(state)
        replay,arrays,_=f.evaluate(model,self.dynamic(model,env),self.monitor(env),full=epoch%4==0)
        assert abs(replay['tune_PD']-history[-1]['scores']['tune_PD'])<3e-7
        origin=source['dependency']['basis'].detach().clone()
        fork_check=dict(source_checkpoint_sha256=original_sha,parent_best_checkpoint_sha256=parent_best['checkpoint_sha256'],
            resume_epoch=epoch,TUNE_replay_error=abs(replay['tune_PD']-history[-1]['scores']['tune_PD']),
            source_basis_sha256=d.digest(origin),parent_method_hash=self.parent_method,mode=mode,
            model_and_both_student_optimizer_states_restored=True,teacher_and_optimizer_restored=True)
        f.fresh.write(folder/'fork_receipt.json',fork_check)
        def pack():
            return dict(method_hash=self.method,source_checkpoint_sha256=original_sha,model=model.state_dict(),
                optimizer=opt.state_dict(),gain_optimizer=gain.state_dict(),teacher=teacher.state_dict(),
                teacher_optimizer=topt.state_dict(),dependency=state,epoch=epoch,history=history,
                best_late_score=best,best_late_epoch=best_epoch,config=cfg,K=k,rank=rank,mode=mode)
        if not latest.exists():
            f.save_pt(folder/'best_late.pt',pack())
            start_path=self.out/(base+'_start16_predictions.npz')
            if not start_path.exists():
                current=self.dynamic(model,env)
                tune=d.predict_split(model,current,'tune').cpu().numpy()
                np.testing.assert_allclose(tune,arrays['tune_prediction'],atol=1e-6,rtol=0)
                hold=d.predict_split(model,current,'hold').cpu().numpy()
                np.savez_compressed(start_path,tune=tune,hold=hold,hold_perts=np.asarray(env[2]['perts']['hold']).astype(str))
                f.fresh.write(self.out/(base+'_start16_seal.json'),dict(method_hash=self.method,
                    source_checkpoint_sha256=original_sha,prediction_sha256=f.sha(start_path),TUNE=replay['tune_PD'],HOLD_outcome_access=False))
            else:assert json.loads((self.out/(base+'_start16_seal.json')).read_text())['source_checkpoint_sha256']==original_sha
        del saved,source,initial
        for epoch in range(epoch+1,self.protocol['end_epoch']+1):
            tick=time.monotonic();d.stage('continuation_pass',arm=name,epoch=epoch)
            row=self.measured_pass(model,cfg,opt,gain,env,epoch,mode);train_seconds=time.monotonic()-tick
            prior_family=state['family'];prior_control=state['control_family'];prior_keys=state['keys']
            if mode=='annealed':
                d.stage('refresh_continuation_features',arm=name,epoch=epoch)
                new,pool=self.builder.materialize(model.shared_decoder.basis.detach(),model.shared_decoder.basis.detach(),previous=state)
                d.stage('refresh_continuation_control',arm=name,epoch=epoch);self.builder.control_predictions(new);state=new
            self.builder.train_teacher(state,pool,teacher,topt,25+epoch-1,1,self.seed)
            d.stage('evaluate_continuation',arm=name,epoch=epoch);env=self.builder.environment(state)
            assert state['basis_sha256']==d.digest(model.shared_decoder.basis)
            if mode=='frozen':assert state['basis_sha256']==fork_check['source_basis_sha256']
            scores,arrays,_=f.evaluate(model,self.dynamic(model,env),self.monitor(env),full=epoch%4==0)
            assert np.isfinite(list(scores.values())).all()
            row.update(epoch=epoch,scores=scores,training_seconds=train_seconds,pass_seconds=time.monotonic()-tick,
                basis_sha256=state['basis_sha256'],family_sha256=d.digest(state['family']),
                control_family_sha256=d.digest(state['control_family']),keys_sha256=d.digest(state['keys']),
                family_relative_change=relative_change(state['family'],prior_family),
                control_family_relative_change=relative_change(state['control_family'],prior_control),
                teacher_keys_relative_change=relative_change(state['keys'],prior_keys),
                movement_from_pass16=basis_movement(origin,model.shared_decoder.basis.detach()),
                teacher_epochs=25+epoch,control_tune_KL=state['control_tune_KL'])
            history.append(row);np.savez_compressed(folder/f'epoch{epoch}.npz',**arrays)
            improved=scores['tune_PD']>best
            if improved:best=scores['tune_PD'];best_epoch=epoch
            d.stage('save_continuation',arm=name,epoch=epoch);f.save_pt(latest,pack())
            if improved:f.save_pt(folder/'best_late.pt',pack())
            f.fresh.write(summary,dict(arm=name,K=k,rank=rank,mode=mode,status='complete' if epoch==32 else 'running',
                method_hash=self.method,source_checkpoint_sha256=original_sha,epoch=epoch,best_late_TUNE=best,
                best_late_epoch=best_epoch,parent_best_TUNE=parent_best['selected_TUNE'],history=history,HOLD_outcome_access=False))
            print('ANNEAL_EPOCH',json.dumps(dict(arm=name,epoch=epoch,scores=scores,basis_lr=row['basis_lr'],
                movement=row['basis_movement'],projected_gradient_rms=row['projected_gradient_rms'],best_late_epoch=best_epoch)),flush=True)
        d.stage('seal_continuation',arm=name)
        predicted={};endpoints={}
        for endpoint,path in [('final32',latest),('late_selected',folder/'best_late.pt')]:
            snapshot=d.load(path);model.load_state_dict(snapshot['model']);current=self.dynamic(model,self.builder.environment(snapshot['dependency']))
            for split in ('tune','hold'):predicted[endpoint+'_'+split]=d.predict_split(model,current,split).cpu().numpy()
            score=float(f.j.r.row_pd(torch.as_tensor(predicted[endpoint+'_tune'],device='cuda'),env[7]['tune']).mean())
            assert abs(score-snapshot['history'][-1]['scores']['tune_PD'])<3e-7
            endpoints[endpoint]=dict(epoch=snapshot['epoch'],TUNE=score,checkpoint_sha256=f.sha(path))
            del snapshot,current
        if parent_best['selected_TUNE']>=best:
            with np.load(self.parent_out/base/'sealed_predictions.npz') as z:
                for split in ('tune','hold'):predicted['overall_selected_'+split]=z[split].copy()
            endpoints['overall_selected']=dict(epoch=parent_best['selected_epoch'],TUNE=parent_best['selected_TUNE'],checkpoint_sha256=parent_best['checkpoint_sha256'],inherited_parent_best=True)
        else:
            for split in ('tune','hold'):predicted['overall_selected_'+split]=predicted['late_selected_'+split]
            endpoints['overall_selected']=dict(**endpoints['late_selected'],inherited_parent_best=False)
        prediction_path=folder/'sealed_predictions.npz'
        np.savez_compressed(prediction_path,**predicted,hold_perts=np.asarray(env[2]['perts']['hold']).astype(str))
        assert f.sha(original)==original_sha
        receipt=dict(arm=name,K=k,rank=rank,mode=mode,method_hash=self.method,status='complete',
            source_checkpoint_sha256=original_sha,trained_through=32,additional_passes=16,endpoints=endpoints,
            prediction_sha256=f.sha(prediction_path),HOLD_outcome_access=False,source_checkpoint_unchanged=True)
        f.fresh.write(seal_path,receipt);print('ANNEAL_SEAL',json.dumps(receipt),flush=True)
        del model,opt,gain,teacher,topt,state,pool,env,history,predicted;gc.collect()

if __name__=='__main__':
    json.dumps=scalar_dumps
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--K',type=int,choices=(128,256),required=True)
    a=p.parse_args();runner=Continuation(a)
    for k,rank in runner.protocol['pairs']:
        if k==a.K:
            for mode in runner.protocol['modes']:runner.arm(k,rank,mode)
    signal.alarm(0)
