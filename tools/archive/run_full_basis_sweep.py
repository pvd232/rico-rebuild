"""Dependency-complete alternating response-basis training, with TUNE-only pruning."""
import argparse
import copy
import gc
import hashlib
import json
import os
from pathlib import Path
import signal
import time
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
import run_final_ablations as f
from full_basis_dependencies import DependencyBuilder,digest,x
from rico.domain.archive.shared_process_programs import ProgramSharedDecoder
from rico.domain.archive.shared_response_basis import AdaptiveProgramDecoder, SharedBasisPrograms, fixed_target_varpro
from evaluate_final_pass8_hold import predict_split

CONFIG=Path('configs/full_basis_dependency_sweep_20261001.json')
BASE_HASH='0cf66c99e5da66d881ca81b6fd1da5e70afef05254458b1ebb0c9ed4dacc5646'

def stage(name,**kw):
    signal.alarm(90)
    print('FULL_BASIS_STAGE',json.dumps(dict(stage=name,**kw)),flush=True)

def load(path):return torch.load(path,map_location='cuda',weights_only=False)

@torch.no_grad()
def initial_basis(y,k):
    d=f.response_basis(y,k).flip(1).contiguous();q,r=torch.linalg.qr(d,mode='reduced')
    return q*torch.where(torch.diagonal(r)<0,-1.,1.)[None]

class WideBasisDecoder(AdaptiveProgramDecoder):
    """Keep the 64-unit shared decoder even when K plus channels is below64."""
    def __init__(self,basis,channels,width=64,learned=False):
        super().__init__(basis,channels,width,learned)
        if self.width<64:
            self.width=64
            self.input=nn.Linear(basis.shape[1]+channels,64,bias=False,device=basis.device)
            self.output=nn.Linear(128,1,bias=False,device=basis.device)

@torch.no_grad()
def widen(head):
    if head.width==64:return head
    h=head.width;w=head.input.weight.clone();op,om=head.output.weight.chunk(2,-1)
    assert float((op+om).abs().max())<1e-6,'Only widen the linear initialization'
    g=torch.Generator(device='cuda').manual_seed(81631)
    rotation=torch.linalg.qr(torch.randn(64,64,device='cuda',generator=g))[0][:,:h]
    head.width=64;head.input=nn.Linear(w.shape[1],64,bias=False,device='cuda');head.output=nn.Linear(128,1,bias=False,device='cuda')
    head.input.weight.copy_(rotation@w)
    head.output.weight.copy_(torch.cat((op@rotation.T,om@rotation.T),1))
    return head

def bootstrap_gate(current,reference,epoch,protocol):
    delta=np.asarray(current)-np.asarray(reference)
    rng=np.random.default_rng(782191+epoch)
    boot=delta[rng.integers(0,len(delta),(protocol['bootstrap_replicates'],len(delta)))].mean(1)
    lo,hi=np.quantile(boot,[.025,.975]);mean=float(delta.mean())
    return dict(pass_number=epoch,mean_delta=mean,paired95=[float(lo),float(hi)],
        significantly_behind=mean<protocol['mean_paired_TUNE_deficit'] and hi<protocol['paired_bootstrap_upper95_below'])

class Runner:
    def __init__(self,a):
        self.a=a;self.plan=json.loads(CONFIG.read_text());self.seed=self.plan['seed'];self.started=time.monotonic()
        self.out=a.out;self.out.mkdir(parents=True,exist_ok=True)
        assert f.code_hash()==BASE_HASH
        sources=[CONFIG,Path(__file__),Path('tools/full_basis_dependencies.py'),Path('src/rico/domain/archive/shared_response_basis.py')]
        self.method=hashlib.sha256(''.join(f.sha(p) for p in sources).encode()).hexdigest()
        path=self.out/'method_receipt.json'
        if path.exists():assert json.loads(path.read_text())['method_hash']==self.method
        else:f.fresh.write(path,dict(method_hash=self.method,config=self.plan,source_revision=os.environ['GITHUB_SHA'],base_code_hash=BASE_HASH))
        stage('environment');self.original=f.load_environment()
        stage('source_operators');self.builder=DependencyBuilder(self.original,self.out,stage)
        self.idx=torch.randperm(self.builder.n,device='cuda',generator=torch.Generator(device='cuda').manual_seed(142161))[:128]
        y=self.builder.y;normalized=y-y.mean(0,keepdim=True)
        self.normalized=(normalized/normalized.square().mean().sqrt().clamp_min(1e-8)).detach()
        self.mse_scale=(self.original[3]['memory'].square().mean()/y.square().mean().clamp_min(1e-12)).detach()
        self.top_basis=None
        f.fresh.write(self.out/'source_recipe.json',dict(**self.builder.source_receipt,
            residual_receipt=json.loads((self.out/'sources/sources_complete.json').read_text()),
            fixed_gene_MSE_scale=float(self.mse_scale),HOLD_outcome_access=False))

    def monitor(self,env):return self.idx,f.prepare(env[4],env[4].roots['fit'][self.idx])

    def initial_dependencies(self,k):
        directory=self.out/'upstream'/str(k);directory.mkdir(parents=True,exist_ok=True);path=directory/'latest.pt'
        teacher,opt=self.builder.teacher(k,self.seed)
        if path.exists():
            saved=load(path);assert saved['method_hash']==self.method
            state=saved['dependency'];teacher.load_state_dict(saved['teacher']);opt.load_state_dict(saved['optimizer'])
            epoch=saved['epoch'];history=saved['history'];pool=None
        else:
            stage('initial_basis',K=k)
            if k==210:d=x.tensor(self.builder.z['decoder']);encoder=x.tensor(self.builder.z['encoder'])
            else:
                if self.top_basis is None:self.top_basis=initial_basis(self.builder.y,256)
                d=self.top_basis[:,:k].contiguous();encoder=d
            stage('initial_features',K=k);state,pool=self.builder.materialize(d,encoder)
            stage('initial_control_predictor',K=k);self.builder.control_predictions(state)
            epoch=0;history=[]
        if epoch<self.plan['teacher_initial_epochs'] and pool is None:
            stage('restore_initial_cell_pool',K=k)
            restored,pool=self.builder.materialize(state['basis'],state['encoder'],previous=state)
            # The saved family/control frame is retained exactly; pool normalization
            # regenerated in its saved projection to avoid checkpoint rotation drift.
            pool=self.pool_for_state(state,pool)
        for ep in range(epoch+1,self.plan['teacher_initial_epochs']+1):
            tick=time.monotonic();history.extend(self.builder.train_teacher(state,pool,teacher,opt,ep-1,1,self.seed))
            stage('save_initial_teacher',K=k,epoch=ep)
            f.save_pt(path,dict(method_hash=self.method,dependency=state,teacher=teacher.state_dict(),optimizer=opt.state_dict(),epoch=ep,history=history))
            print('FULL_BASIS_TEACHER',json.dumps(dict(K=k,epoch=ep,seconds=time.monotonic()-tick)),flush=True)
        return state,teacher,opt,pool

    def pool_for_state(self,state,pool):
        with torch.no_grad():
            raw=self.builder.project_cells(state['encoder']@state['response_frame']['projection'])
            pool.values=torch.nn.functional.pad((raw-state['cell_mean'])/state['cell_std'],(0,64-raw.shape[1]))
            geometry=(raw/state['cell_std']).cpu().numpy();pool.geometry=geometry;pool.farthest={}
            for i,(lo,hi) in enumerate(zip(pool.offsets[:-1],pool.offsets[1:])):
                v=geometry[lo:hi];rad=np.square(v-v.mean(0)).sum(1)
                pool.farthest[i]=np.sort(np.argsort(-rad,kind='stable')[:min(192,len(v))]+lo)
        return pool

    def construct(self,env,k,rank):
        monitor=self.monitor(env);model,cfg,receipt=f.initialize(env,monitor,self.seed)
        baseline=k==210
        spec=dict(id=f'B{k}_S{rank}',program_enabled=True,rank=rank,depth=0,assignments='real',basis='free' if baseline else 'joint_shared_response')
        with torch.no_grad(),torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(771199);torch.cuda.manual_seed(771199)
            head=ProgramSharedDecoder.expand(model.shared_decoder);head.activity_gain.zero_();head=widen(head)
            if not baseline:head=WideBasisDecoder.from_decoder(head,True)
            model.shared_decoder=head;assets={}
            program=(f.FinalPrograms(model.activity,env[1],spec,assets,model.core) if baseline else
                SharedBasisPrograms(model.activity,env[1],spec,assets,model.core,head))
            model.activity=program
            basis=f.response_basis(env[7]['fit'],rank).flip(1).contiguous() if baseline else head.basis[:,:rank]
            activity=f.all_activities(program,torch.arange(self.builder.n,device='cuda'))
            u=activity.T@f.ridge(activity,env[7]['fit'].float()@basis)
            program.U.copy_(u/f.spectral(u).clamp_min(1e-12))
            if baseline:program.V.copy_(basis)
            else:program.V.copy_(torch.eye(k,device='cuda')[:,:rank])
            rms=((activity@program.U)@program.gene_basis().T).square().mean(1).sqrt()
            program.field_scale.copy_(rms[rms>1e-12].median().clamp_min(1e-12));program.constrain()
            coefficient=f.coefficient_query(model,env[2],env[4],env[5],self.idx)[0]
            calibration=f.calibrate(model,coefficient,self.idx,.05)
        cfg=dict(cfg,reconstruction_frame='decoded_gene')
        opt,gain_opt=f.fresh.optimizers(model,cfg,'real')
        if not baseline:
            for group in opt.param_groups:group['params']=[p for p in group['params'] if p is not head.basis]
            opt.add_param_group(dict(params=[head.basis],lr=0.,weight_decay=0.,role='basis'))
        return model,cfg,opt,gain_opt,dict(initialization=receipt,calibration=calibration)

    def dynamic(self,model,env):
        d=model.shared_decoder.basis;memory=(self.builder.y@d if d.requires_grad else env[3]['memory'])
        fit=dict(env[3],memory=memory,decoder=d,gene_reconstruction=self.normalized,gene_mse_scale=self.mse_scale)
        current=list(env);current[2]=dict(env[2],memory=memory,decoder=d);current[3]=fit
        return tuple(current)

    def objective(self,model,env,rows,prepared,hidden,cfg):
        current=self.dynamic(model,env)
        def terms(pred,fit,idx,cfg):
            weight=f.j.r.weights_for(fit,cfg,idx) if cfg.get('reliability')=='all' else 1.
            error=(pred@fit['decoder'].T-fit['matched'][idx]).square().mean(1)
            return dict(coefficient=cfg['mse']*(weight*error*self.mse_scale).mean(),gene_correlation=pred.sum()*0.)
        with patch.object(f.j.r,'prediction_terms',terms),patch.object(f.j.r.recipe,'varpro',fixed_target_varpro):
            return f.objective(model,current[2],current[3],current[5],rows,prepared,hidden,cfg,current[6])

    def one_pass(self,model,cfg,opt,gain_opt,env,epoch):
        model.train();lr=.001 if epoch<=8 else .0003 if epoch<=16 else .0001
        for group in opt.param_groups:
            group['lr']=(self.plan['basis_learning_rate'] if epoch>4 else 0.) if group['role']=='basis' else lr*group.get('multiplier',1.)
        gain_opt.param_groups[0]['lr']=.05 if epoch<=8 else .015 if epoch<=16 else .005
        order=torch.randperm(self.builder.n,device='cuda',generator=torch.Generator(device='cuda').manual_seed(self.seed+29+epoch))
        hiding=torch.Generator(device='cuda').manual_seed(self.seed+7441+epoch);torch.cuda.manual_seed(343434+epoch)
        gain=model.shared_decoder.activity_gain;gain_sum=torch.zeros_like(gain);losses={};stream=hashlib.sha256();gradient=0.
        for step,rows in enumerate(order.split(128)):
            hidden=f.j.r.hide_for(env[4],rows,hiding,cfg);prepared=f.PreparedEpisodes(env[4],[(rows,hidden)])
            opt.zero_grad(set_to_none=True);gain_opt.zero_grad(set_to_none=True)
            with model.core.reuse_evidence():total,parts=self.objective(model,env,rows,prepared,hidden,cfg)
            total.backward();gain_sum.add_(gain.grad.detach(),alpha=len(rows))
            if model.shared_decoder.basis.requires_grad:
                assert model.shared_decoder.basis.grad is not None
                gradient=max(gradient,float(model.shared_decoder.basis.grad.norm()))
                if epoch<=4:model.shared_decoder.basis.grad=None
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            opt.step();f.fresh.constrain(model,'real');model.activity.constrain()
            for n,v in parts.items():losses[n]=losses.get(n,0.)+len(rows)*float(v.detach())
            stream.update(rows.cpu().numpy().tobytes());stream.update(hidden.cpu().numpy().tobytes())
        gain.grad=gain_sum/self.builder.n;torch.nn.utils.clip_grad_norm_([gain],5.,error_if_nonfinite=True)
        gain_opt.step();f.fresh.constrain(model,'real');model.activity.constrain()
        return dict(losses={n:v/self.builder.n for n,v in losses.items()},stream_sha256=stream.hexdigest(),basis_gradient_norm=gradient)

    def integration(self):
        results=[]
        for k,rank in ((32,8),(256,128)):
            stage('integration_materialize',K=k);d=initial_basis(self.builder.y,k)
            state,pool=self.builder.materialize(d,d);stage('integration_control',K=k);self.builder.control_predictions(state)
            teacher,topt=self.builder.teacher(k,self.seed)
            self.builder.train_teacher(state,pool,teacher,topt,0,1,self.seed)
            stage('integration_gradient',K=k);env=self.builder.environment(state);model,cfg,opt,gain,receipt=self.construct(env,k,rank)
            rows=self.idx[:16];hidden=f.j.r.hide_for(env[4],rows,torch.Generator(device='cuda').manual_seed(1881),cfg)
            prepared=f.PreparedEpisodes(env[4],[(rows,hidden)])
            with model.core.reuse_evidence():total,_=self.objective(model,env,rows,prepared,hidden,cfg)
            total.backward();grad=float(model.shared_decoder.basis.grad.norm())
            assert grad>0 and float(model.activity.U.grad.norm())>0 and float(model.activity.V.grad.norm())>0
            assert model.shared_decoder.width==64
            for group in opt.param_groups:
                if group['role']=='basis':group['lr']=.0001
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);opt.step();f.fresh.constrain(model,'real');model.activity.constrain()
            geometry=model.shared_decoder.geometry();assert geometry['basis_change_frobenius']>0
            stage('integration_refresh',K=k);new,pool2=self.builder.materialize(model.shared_decoder.basis.detach(),model.shared_decoder.basis.detach(),previous=state)
            assert new['basis_sha256']==digest(model.shared_decoder.basis)
            results.append(dict(K=k,rank=rank,basis_gradient_norm=grad,geometry=geometry,Family64_changed=digest(new['family'])!=digest(state['family']),decoder_width=64))
            del model,opt,gain,teacher,topt,state,pool,pool2,new,env;gc.collect()
        f.fresh.write(self.out/'training_integration.json',dict(passed=True,method_hash=self.method,rows=results))
        print('FULL_BASIS_INTEGRATION',json.dumps(results),flush=True)

    def arm(self,k,rank):
        name=f'B{k}_S{rank}';directory=self.out/name;directory.mkdir(exist_ok=True);summary=directory/'training.json'
        if summary.exists() and json.loads(summary.read_text())['status'] in ('complete','pruned','plateau'):
            print('FULL_BASIS_REUSE',name,flush=True);return
        state,teacher,topt,pool=self.initial_dependencies(k)
        env=self.builder.environment(state);stage('fresh_predictor',arm=name)
        model,cfg,opt,gain,initial=self.construct(env,k,rank);history=[];gates=[];epoch=0;best=-float('inf');plateau=0
        latest=directory/'latest.pt'
        if latest.exists():
            saved=load(latest);assert saved['method_hash']==self.method
            model.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);gain.load_state_dict(saved['gain_optimizer'])
            teacher.load_state_dict(saved['teacher']);topt.load_state_dict(saved['teacher_optimizer']);state=saved['dependency']
            history=saved['history'];gates=saved['gates'];epoch=saved['epoch'];best=saved['best'];plateau=saved['plateau'];initial=saved['initial']
            stage('restore_pool',arm=name);_,pool=self.builder.materialize(state['basis'],state['encoder'],previous=state);pool=self.pool_for_state(state,pool)
            env=self.builder.environment(state)
            replay=f.evaluate(model,self.dynamic(model,env),self.monitor(env))[0]
            assert abs(replay['tune_PD']-history[-1]['scores']['tune_PD'])<3e-7
            del saved
        elif pool is None:
            stage('restore_pool',arm=name);_,pool=self.builder.materialize(state['basis'],state['encoder'],previous=state);pool=self.pool_for_state(state,pool)
        status='running'
        for epoch in range(epoch+1,33):
            tick=time.monotonic();stage('predictor_pass',arm=name,epoch=epoch)
            row=self.one_pass(model,cfg,opt,gain,env,epoch);train_seconds=time.monotonic()-tick
            changed=k!=210 and epoch>self.plan['basis_warmup_passes']
            if changed:
                stage('refresh_features',arm=name,epoch=epoch)
                new,newpool=self.builder.materialize(model.shared_decoder.basis.detach(),model.shared_decoder.basis.detach(),previous=state)
                stage('refresh_control',arm=name,epoch=epoch);self.builder.control_predictions(new)
                state,pool=new,newpool
            self.builder.train_teacher(state,pool,teacher,topt,25+epoch-1,1,self.seed)
            stage('refresh_graph_evaluate',arm=name,epoch=epoch);env=self.builder.environment(state)
            assert state['basis_sha256']==digest(model.shared_decoder.basis)
            scores,arrays,_=f.evaluate(model,self.dynamic(model,env),self.monitor(env),full=epoch%4==0)
            row.update(epoch=epoch,scores=scores,training_seconds=train_seconds,pass_seconds=time.monotonic()-tick,
                basis_sha256=state['basis_sha256'],family_sha256=digest(state['family']),control_family_sha256=digest(state['control_family']),
                keys_sha256=digest(state['keys']),control_selected_epoch=state['control_selected_epoch'],control_tune_KL=state['control_tune_KL'],
                basis_changed=changed,teacher_epochs=25+epoch)
            history.append(row);np.savez_compressed(directory/f'epoch{epoch}.npz',**arrays)
            if k!=210 and epoch%4==0:
                reference=np.load(self.out/'B210_S64'/f'epoch{epoch}.npz')['tune_pd']
                gates.append(bootstrap_gate(arrays['tune_pd'],reference,epoch,self.plan['kill_rule']))
                if epoch>=8 and len(gates)>=2 and all(g['significantly_behind'] for g in gates[-2:]):status='pruned'
                if epoch>=12:
                    previous=max(h['scores']['tune_PD'] for h in history[:-4]);recent=max(h['scores']['tune_PD'] for h in history[-4:])
                    plateau=plateau+1 if recent-previous<.0005 else 0
                    if epoch>=16 and plateau>=2 and status=='running':status='plateau'
            if epoch==32 and status=='running':status='complete'
            is_best=scores['tune_PD']>best;best=max(best,scores['tune_PD'])
            saved=dict(method_hash=self.method,model=model.state_dict(),optimizer=opt.state_dict(),gain_optimizer=gain.state_dict(),
                teacher=teacher.state_dict(),teacher_optimizer=topt.state_dict(),dependency=state,epoch=epoch,
                history=history,gates=gates,best=best,plateau=plateau,initial=initial,config=cfg,K=k,rank=rank)
            stage('save_predictor',arm=name,epoch=epoch);f.save_pt(latest,saved)
            if is_best:f.save_pt(directory/'best.pt',saved)
            f.fresh.write(summary,dict(arm=name,K=k,rank=rank,seed=self.seed,epoch=epoch,status=status,best_TUNE=best,
                history=history,gates=gates,method_hash=self.method,initial=initial,HOLD_outcome_access=False))
            print('FULL_BASIS_EPOCH',json.dumps(dict(arm=name,epoch=epoch,status=status,scores=scores,pass_seconds=row['pass_seconds'],gate=gates[-1] if gates else None)),flush=True)
            del saved
            if status!='running':break
        stage('seal_endpoint',arm=name);saved=load(directory/'best.pt');model.load_state_dict(saved['model'])
        env=self.builder.environment(saved['dependency']);current=self.dynamic(model,env)
        tune=predict_split(model,current,'tune');hold=predict_split(model,current,'hold')
        np.testing.assert_allclose(tune.cpu().numpy(),np.load(directory/f"epoch{saved['epoch']}.npz")['tune_prediction'],rtol=0,atol=1e-6)
        path=directory/'sealed_predictions.npz';np.savez_compressed(path,tune=tune.cpu().numpy(),hold=hold.cpu().numpy(),hold_perts=np.asarray(env[2]['perts']['hold']).astype(str))
        f.fresh.write(directory/'seal.json',dict(arm=name,K=k,rank=rank,status=status,trained_epochs=epoch,
            selected_epoch=saved['epoch'],selected_TUNE=saved['history'][-1]['scores']['tune_PD'],method_hash=self.method,
            checkpoint_sha256=f.sha(directory/'best.pt'),prediction_sha256=f.sha(path),basis_sha256=digest(model.shared_decoder.basis),HOLD_outcome_access=False))
        del model,opt,gain,teacher,topt,state,pool,saved,env,current;gc.collect()

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--K',type=int,choices=(32,64,128,210,256))
    p.add_argument('--integration',action='store_true');a=p.parse_args();runner=Runner(a)
    if a.integration:runner.integration()
    else:
        gate=json.loads((a.out/'training_integration.json').read_text());assert gate['passed'] and gate['method_hash']==runner.method
        for k,rank in runner.plan['pairs']:
            if a.K is None or k==a.K:runner.arm(k,rank)
    signal.alarm(0)

if __name__=='__main__':main()
