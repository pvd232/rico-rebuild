"""Eight-pass frozen-initial-basis control; replay the common four-pass prefix."""
import argparse,hashlib,json,os,signal,time
from pathlib import Path
import numpy as np
import torch
import run_full_basis_sweep as d
from resume_full_basis_sweep import scalar_dumps

class Probe(d.Runner):
    def run(self):
        f=d.f;parent=self.out;out=parent/'frozen_initial_basis_probe_v1';out.mkdir(exist_ok=True)
        method=hashlib.sha256((self.method+f.sha(Path(__file__))).encode()).hexdigest()
        assert not (out/'seal.json').exists(),'Completed probe already exists'
        ref=parent/'B128_S32';reference=json.loads((ref/'training.json').read_text())
        state,teacher,topt,pool=self.initial_dependencies(128)
        env=self.builder.environment(state);model,cfg,opt,gain,initial=self.construct(env,128,32)
        assert initial==reference['initial'],'Initialization receipt differs'
        if pool is None:
            _,pool=self.builder.materialize(state['basis'],state['encoder'],previous=state)
            pool=self.pool_for_state(state,pool)
        origin=d.digest(model.shared_decoder.basis);family=d.digest(state['family']);control=d.digest(state['control_family'])
        history=[];best=-float('inf')
        f.fresh.write(out/'method_receipt.json',dict(method_hash=method,parent_method_hash=self.method,seed=self.seed,
            K=128,rank=32,passes=8,source_revision=os.environ['GITHUB_SHA'],initial_basis_sha256=origin,
            initial_receipt_matches=True,HOLD_outcome_access=False,
            intervention='Keep initial response basis fixed; train all other components with original schedule.'))
        for epoch in range(1,9):
            d.stage('frozen_initial_pass',epoch=epoch);tick=time.monotonic()
            # Original passes1-4 already suppress basis gradients before optimizer/retraction.
            # Preserve that exact arithmetic path, then explicitly disable basis gradients.
            if epoch==5:model.shared_decoder.basis.requires_grad_(False)
            row=self.one_pass(model,cfg,opt,gain,env,epoch)
            assert d.digest(model.shared_decoder.basis)==origin
            self.builder.train_teacher(state,pool,teacher,topt,25+epoch-1,1,self.seed)
            env=self.builder.environment(state)
            scores,arrays,_=f.evaluate(model,self.dynamic(model,env),self.monitor(env),full=epoch%4==0)
            assert d.digest(state['family'])==family and d.digest(state['control_family'])==control
            old=reference['history'][epoch-1]
            assert row['stream_sha256']==old['stream_sha256']
            replay=None
            if epoch<=4:
                replay=abs(scores['tune_PD']-old['scores']['tune_PD']);assert replay<3e-7
                for field,value in [('basis_sha256',origin),('family_sha256',family),('control_family_sha256',control),('keys_sha256',d.digest(state['keys']))]:assert old[field]==value,field
                np.testing.assert_allclose(arrays['tune_prediction'],np.load(ref/f'epoch{epoch}.npz')['tune_prediction'],atol=1e-6,rtol=0)
            row.update(epoch=epoch,scores=scores,pass_seconds=time.monotonic()-tick,prefix_replay_error=replay,
                basis_sha256=origin,family_sha256=family,control_family_sha256=control,keys_sha256=d.digest(state['keys']))
            history.append(row);np.savez_compressed(out/f'epoch{epoch}.npz',**arrays)
            saved=dict(method_hash=method,model=model.state_dict(),dependency=state,config=cfg,epoch=epoch,
                optimizer=opt.state_dict(),gain_optimizer=gain.state_dict(),teacher=teacher.state_dict(),teacher_optimizer=topt.state_dict())
            if scores['tune_PD']>best:best=scores['tune_PD'];f.save_pt(out/'best.pt',saved)
            if epoch in (5,8):f.save_pt(out/f'pass{epoch}.pt',saved)
            f.fresh.write(out/'training.json',dict(history=history,method_hash=method,HOLD_outcome_access=False))
            print('FROZEN_INITIAL_EPOCH',json.dumps(row),flush=True)
        d.stage('seal_frozen_initial');pred={};endpoints={}
        for label,path in [('selected',out/'best.pt'),('pass5',out/'pass5.pt'),('pass8',out/'pass8.pt')]:
            saved=d.load(path);model.load_state_dict(saved['model']);current=self.dynamic(model,self.builder.environment(saved['dependency']))
            for split in ('tune','hold'):pred[label+'_'+split]=d.predict_split(model,current,split).cpu().numpy()
            np.testing.assert_allclose(pred[label+'_tune'],np.load(out/f"epoch{saved['epoch']}.npz")['tune_prediction'],atol=1e-6,rtol=0)
            endpoints[label]=dict(epoch=saved['epoch'],TUNE=history[saved['epoch']-1]['scores']['tune_PD'],checkpoint_sha256=f.sha(path))
        np.savez_compressed(out/'predictions.npz',**pred,hold_perts=np.asarray(env[2]['perts']['hold']).astype(str))
        f.fresh.write(out/'seal.json',dict(method_hash=method,endpoints=endpoints,prediction_sha256=f.sha(out/'predictions.npz'),
            initial_basis_unchanged=True,matched_first_four_passes=True,HOLD_outcome_access=False))
        signal.alarm(0)

if __name__=='__main__':
    json.dumps=scalar_dumps
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();Probe(a).run()
