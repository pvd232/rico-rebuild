"""Four new seeds for the frozen 128/32 recipe; canonical seed is reused."""
import argparse,gc,hashlib,json,os,signal,time
from pathlib import Path
import numpy as np
import torch
import run_full_basis_sweep as d
from resume_full_basis_sweep import scalar_dumps
CONFIG=Path('configs/frozen_basis_five_seed_20261002.json')

class Five(d.Runner):
    def run(self):
        f=d.f;protocol=json.loads(CONFIG.read_text());root=self.out/'frozen_basis_five_seed_v1';root.mkdir(exist_ok=True)
        method=hashlib.sha256((self.method+f.sha(CONFIG)+f.sha(Path(__file__))).encode()).hexdigest()
        canonical=self.out/'frozen_initial_basis_probe_v1';cs=json.loads((canonical/'seal.json').read_text())
        assert cs['method_hash']==protocol['canonical_probe_method'] and cs['endpoints']['selected']['epoch']==8
        assert f.sha(canonical/'best.pt')==cs['endpoints']['selected']['checkpoint_sha256']
        assert f.sha(canonical/'predictions.npz')==cs['prediction_sha256']
        receipt=dict(method_hash=method,parent_method_hash=self.method,protocol=protocol,source_revision=os.environ['GITHUB_SHA'],
                     canonical_seed_reused=True,canonical_seal=cs,HOLD_outcome_access=False)
        if (root/'method_receipt.json').exists():assert json.loads((root/'method_receipt.json').read_text())['method_hash']==method
        f.fresh.write(root/'method_receipt.json',receipt)
        upstream=self.out/'upstream/128/latest.pt';base=d.load(upstream)
        assert base['method_hash']==self.method and base['epoch']==25
        initial=base['dependency'];origin=d.digest(initial['basis']);assert origin==d.digest(d.load(canonical/'best.pt')['dependency']['basis'])
        d.stage('shared_fixed_cell_pool');_,pool=self.builder.materialize(initial['basis'],initial['encoder'],previous=initial)
        pool=self.pool_for_state(initial,pool);del base,initial
        for seed in protocol['seeds']:
            if seed==protocol['canonical_seed']:continue
            self.seed=seed;out=root/f's{seed}';out.mkdir(exist_ok=True)
            if (out/'seal.json').exists():
                seal=json.loads((out/'seal.json').read_text());assert seal['method_hash']==method
                assert f.sha(out/'predictions.npz')==seal['prediction_sha256'];continue
            d.stage('seed_teacher',seed=seed);state=d.load(upstream)['dependency'];teacher,topt=self.builder.teacher(128,seed)
            teacher_cache=out/'initial_teacher.pt'
            if teacher_cache.exists():
                saved=d.load(teacher_cache);assert saved['method_hash']==method
                teacher.load_state_dict(saved['teacher']);topt.load_state_dict(saved['teacher_optimizer']);state=saved['dependency'];del saved
            else:
                self.builder.train_teacher(state,pool,teacher,topt,0,25,seed)
                f.save_pt(teacher_cache,dict(method_hash=method,teacher=teacher.state_dict(),teacher_optimizer=topt.state_dict(),dependency=state))
            d.stage('seed_predictor',seed=seed);env=self.builder.environment(state);model,cfg,opt,gain,init=self.construct(env,128,32)
            initial_teacher_hash=f.j.state_hash(teacher.state_dict().items());history=[];best=-float('inf');epoch=0
            latest=out/'latest.pt'
            if latest.exists():
                saved=d.load(latest);assert saved['method_hash']==method
                model.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);gain.load_state_dict(saved['gain_optimizer'])
                teacher.load_state_dict(saved['teacher']);topt.load_state_dict(saved['teacher_optimizer']);state=saved['dependency']
                history=saved['history'];epoch=saved['epoch'];best=saved['best'];env=self.builder.environment(state);del saved
            model.shared_decoder.basis.requires_grad_(epoch<4)
            if epoch:
                replay=f.evaluate(model,self.dynamic(model,env),self.monitor(env))[0]
                assert abs(replay['tune_PD']-history[-1]['scores']['tune_PD'])<3e-7
            family=d.digest(state['family']);control=d.digest(state['control_family'])
            for epoch in range(epoch+1,protocol['passes']+1):
                d.stage('seed_pass',seed=seed,epoch=epoch);tick=time.monotonic()
                if epoch>=5:model.shared_decoder.basis.requires_grad_(False)
                row=self.one_pass(model,cfg,opt,gain,env,epoch)
                assert d.digest(model.shared_decoder.basis)==origin
                self.builder.train_teacher(state,pool,teacher,topt,25+epoch-1,1,seed)
                env=self.builder.environment(state)
                scores,arrays,_=f.evaluate(model,self.dynamic(model,env),self.monitor(env),full=epoch%4==0)
                assert np.isfinite(list(scores.values())).all()
                assert d.digest(state['family'])==family and d.digest(state['control_family'])==control
                row.update(epoch=epoch,scores=scores,pass_seconds=time.monotonic()-tick,basis_sha256=origin,
                           family_sha256=family,control_family_sha256=control,keys_sha256=d.digest(state['keys']))
                history.append(row);np.savez_compressed(out/f'epoch{epoch}.npz',**arrays)
                improved=scores['tune_PD']>best;best=max(best,scores['tune_PD'])
                saved=dict(method_hash=method,seed=seed,model=model.state_dict(),optimizer=opt.state_dict(),gain_optimizer=gain.state_dict(),
                           teacher=teacher.state_dict(),teacher_optimizer=topt.state_dict(),dependency=state,epoch=epoch,history=history,best=best,config=cfg)
                f.save_pt(latest,saved)
                if improved:f.save_pt(out/'best.pt',saved)
                f.fresh.write(out/'training.json',dict(seed=seed,method_hash=method,initial=init,initial_teacher_hash=initial_teacher_hash,
                             history=history,HOLD_outcome_access=False))
                print('FIVE_SEED_EPOCH',json.dumps(dict(seed=seed,epoch=epoch,scores=scores)),flush=True)
                del saved
            d.stage('seal_seed',seed=seed);saved=d.load(out/'best.pt');model.load_state_dict(saved['model'])
            current=self.dynamic(model,self.builder.environment(saved['dependency']))
            tune=d.predict_split(model,current,'tune').cpu().numpy();hold=d.predict_split(model,current,'hold').cpu().numpy()
            np.testing.assert_allclose(tune,np.load(out/f"epoch{saved['epoch']}.npz")['tune_prediction'],atol=1e-6,rtol=0)
            np.savez_compressed(out/'predictions.npz',tune=tune,hold=hold,hold_perts=np.asarray(env[2]['perts']['hold']).astype(str))
            seal=dict(seed=seed,method_hash=method,trained_passes=8,selected_epoch=saved['epoch'],TUNE=saved['history'][-1]['scores']['tune_PD'],
                      checkpoint_sha256=f.sha(out/'best.pt'),prediction_sha256=f.sha(out/'predictions.npz'),basis_sha256=origin,HOLD_outcome_access=False)
            f.fresh.write(out/'seal.json',seal);print('FIVE_SEED_SEAL',json.dumps(seal),flush=True)
            del model,cfg,opt,gain,teacher,topt,state,env,history,saved,current,tune,hold;gc.collect()
        signal.alarm(0)

if __name__=='__main__':
    json.dumps=scalar_dumps;p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();Five(a).run()
