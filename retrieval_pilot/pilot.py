"""Use the archived constructor, priors and production inference exactly as saved."""
from pathlib import Path
import time,sys,math,os,json,numpy as np,torch
from fit import optimizer,allowlist
from plan import P,schedule
from unittest.mock import patch

def dump(name,**values):
    path=Path('output')/(name+'.npz')
    with path.with_suffix('.part').open('wb') as f:np.savez(f,**values)
    path.with_suffix('.part').replace(path)
    print(time.ctime(),'saved',name,flush=True)

def ess(w):return w.square().sum(1).reciprocal()

def match(w,ref):
    logits=w.double().log()
    assert torch.isfinite(logits).all()
    goal=ess(ref.double())
    lo=torch.zeros_like(goal) + .01
    hi=torch.zeros_like(goal) + 32.
    for _ in range(36):
        power=(lo+hi)*.5
        v=(logits*power[:,None]).softmax(1)
        weak=ess(v)>goal
        lo=torch.where(weak,power,lo);hi=torch.where(weak,hi,power)
    assert torch.equal(v.argmax(1),w.argmax(1))
    assert (ess(v)-goal).abs().max()<1e-4
    return v.float(),1/power

@torch.no_grad()
def test_temp(model,env,data,direct,inf,recover):
    bank=env.context['residual_bank']
    memory=env.context['memory']
    basis=model.activity.gene_basis()
    arrays={k:np.load('archives/'+k+'.npz',allow_pickle=False) for k in P['arms']}
    for a,b in [('G180','W180'),('J','Q'),('G','R'),('D','M')]:
        result={}
        for sp in ('tune','hold'):
            for name in (a,b):
                assert np.array_equal(arrays[name][sp+'_names'],data.perturbations[sp])
            w,ref=[torch.as_tensor(arrays[name][sp+'_weights'],device='cuda') for name in (a,b)]
            def restore(weights):
                outputs=[]
                for rows in torch.arange(len(weights),device='cuda').split(128):
                    u=weights[rows]
                    base=inf.program_predict(model,u@memory,rows+env.offsets[sp],basis)+env.shifts[sp][rows]
                    adj=u*direct[None]
                    outputs.append(recover(base,adj/adj.sum(1,keepdim=True),bank))
                return torch.cat(outputs)
            if a=='G180':
                for v,k in [(w,a),(ref,b)]:
                    err=np.max(np.abs(restore(v).cpu().numpy()-arrays[k][sp]))
                    print('replay',sp,k,err)
                    assert err<=1e-5
            wt,temp=match(w,ref)
            result[sp+'_names']=arrays[a][sp+'_names']
            result[sp+'_temp']=temp.cpu().numpy()
            result[sp+'_ess']=ess(wt).cpu().numpy()
            result[sp]=restore(wt).cpu().numpy()
            grid=[.70,.80,.85,.90,.95,1.,1.05,1.10,1.20]
            result['grid']=np.asarray(grid)
            result[sp+'_grid']=torch.stack([restore((w.double().log()/f).softmax(1).float()) if f!=1 else restore(w) for f in grid]).cpu().numpy()
            assert np.max(np.abs(result[sp+'_grid'][5]-arrays[a][sp]))<1e-5
        dump('temp_'+a,**result)

@torch.enable_grad()
def train(label,model,env,t,inf,raw_fit,batches,seed):
    # The same 128 anchors and 341 graph masks as the fixed experiment.
    arm={'RG':'G180','RW':'Q','RJ':'J','RGK':'G180'}[label]
    groups,names=allowlist(model,arm)
    if label=='RGK':
        model.matrix.requires_grad_(True)
        groups['G'].append(model.matrix)
        names.append('matrix')
    params=[p for block in groups.values() for p in block]
    opt=optimizer(groups)
    model.core.checkpoint_graph=False
    eps=env.episodes
    anchors,hidden=batches
    idx,prob=t
    assert not (idx==torch.arange(len(idx),device=idx.device)[:,None]).any()
    static=None if groups['W'] else raw_fit.features(model,env,'fit').detach()
    stats=[]
    # Evidence encoders are frozen in all arms.
    with torch.no_grad():evidence=model.core.all_evidence()
    with patch.object(model.core,'_objective_evidence',evidence,create=True):
        for step,(rows,mask) in enumerate(zip(anchors,hidden),1):
            opt.zero_grad(set_to_none=True)
            f=static if static is not None else raw_fit.features(model,env,'fit')
            graph=inf.prepare(eps,eps.roots['fit'][rows],mask)
            q=model.query(f[rows],graph)
            # Production's 0.975 multiplier and asymmetric key projection. All
            # 1702 other FIT keys are candidates, as in the original teacher.
            _,weights=model.retrieve(q,f[rows],f,env.keys,env.context['memory'],rows)
            if step==1:
                assert mask[rows].all() and not weights.gather(1,rows[:,None]).any()
                torch.testing.assert_close(weights.sum(1),torch.ones_like(weights[:,0]))
            loss=-(prob[rows]*weights.gather(1,idx[rows]).log()).sum(1).mean()
            loss.backward()
            gn=torch.nn.utils.clip_grad_norm_(params,5.,error_if_nonfinite=True)
            opt.step()
            stats.append(torch.stack([loss.detach(),gn,ess(weights.detach()).mean()]))
            if step in (1,30,90,180):print(time.ctime(),label,step,stats[-1].tolist(),flush=True)
    trace=torch.stack(stats)
    assert torch.isfinite(trace).all() and (trace[:,1]>0).all()
    return names,trace.cpu().numpy()

@torch.no_grad()
def run_all(model,env,t,inf,raw_fit,ck,new,old,seed,seed_all,predict,direct,data,recover):
    args=sys.argv[1:] or ['temp','RG','RW','RJ','RGK']
    sched=list(schedule(1703,seed))
    anchors=torch.tensor([a for a,h in sched],device='cuda')
    hidden=torch.zeros((180,1703),device='cuda',dtype=torch.bool)
    hidden.scatter_(1,torch.tensor([h for a,h in sched],device='cuda'),True)
    assert hidden.gather(1,anchors).all()
    for label in args:
        if label=='temp':
            test_temp(model,env,data,direct,inf,recover)
            continue
        seed_all(seed)
        model.load_state_dict(ck['model'],strict=True)
        initial=new if label in ('RG','RGK') else old
        model.step_weight.copy_(initial)
        orig=model.log_temperature.clone()
        model.log_temperature.add_(math.log(inf.TEMPERATURE_MULTIPLIER))
        names,trace=train(label,model,env,t,inf,raw_fit,(anchors,hidden),seed)
        model.log_temperature.copy_(orig)
        model.requires_grad_(False).eval()
        changed={n for n,w in model.state_dict().items() if not torch.equal(w,initial if n=='step_weight' else ck['model'][n])}
        assert changed and changed<=set(names) and ('step_weight' in changed)==(label in ('RW','RJ'))
        if label!='RW':
            assert all(any(k.startswith(f'core.layers.{i}.messages.') for k in changed) for i in [0,1])
        if label=='RGK':assert 'matrix' in changed
        pred=predict()
        torch.save({k:model.state_dict()[k].cpu() for k in names},'output/'+label+'.pt')
        dump(label,trace=trace,**pred)
if __name__=='__main__':
    code=Path('code/worker.py').read_text().split('  model.step_weight.copy_(new)\n  gates=')[0]
    assert code.endswith('(key,sp,step)\n')
    code+='  print("replays matched",time.ctime())\n  run_all(model,env,t,inf,raw_fit,ck,new,old,seed,seed_all,predict,direct,data,recover)\n'
    exec(compile(code,'archived_loader','exec'),globals())
    run('both_123464',[],Path('base').resolve())
