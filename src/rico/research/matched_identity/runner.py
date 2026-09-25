"""Identity-only experiment. Exact incumbent optimizer, KL and retrieval grid."""
import argparse, gc, os, time, shutil
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .encoder import Arm, ARMS, IdentityEncoder
from .inputs import SEEDS, FREEZE, DATA_SHA, restore, load
from rico.domain.hopfield.model import HopfieldEncoder, configure_reproducible_torch
from rico.domain.asymmetric_hopfield import views, TOPKS, REGIMES
from rico.domain.asymmetric_calibrated import calibrated_weights
from rico.research.architecture_sweep.io import write, read, sha, publish, log

def corr(a,b):
    a=a-a.mean(1,keepdim=True);b=b-b.mean(1,keepdim=True)
    return (a*b).sum(1)/(a.norm(dim=1)*b.norm(dim=1)).clamp_min(1e-8)

def corr64(a,b):
    a=np.asarray(a,np.float64);b=np.asarray(b,np.float64)
    a=a-a.mean(1,keepdims=True);b=b-b.mean(1,keepdims=True)
    return (a*b).sum(1)/np.maximum(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1),1e-12)

class Model(nn.Module):
    def __init__(self,arm,p):
        super().__init__()
        # Construct the unchanged Hopfield FIRST to preserve canonical initialization.
        self.hop=HopfieldEncoder(192,384,128)
        self.identity=IdentityEncoder(arm,[x.shape[1] for x in p['blocks']],len(p['ids']),len(p['relation_graphs']),p['union'][2].shape[1])
    def similarity(self,p,split):
        z=self.identity(p);fit=z[p['rows']['fit']]
        key=views(fit,p['fit_response']);query=views(z[p['rows'][split]])
        if split=='fit':return self.hop(query)@self.hop(key).T
        return self.hop(query)@self.hop(key).T

    def prediction(self,p,split,policy):
        return calibrated_weights(self.similarity(p,split),policy)@p['fit_values']+p[split+'_shift']

def target_distribution(p):
    torch.backends.cuda.matmul.allow_tf32=False;torch.set_float32_matmul_precision('highest')
    c=p['fit_coefficient'];x=F.normalize(c-c.mean(1,keepdim=True),dim=1)
    u=x@x.T;u.fill_diagonal_(-1e9);top=torch.topk(u,k=len(x)-1,dim=1)
    target=torch.zeros_like(u).scatter(1,top.indices,F.softmax(top.values/.043,dim=1))
    assert torch.count_nonzero(target.diag())==0
    return target.detach()

def train_one(root,p,target,arm,seed):
    folder=root/'results'/arm.name/str(seed);folder.mkdir(parents=True,exist_ok=True)
    if (folder/'fit.json').exists():return read(folder/'fit.json')
    configure_reproducible_torch(seed,torch.device('cuda'),fast_cuda=True)
    model=Model(arm,p).cuda();optim=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=1e-3,fused=True)
    best=None;state=None;history=[];start=time.monotonic()
    for epoch in range(1,181):
        model.train();optim.zero_grad(set_to_none=True)
        z=model.identity(p);fit=z[p['rows']['fit']]
        ke=model.hop(views(fit,p['fit_response']));qe=model.hop(views(fit))
        logits=qe@ke.T/.041;logits.fill_diagonal_(-1e9)
        loss=F.kl_div(F.log_softmax(logits,dim=1),target,reduction='batchmean')
        loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
        if not torch.isfinite(loss) or not torch.isfinite(norm):raise ValueError('Nonfinite training')
        optim.step()
        if epoch==1 or epoch%10==0:
            model.eval()
            with torch.no_grad():
                sim=model.similarity(p,'tune');choices=[]
                for k in TOPKS:
                    for regime in REGIMES:
                        policy={'epoch':epoch,'topk':k,'regime':regime[0]}
                        score=float(corr(calibrated_weights(sim,policy)@p['fit_values']+p['tune_shift'],p['tune_truth']).mean().cpu())
                        choices.append({**policy,'tune_pd':score})
            found=max(choices,key=lambda x:x['tune_pd'])
            history.append({'epoch':epoch,'KL':float(loss.detach().cpu()),'best':found})
            if best is None or found['tune_pd']>best['tune_pd']:
                best=found;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            if epoch%60==0:log('MATCHED_LEARNING',{'arm':arm.name,'seed':seed,**history[-1]})
    parity=None
    if arm.name=='baseline':
        old=torch.load(root/'incumbent/checkpoints/response_x0.25'/f'{seed}.pt',map_location='cpu',weights_only=True)
        difference=max(float((state['hop.'+k]-v).abs().max()) for k,v in old['state_dict'].items())
        if difference!=0 or best!=old['policy']:raise ValueError(f'Incumbent training parity failed: {seed}, {difference}, {best}, {old["policy"]}')
        parity={'weights_exact':True,'policy_exact':True}
    model.load_state_dict(state);model.eval()
    torch.save({'state_dict':state,'arm':arm.record(),'policy':best,'seed':seed},folder/'checkpoint.pt')
    with torch.no_grad():
        predictions={s:model.prediction(p,s,best).cpu().numpy() for s in ('tune','hold')}
        identity=model.identity(p)[torch.cat([p['rows'][s] for s in ('fit','tune','hold')])].cpu().numpy()
    if arm.name=='baseline':
        with np.load(root/'incumbent'/f'predictions_{seed}.npz') as old:
            for split in predictions:np.testing.assert_array_equal(predictions[split],old[split])
    np.savez_compressed(folder/'predictions.npz',**predictions)
    np.savez_compressed(folder/'identity.npz',identity=identity)
    write(folder/'history.json',history)
    write(folder/'freeze.json',{'checkpoint_sha256':sha(folder/'checkpoint.pt'),'predictions_sha256':sha(folder/'predictions.npz'),'HOLD_truth_read':False})
    row={'arm':arm.name,'seed':seed,'policy':best,'tune_pd':best['tune_pd'],'parity':parity,
         'parameters':sum(x.numel() for x in model.parameters()),'seconds':time.monotonic()-start,
         'data_sha256':DATA_SHA,'single_model':True,'no_ensemble':True}
    write(folder/'fit.json',row);log('MATCHED_FIT',row)
    del model,optim,z,fit,ke,qe,loss,predictions,state;gc.collect();torch.cuda.empty_cache()
    return row

def run(root):
    restore(root);p=load(root);target=target_distribution(p)
    out=root/'results';out.mkdir(exist_ok=True)
    spec={'arms':[a.record() for a in ARMS],'seeds':list(SEEDS),'fits':len(ARMS)*3,
        'optimizer':'AdamW fused lr=0.0002 weight_decay=0.001; 180 full-batch updates; clip=5',
        'supervision':'unchanged coefficient-neighborhood KL; train tau=.041; target tau=.043',
        'retrieval_grid':{'topk':list(TOPKS),'regimes':list(REGIMES),'evaluation_every':10},
        'response_block_scale':.2,'family_adapter_scale':1.4,'gene_shift_unchanged':True,
        'clean_priors_unchanged':True,'incumbent_freeze_sha256':FREEZE,'prepared_sha256':DATA_SHA,
        'alphagenome':'off in this corrective stage; whole-context source audit separate',
        'graph':'20 strongest incoming edges per relation; duplicate union edges retain multi-hot provenance',
        'shortcuts':'two seeded undirected permutation cycles, four computational neighbor edges per node',
        'node_tables':'known-graph transductive parameters; FIT response supervision only',
        'selection':'mean TUNE over three seeds; HOLD after all checkpoint/selection freezes',
        'commit':os.environ.get('GITHUB_SHA'),'run_id':os.environ.get('GITHUB_RUN_ID')}
    write(out/'spec.json',spec);code=out/'code';code.mkdir(exist_ok=True)
    for path in Path(__file__).parent.glob('*.py'):shutil.copy2(path,code/path.name)
    rows=[]
    for arm in ARMS:
        for seed in SEEDS:
            rows.append(train_one(root,p,target,arm,seed));write(out/'progress.json',rows)
    ranking=sorted([{'arm':a.name,'mean_tune_pd':float(np.mean([r['tune_pd'] for r in rows if r['arm']==a.name]))} for a in ARMS],key=lambda x:x['mean_tune_pd'],reverse=True)
    write(out/'selection_frozen.json',{'ranking':ranking,'HOLD_truth_read':False,'canonical_seed':123457})
    scoring=read(root/'data/scoring_source.json')
    with np.load(scoring['scoring_path'],allow_pickle=False) as z:truth=z['global_delta_hold'].copy()
    scored=[]
    for r in rows:
        folder=out/r['arm']/str(r['seed'])
        with np.load(folder/'predictions.npz') as z:
            hold=corr64(z['hold'],truth);tune=corr64(z['tune'],p['tune_truth'].cpu().numpy())
        np.savez_compressed(folder/'scores.npz',hold=hold,tune=tune)
        scored.append({**r,'hold_pd':float(hold.mean()),'tune_pd':float(tune.mean())})
    aggregate=[]
    for rank in ranking:
        sub=[r for r in scored if r['arm']==rank['arm']]
        aggregate.append({**rank,'canonical_hold_pd':sub[0]['hold_pd'],'mean_hold_pd':float(np.mean([x['hold_pd'] for x in sub])),'per_seed_hold':[x['hold_pd'] for x in sub]})
    summary={'run_id':os.environ.get('GITHUB_RUN_ID'),'fits':len(scored),'selected':aggregate[0],'aggregate':aggregate,'records':scored,'incumbent_modified':False,'no_ensemble':True}
    write(out/'summary.json',summary)
    lines=['# Incumbent-matched identity comparison','','| Identity | Mean TUNE | Canonical HOLD | Mean HOLD |','|---|---:|---:|---:|']
    lines.extend(f"| {r['arm']} | {r['mean_tune_pd']:.9f} | {r['canonical_hold_pd']:.9f} | {r['mean_hold_pd']:.9f} |" for r in aggregate)
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    log('MATCHED_SCORED',summary)

def verify(root):
    p=load(root);out=root/'results';summary=read(out/'summary.json');checked=[]
    for arm in ARMS:
        for seed in SEEDS:
            folder=out/arm.name/str(seed);frozen=read(folder/'freeze.json')
            assert sha(folder/'checkpoint.pt')==frozen['checkpoint_sha256']
            assert sha(folder/'predictions.npz')==frozen['predictions_sha256']
            configure_reproducible_torch(seed,torch.device('cuda'),fast_cuda=True)
            model=Model(arm,p).cuda();cp=torch.load(folder/'checkpoint.pt',map_location='cpu',weights_only=True)
            model.load_state_dict(cp['state_dict']);model.eval();errors={}
            with np.load(folder/'predictions.npz') as z,torch.no_grad():
                for split in ('tune','hold'):
                    actual=model.prediction(p,split,cp['policy']).cpu().numpy()
                    if arm.name=='baseline':np.testing.assert_array_equal(actual,z[split])
                    else:np.testing.assert_allclose(actual,z[split],atol=2e-6,rtol=2e-5)
                    errors[split]=float(np.max(np.abs(actual-z[split])))
            checked.append({'arm':arm.name,'seed':seed,'errors':errors})
            del model,cp;gc.collect();torch.cuda.empty_cache()
    write(out/'verified.json',{'fresh_process':True,'predictions_replayed':len(checked)*2,'summary_sha256':sha(out/'summary.json'),'records':checked,'incumbent_unchanged':True})
    ref=publish(out,'experiments/hopfield_matched_txpert/'+str(summary['run_id']))
    log('MATCHED_VERIFIED_PINNED',{'fits':len(checked),'snapshot':ref['snapshot']})

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=('run','verify'));ap.add_argument('--root',type=Path,required=True)
    args=ap.parse_args();{'run':run,'verify':verify}[args.phase](args.root)
