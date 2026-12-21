# RICO MIL donor study

[RICO-MIL-donor-study.zip](archives/RICO-MIL-donor-study.zip) contains the original scripts, score arrays and TUNE records. The excerpts below reproduce complete files from that archive.

SHA-256 `ff3e258c2deddeba53ca1cb708743e539dbf36b6d30aaac9935ee8118581c31f`

## trial/predict.py

```python
"""Replay Rank 8, capture its post-temperature weights and compare response readouts."""
import json,sys,hashlib,os
from pathlib import Path
import numpy as np
from build import build
seed=int(os.environ['seed'])
split=sys.argv[1]
assert split in ('tune','hold')
ref=json.loads(Path('trial/refs.json').read_text())[str(seed)]
spec=build('rank8',Path('replay')/split/str(os.getpid()))
import torch
from tune_mil import ModelConfig,load_response_data,load_tensor_input,read_manifest,seed_all,proxy_geometry
from rico.domain.mil import inference
from rico.domain.mil.model import construct_model
from rico.domain.mil.serialization import file_sha256,tensor_sha256

def gpu(p):
    return torch.load(p,weights_only=True,map_location='cuda')
def unit(x):
    z=x.double()-x.double().mean(1,keepdim=True)
    return torch.nn.functional.normalize(z,dim=1)
def corr(x,y):
    assert x.shape==y.shape and x.shape[1]==5000
    return (unit(x)*unit(y)).sum(1).cpu().numpy()

src=Path('mil_final/svd_off')
manifest=read_manifest(src/'manifest.json')
data=load_response_data(src/'response_data.pt',manifest)
state=load_tensor_input('dependency',src/'dependency.pt',manifest)
fx=gpu('learn5/features.pt')
fam=fx['wide256']
data.identity=torch.cat([fam,data.identity[:,64:]],1)
state.update(family=fam,student_family=fam.clone(),proxy_family=fam.clone())
data.prepared_proxy_geometry=proxy_geometry(data.episodes,data.split_rows,state)
X=(torch.as_tensor(np.load('design.npy'),device='cuda',dtype=torch.float64)-fx['mean'])/fx['scale']
data.annotations={s:X[idx].float() for s,idx in data.split_rows.items()}
p=Path(f'collected/rank8_{seed}')
assert file_sha256(p/'model.pt')==ref['rank']['model']
ck=gpu(p/'model.pt')
assert ck['sweep']['patches']==spec['patches']
assert tensor_sha256(ck['dependency']['keys'])==ref['teacher']
seed_all(seed)
env=data.environment(ck['dependency'])
model,_=construct_model(data,env,seed,ck['program_rank'],ck['propagation_depth'],ModelConfig(**ck['architecture']))
env.context['annotations']=data.annotations
model.delta=torch.nn.Parameter(torch.zeros((6766,8),device='cuda'))
model.right=torch.nn.Parameter(torch.zeros((8,256),device='cuda'))
model.load_state_dict(ck['model'],strict=True)
family=np.load(f'family_{split}_{seed}.npz')
assert str(family['model'])==ref['family']['model']
rows=np.arange(82)
if split=='hold':
    sel=np.load('M/benchmark_split.npz')
    rows=sel['rows']
    assert len(set(rows))==len(rows)==272
    truth=np.load('M/benchmark_truth.npz')
    for source in (truth,sel,family):
        np.testing.assert_array_equal(source['perts'],np.asarray(data.perturbations[split])[rows])
    np.testing.assert_array_equal(family['genes'],data.gene_ids)
else:
    truth=np.load('M/tune_truth.npz')
target=torch.as_tensor(truth['historical'],device='cuda')
family=torch.as_tensor(family['prediction'],device='cuda')
inference.TEMPERATURE_MULTIPLIER=.975
# Hook the exact final softmax. The training code remains unchanged.
original=model.retrieve
weights=[]
def capture(*args,**kwargs):
    value,w=original(*args,**kwargs)
    weights.append(w.detach())
    return value,w
model.retrieve=capture
rank=inference.predict_split(model,env,split,torch.as_tensor(rows,device='cuda'))
W=torch.cat(weights).double()
assert W.shape==(len(rows),1703) and W.min()>=0
torch.testing.assert_close(W.sum(1),torch.ones_like(W[:,0]),rtol=1e-5,atol=1e-6)
if split=='tune':
    np.testing.assert_allclose(rank.cpu().numpy(),np.load(p/'tune_predictions.npz')['prediction'],rtol=1e-5,atol=1e-6)
    for y,k in [(rank,'rank'),(family,'family')]:
        assert abs(float(corr(y,target).mean())-float(ref[k]['tune']))<1e-8,k

Y=data.fit_truth.double()
M=data.response_deltas.double()
assert M.shape==Y.shape==(1703,5000)
Q=torch.linalg.qr(env.context['decoder'].double(),mode='reduced').Q
direct=W@Y
outside=direct-(direct@Q)@Q.T
pred=dict(rank8=rank,family64=family,blend=unit(rank)+unit(family),direct=direct,
          matched=W@M,residual=rank+outside,shift=rank+W@(Y-M))
# Signed kernel ridge with intercept using the 6,766 standardized annotations.
a=X[data.split_rows['fit']]
q=X[data.split_rows[split]][torch.as_tensor(rows,device='cuda')]
a0=a.mean(0)
a=a-a0
scale=a.square().sum()/len(a)
K=a@a.T/scale
C=(q-a0)@a.T/scale
for lam in [.1,1.,10.]:
    L=torch.linalg.cholesky(K+lam*torch.eye(len(K),device='cuda',dtype=K.dtype))
    signed=torch.cholesky_solve(C.T,L).T
    pred[f'kernel{lam}']=Y.mean(0)+signed@(Y-Y.mean(0))
vals={k:corr(v,target) for k,v in pred.items()}
scores={k:float(v.mean()) for k,v in vals.items()}
out=dict(seed=seed,split=split,metrics=scores,donor_ess=float(W.square().sum(1).reciprocal().mean()),
         prediction_correlation=float(corr(rank,family).mean()),ref=ref)
print('DONOR_RESULTS',json.dumps(scores))
np.savez(f'{split}_{seed}.npz',**vals,perts=np.asarray(data.perturbations[split])[rows])
Path(f'{split}_{seed}.json').write_text(json.dumps(out,indent=2,allow_nan=False))
```

## trial/relational.py

```python
"""Direct supervision of the masked, post-temperature Rank 8 donor distribution."""
from pathlib import Path
import torch
import numpy as np

def targets(data,shuffle):
    # Build target similarities from nonoverlapping cell halves. Center across
    # FIT perturbations to keep their common response out of the target.
    z=np.load('half.npz')
    np.testing.assert_array_equal(z['perts'],data.perturbations['fit'])
    np.testing.assert_array_equal(z['genes'],data.gene_ids)
    n=torch.as_tensor(z['n'],device='cuda',dtype=torch.float64)
    h=torch.as_tensor(z['half'],device='cuda',dtype=torch.float64)
    combined=(h[0]*((n+1)//2)[:,None]+h[1]*(n//2)[:,None])/n[:,None]
    assert (combined-data.response_deltas.double()).abs().mean()<2e-6
    z=h-h.mean(1,keepdim=True)
    z=torch.nn.functional.normalize(z-z.mean(2,keepdim=True),dim=2)
    score=z[0]@z[1].T
    score=(score+score.T)*.5
    if shuffle:
        perm=torch.randperm(len(score),generator=torch.Generator().manual_seed(2112))
        score=score[perm][:,perm]
    assert torch.isfinite(score).all()
    return score.float()/.08

def alignment(logits,weights,rows,hidden,reliability):
    # The minibatch is hidden, including the query. Mask the same columns
    # before normalizing target scores. The zero probabilities contribute zero.
    assert hidden[rows].all()
    p=logits[rows].masked_fill(hidden[None],-torch.inf).softmax(1)
    loss=(p*(p.clamp_min(1e-30).log()-weights.clamp_min(1e-30).log())).sum(1)
    return .1*(loss*reliability[rows]).mean()
```

## trial/train.py

```python
"""Train one condition from the original inputs. No HOLD labels are loaded.
The sweep evaluates every temperature on the checkpoint selected at 0.975.
"""
import json,sys,time,hashlib
from pathlib import Path
from build_supervised import build, arms
arm,seed=sys.argv[1],int(sys.argv[2])
root=Path('learn5')
tag=sys.argv[3]
assert tag in ('donor','shuffle')
dest=root/'fits'/f'{tag}_{seed}'
dest.mkdir(exist_ok=False,parents=True)
spec=build(arm,dest)
import numpy as np,torch
from tune_mil import (TrainingRecipe, ModelConfig, ResidentCellPool, load_response_data,
    load_tensor_input, read_manifest, pearson_delta_torch, seed_all, file_sha256,
    save_tensor_file, MILTrainConfig, train, initialize_teacher, proxy_geometry)
from rico.domain.mil import inference
from rico.domain.mil.model import construct_model
from rico.domain.mil.serialization import tensor_sha256
n=1703
def project(x,k):
    fit=x[:n]
    lam,u=torch.linalg.eigh(fit@fit.T)
    eig=lam[-k:].flip(0)
    assert eig.min()>0 and lam[-k-1]<eig.min()
    v=(fit.T@u[:,-k:].flip(1))/eig.sqrt()
    v*=v.gather(0,v.abs().argmax(0,keepdim=True)).sign()
    torch.testing.assert_close(v.T@v,torch.eye(k,dtype=x.dtype,device=x.device),atol=1e-7,rtol=1e-7)
    z=x@v
    mu,sd=z[:n].mean(0),z[:n].std(0,unbiased=False)
    return ((z-mu)/sd).float().cpu(), (v/sd).cpu(),(-mu/sd).cpu(),float(eig.sum()/lam.sum())
seed_all(seed)
start=time.monotonic()
def read(p,device='cuda'):
    return torch.load(p,weights_only=True,map_location=device)
def dump(name,obj):
    (dest/name).write_text(json.dumps(obj,indent=2,allow_nan=False))
inputs=json.loads((root/'source.json').read_text())
for p,h in inputs.items():assert file_sha256(p)==h,p
cfg=dict(json.loads(Path('mil_config.json').read_text()),seed=seed)
config=MILTrainConfig.model_validate(cfg)
spec.update(driver_sha256=file_sha256(Path(__file__)),seed=seed,inputs=inputs,teacher_epochs=25,lr_delta=0.0001 if arm in arms else None,
            relative_penalty=.1 if arm=="penalty10" else .01,rank=8 if arm=="rank8" else None,alignment_weight=.5 if arm=="halfalign" else 1.,temperatures=[.975])
if arm == 'bounded256':
    spec.update(correction_rms_limit=0.20, correction_rule='smooth_row_rms')
spec.update(tag=tag, donor_kl_weight=.1, donor_tau=.08, shuffle_seed=2112,
            targets_sha256=file_sha256(Path('half.npz')),module_sha256=file_sha256(Path('trial/relational.py')))
dump('spec.json',spec)
dump('config.json',cfg)
architecture=ModelConfig(**{name:getattr(config,name) for name in (
    "initialization","program_fields","process_fallback","ag_context","loading_conditioner",
    "program_enabled","heterograph_enabled","identity_encoder","corum_annotation","graph_annotation")})
recipe=TrainingRecipe(**{name:getattr(config,name) for name in (
    "seed","predictor_passes","teacher_initial_epochs","program_rank","propagation_depth",
    "minimum_passes","plateau_patience","negative_margin","reference_curve")},architecture=architecture)
src=Path("mil_final/svd_off")
manifest=read_manifest(src/'manifest.json')
data=load_response_data(src/'response_data.pt',manifest)
state=load_tensor_input("dependency",src/'dependency.pt',manifest)
assert all(not x.count_nonzero() for x in state['control'].values())
pool=ResidentCellPool(**load_tensor_input("cell_pool",src/'cell_pool.pt',manifest))
with np.load('M/tune_truth.npz') as f:target=f['historical'].copy()
data.tune_truth=torch.as_tensor(target,device='cuda')
fx=read(root/'features.pt')
if arm in arms:
    fam=fx['wide256']
    assert fam.shape==(2057,spec['width'])
    data.identity=torch.cat([fam,data.identity[:,64:]],1)
    state.update(family=fam,student_family=fam.clone(),proxy_family=fam.clone())
if arm in arms:
    # Use the frozen SVD output as an exact offset. Scale updates on the original
    # standardized columns. The same correction acts on every perturbation.
    X=(torch.as_tensor(np.load('design.npy'),device='cuda',dtype=torch.float64)-fx['mean'])/fx['scale']
    # Recreate the normalized 256-D map only to get its penalty scale.
    z,w,b,v = project(X,256)
    assert torch.equal(z,fam.cpu())
    fx['w0']=w.cuda()
    torch.testing.assert_close((X@fx['w0']+b.cuda()).float(),fam,rtol=1e-5,atol=1e-6)
    data.annotations={s:X[idx].float() for s,idx in data.split_rows.items()}
    data.w0_norm2=fx['w0'].square().sum().float()
data.prepared_proxy_geometry=proxy_geometry(data.episodes,data.split_rows,state)
prior=Path(f'mil_final/fits/svd_off_{seed}')
def score(prediction,truth,epoch):
    global predicted
    predicted=prediction.detach().cpu().numpy().copy()
    return float(pearson_delta_torch(predicted,target))
def accept(payload):
    save_tensor_file(dest/'model.pt',{**payload,'sweep':spec,'input_manifest_sha256':file_sha256(src/'manifest.json')})
    np.savez(dest/'tune_predictions.npz',prediction=predicted,target=target)
def progress(row):
    print('TUNE',arm,seed,row['epoch'],row['metrics']['pearson_delta'],flush=True)
if arm!='baseline':
    seed_all(seed)
    if arm in arms:
        from relational import targets
        data.donor_logits=targets(data,tag=='shuffle')
        frozen=Path(f'collected/rank8_{seed}/teacher.pt')
        teacher=read(frozen,'cpu')
        teacher['keys']=teacher['keys'].cuda()
        assert tensor_sha256(teacher['keys'])==json.loads(Path('trial/refs.json').read_text())[str(seed)]['teacher']
        save_tensor_file(dest/'teacher.pt',teacher)
    else:
        teacher=read(prior/'teacher.pt','cpu')
        teacher['keys']=teacher['keys'].cuda()
    key0=tensor_sha256(teacher['keys'])
    report,snap=train(data,state,pool,recipe,score=score,accept=accept,progress=progress,teacher_checkpoint=teacher)
    del snap
    report['fresh_teacher']=False
    report['frozen_teacher']=spec['frozen_teacher']
    report['initial_keys']=key0
    if spec['frozen_teacher']:assert tensor_sha256(state['keys'])==key0 and len(report['teacher_history'])==25
    dump('training.json',report)
    path=dest
else:
    path=prior
    report=json.loads((path/'training.json').read_text())
    dump('training.json',report)
assert not report['HOLD_outcome_access'] and report['selection']['split']=='tune'
assert 1+np.argmax([row['metrics']['pearson_delta'] for row in report['history']])==report['selected_epoch']
ck=read(path/'model.pt')
assert ck['seed']==seed and ck['epoch']==report['selected_epoch']
state=ck['dependency']
env=data.environment(state)
model,_=construct_model(data,env,seed,recipe.program_rank,recipe.propagation_depth,recipe.architecture)
info={}
if arm in arms:
    env.context['annotations']=data.annotations
    model.delta=torch.nn.Parameter(torch.zeros((6766,8 if arm=='rank8' else 256),device='cuda'))
    if arm=='rank8':
        model.right=torch.nn.Parameter(torch.zeros((8,256),device='cuda'))
model.load_state_dict(ck['model'],strict=True)
if arm in arms:
    op = model.delta.detach()
    if arm=='rank8':
        op=op @ model.right.detach()
    info['relative_distance']=float(op.norm()/data.w0_norm2.sqrt())
    info['raw_fit_rms_shift']=float((data.annotations['fit']@op).square().mean().sqrt())
    with torch.no_grad():
        for split in ('fit', 'tune'):
            z=inference.projected(model,env,split)
            change=(z-env.context['student_features'][split])[:,:256]
            maximum=change.square().mean(1).sqrt().max().item()
            if arm=='bounded256':assert maximum <= spec['correction_rms_limit'] + 1e-6
            info[split+'_max_row_rms']=maximum
            info[split+'_rms_shift']=change.square().mean().sqrt().item()
    assert info['relative_distance']>0 and info['fit_rms_shift']>0
if spec['frozen_teacher']:assert tensor_sha256(state['keys'])==key0
scores={}
for temp in spec['temperatures']:
    inference.TEMPERATURE_MULTIPLIER=temp
    y=inference.predict_split(model,env,'tune').cpu().numpy()
    scores[str(temp)]=float(pearson_delta_torch(y,target))
    if temp==.975:
        with np.load(path/'tune_predictions.npz') as f:
            np.testing.assert_array_equal(f['target'],target)
            np.testing.assert_allclose(f['prediction'],y,rtol=1e-5,atol=1e-6)
        assert abs(scores[str(temp)]-report['selection']['value'])<1e-8
    np.savez(dest/f'temp_{temp}.npz',prediction=y)
result=dict(arm=arm,seed=seed,tune=scores['0.975'],scores=scores,epoch=ck['epoch'],seconds=time.monotonic()-start,
    model=file_sha256(path/'model.pt'),teacher_keys=tensor_sha256(state['keys']),diagnostics=info)
dump('result.json',result)
print('FINISHED',json.dumps(result),flush=True)
```

## trial/build_supervised.py

```python
"""Create an isolated copy of the pinned MIL code for one ablation.
Every edit checks its anchor. Graph message dimensions, the cell encoder, and
the 64 control columns stay fixed even if annotation width changes.
"""
from pathlib import Path
import shutil
import sys
import hashlib

arms=('bounded256','rank8','penalty10','halfalign')
def build(arm,folder):
    assert arm in arms
    src=Path('sensitivity/lib')
    lib=folder/'lib'
    if lib.exists(): raise RuntimeError('Refusing to reuse an existing trial library')
    shutil.copytree(src,lib,ignore=shutil.ignore_patterns('__pycache__'))
    d=lib/'rico/domain/mil'
    width=256
    noise=.6
    temp=.18
    freeze=True
    def edit(name,old,new,count=1):
        f=d/(name+'.py')
        s=f.read_text()
        assert s.count(old)==count,(name,old,s.count(old))
        f.write_text(s.replace(old,new))
    edit('training','width = 64',f'width = {width}')
    edit('training','* noise_std * 0.6',f'* noise_std * {noise}')
    edit('inputs','self.identity[rows, 64:]',f'self.identity[rows, {width}:]')
    edit('inputs','self.identity[self.split_rows[s], 64:]',f'self.identity[self.split_rows[s], {width}:]')
    edit('inputs','ep.gene_count, 64)',f'ep.gene_count, {width})')
    edit('retrieval','.expand(64)',f'.expand({width})')
    edit('retrieval','self.identity_width - 64',f'self.identity_width - {width}')
    edit('model','weight[:, 64:]',f'weight[:, {width}:]')
    for name in ['inputs','graph_neighborhoods']:
        edit(name,'logits / 0.18',f'logits / {temp}')
    if freeze:
        # Restore each seed's 25-epoch SVD teacher. Never step its optimizer.
        f=d/'training.py'
        s=f.read_text()
        start=s.index('        teacher_history += train_teacher(')
        end=s.index('        prediction = predict_split',start)
        s=s[:start]+'        assert torch.equal(env.keys, teacher_checkpoint["keys"])\n'+s[end:]
        f.write_text(s)
    if arm in arms:
        # The cached SVD256 is the affine offset. The new linear map acts on
        # FIT-standardized annotations. At delta=0 both paths equal SVD256.
        edit('training','    optimizer, gain_optimizer = optimizers(model)',
'''    optimizer, gain_optimizer = optimizers(model)
    model.delta = torch.nn.Parameter(torch.zeros((6766,256), device="cuda"))
    optimizer.add_param_group(dict(params=[model.delta], lr=1e-4, multiplier=.1,
                                   weight_decay=0., role="annotation"))
    initial = env.context["student_features"]["fit"]
    assert torch.equal(projected(model, env, "fit"),initial)''')
        edit('training','    features, fit = env.context["student_features"]["fit"], env.fit',
             '    features, fit = projected(model, env, "fit"), env.fit')
        edit('training','        total.backward()',
'''        # Relative squared distance to the initial standardized SVD operator.
        penalty = 0.01 * model.delta.square().sum() / data.w0_norm2
        parts = dict(parts, projection_penalty=penalty)
        (total + penalty).backward()
        if batch_number==1:
            assert model.delta.grad is not None and model.delta.grad.norm().item()>0''')
        edit('training','    env = data.environment(state)',
             '    env = data.environment(state)\n    env.context["annotations"] = data.annotations')
        f=d/'training.py'
        f.write_text(f.read_text()+'\nfrom .inference import projected\n')
        f=d/'inference.py'
        s=f.read_text()
        start=s.index('def predict_split(')
        # Recompute both sides for TUNE, using one shared learned projection.
        s=s[:start]+s[start:].replace('env.context["student_features"][split]','projected(model,env,split)').replace('env.context["student_features"]["fit"]','projected(model,env,"fit")')
        f.write_text(s+'''
def projected(model,env,split):
    fixed=env.context["student_features"][split]
    learned=fixed[:,:256] + env.context["annotations"][split] @ model.delta
    return torch.cat([learned,fixed[:,256:]],1)
''')
    # Keep the original four paths unchanged. Training and inference import
    # this same projection for both student queries and FIT donor identities.
    if arm == 'bounded256':
        edit('inference', '    learned=fixed[:,:256] + env.context["annotations"][split] @ model.delta',
             '''    # Smoothly bound each perturbation's displacement in standardized
    # SVD units. No other query or split contributes to this normalization.
    raw = env.context["annotations"][split] @ model.delta
    scale = torch.rsqrt(1.0 + raw.square().mean(dim=1, keepdim=True) / (0.20 ** 2))
    learned = fixed[:, :256] + raw * scale''')
    if arm == 'penalty10':
        edit('training','penalty = 0.01 *','penalty = 0.10 *')
    if arm == 'halfalign':
        # The original alignment term has unit weight. Keep its raw value in
        # the history so the four training curves remain directly comparable.
        edit('training','(total + penalty).backward()',
             '(total - 0.5 * parts["alignment"] + penalty).backward()')
    if arm == 'rank8':
        # AB starts exactly at zero. The random right factor has a dedicated
        # generator so it leaves every other random stream unchanged.
        edit('training','    model.delta = torch.nn.Parameter(torch.zeros((6766,256), device="cuda"))',
             '''    model.delta = torch.nn.Parameter(torch.zeros((6766,8), device="cuda"))
    gen = torch.Generator(device="cuda").manual_seed(recipe.seed + 528)
    model.right = torch.nn.Parameter(torch.randn((8,256), device="cuda", generator=gen) / 16)''')
        edit('training','params=[model.delta]', 'params=[model.delta, model.right]')
        edit('training','model.delta.square().sum()', '(model.delta @ model.right).square().sum()')
        edit('inference','env.context["annotations"][split] @ model.delta',
             '(env.context["annotations"][split] @ model.delta) @ model.right')
    # Auxiliary term sees the same final probabilities as gene prediction.
    edit('training','    prediction = (', '''    from relational import alignment
    env.context['donor_kl'] = alignment(data.donor_logits, weights, rows, hidden, fit['reliability'])
    prediction = (''')
    edit('training','        (total + penalty).backward()', '''        donor_kl=env.context.pop('donor_kl')
        parts=dict(parts,donor_kl=donor_kl)
        (total + penalty + donor_kl).backward()''')
    sys.path.insert(0,str(lib.resolve()))
    return dict(arm=arm,width=width,noise=noise,graph_temperature=temp,frozen_teacher=freeze,
                patches={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in d.glob('*.py')})
```

## trial/score.py

```python
"""Test the sealed donor-supervision checkpoints using separate benchmark labels."""
from pathlib import Path
import numpy as np, json,sys,os
from build_supervised import build
seed=int(os.environ['seed'])
tag=sys.argv[1]
key=f'{tag}_{seed}'
assert tag in ('donor','shuffle')
lock=json.loads(Path('lock.json').read_text())['records'][key]
spec=build('rank8',Path('score')/key/str(os.getpid()))
import torch
from tune_mil import ModelConfig,load_response_data,load_tensor_input,read_manifest,seed_all,proxy_geometry,pearson_delta_torch
from rico.domain.mil import inference
from rico.domain.mil.model import construct_model
from rico.domain.mil.serialization import file_sha256,tensor_sha256

def gpu(p):
    return torch.load(p,weights_only=True,map_location='cuda')
def corr(y,t):
    y,t=y.astype('d'),t.astype('d')
    y-=y.mean(1,keepdims=True)
    t-=t.mean(1,keepdims=True)
    return (y*t).sum(1)/(np.linalg.norm(y,axis=1)*np.linalg.norm(t,axis=1)).clip(1e-8)
path=Path('learn5/fits')/key
assert file_sha256(path/'model.pt')==lock['model']
ck=gpu(path/'model.pt')
assert ck['epoch']==lock['epoch'] and ck['seed']==seed
assert ck['sweep']['tag']==tag and ck['sweep']['patches']==spec['patches']
assert tensor_sha256(ck['dependency']['keys'])==lock['teacher']
src=Path('mil_final/svd_off')
manifest=read_manifest(src/'manifest.json')
data=load_response_data(src/'response_data.pt',manifest)
fx=gpu('learn5/features.pt')
fam=fx['wide256']
data.identity=torch.cat([fam,data.identity[:,64:]],1)
state=ck['dependency']
data.prepared_proxy_geometry=proxy_geometry(data.episodes,data.split_rows,state)
x=(torch.as_tensor(np.load('design.npy'),device='cuda',dtype=torch.float64)-fx['mean'])/fx['scale']
seed_all(seed)
env=data.environment(state)
model,_=construct_model(data,env,seed,ck['program_rank'],ck['propagation_depth'],ModelConfig(**ck['architecture']))
env.context['annotations']={s:x[idx].float() for s,idx in data.split_rows.items()}
model.delta=torch.nn.Parameter(torch.zeros((6766,8),device='cuda'))
model.right=torch.nn.Parameter(torch.zeros((8,256),device='cuda'))
model.load_state_dict(ck['model'],strict=True)
inference.TEMPERATURE_MULTIPLIER=.975
res={}
for split in ['tune','hold']:
    truth=np.load('M/'+('tune_truth' if split=='tune' else 'benchmark_truth')+'.npz')
    rows=np.arange(82) if split=='tune' else np.load('M/benchmark_split.npz')['rows']
    names=np.asarray(data.perturbations[split])[rows]
    if split=='hold':
        np.testing.assert_array_equal(names,truth['perts'])
        assert len(set(rows))==len(rows)==272
    y=inference.predict_split(model,env,split,torch.as_tensor(rows,device='cuda')).cpu().numpy()
    scores=corr(y,truth['historical'])
    assert abs(pearson_delta_torch(y,truth['historical'])-scores.mean())<1e-9
    if split=='tune':assert abs(scores.mean()-lock['tune'])<1e-8
    print('DONOR_SCORE',key,split,float(scores.mean()))
    res[split]=scores
    res[split+'_perts']=names
np.savez(key+'.npz',**res)
```

## audit.py

```python
"""Verify the saved results, pair perturbations and resample after averaging seeds."""
from pathlib import Path
import hashlib, json, csv, io, zipfile
import numpy as np
R=Path('receipts')
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def verify_original(z,k,split,seed):
    baseline='family64' if k=='family64' else 'rank8'
    p=R/f'{baseline}_{split}.csv'
    rows=list(csv.DictReader(p.open()))
    np.testing.assert_array_equal([r['perturbation'] for r in rows],z['perts'])
    np.testing.assert_allclose(z[k],[float(r[str(seed)]) for r in rows],rtol=0,atol=1e-7)
pre=read(R/'inference_lock.json')
locked=read(R/'lock.json')
assert locked['inference_sha256']==sha(R/'inference_lock.json')
assert pre['predict']==sha(Path('trial/predict.py'))
for f,digest in pre['hashes'].items():assert sha(R/f)==digest
seeds=pre['seeds']
for key,record in locked['records'].items():
    p=R/key
    assert sha(p/'training.json')==record['history']
    report=read(p/'training.json')
    s=read(p/'spec.json')
    vals=[e['metrics']['pearson_delta'] for e in report['history']]
    assert np.argmax(vals)+1==record['epoch'] and abs(max(vals)-record['tune'])<1e-8
    assert s['driver_sha256']==sha(Path('trial/train.py'))
    assert s['module_sha256']==sha(Path('trial/relational.py'))
    assert read(p/'result.json')['model']==record['model']
    assert report['initial_keys']==pre['refs'][key[-6:]]['teacher']
    assert report['selection']['split']=='tune' and not report['HOLD_outcome_access']
summary={}
comparisons={}
for split,n in [('tune',82),('hold',272)]:
    data={}
    ids=None
    for seed in seeds:
        z=np.load(R/f'{split}_{seed}.npz')
        if ids is None:ids=z['perts']
        np.testing.assert_array_equal(ids,z['perts'])
        assert len(set(ids))==n
        for k in ['family64','rank8']:verify_original(z,k,split,seed)
        for k in z.files:
            if k!='perts':data.setdefault(k,[]).append(z[k])
        for tag in ['donor','shuffle']:
            d=np.load(R/f'{tag}_{seed}.npz')
            np.testing.assert_array_equal(ids,d[split+'_perts'])
            data.setdefault(tag,[]).append(d[split])
    data={k:np.stack(v) for k,v in data.items()}
    assert all(x.shape==(3,n) and np.isfinite(x).all() for x in data.values())
    summary[split]={k:dict(mean=x.mean().item(),by_seed=x.mean(1).tolist()) for k,x in data.items()}
    if split=='tune':
        for k,v in locked['scores'].items():assert abs(v-summary[split][k]['mean'])<1e-8
    boot=np.random.default_rng(20261221).integers(n,size=(10000,n))
    comparisons[split]={}
    for left,right in [('blend','family64'),('blend','rank8'),('residual','rank8'),('direct','rank8'),('matched','rank8'),('shift','rank8'),('kernel1.0','rank8'),('donor','rank8'),('donor','shuffle'),('shuffle','rank8')]:
        d=data[left]-data[right]
        vals=d.mean(0)
        comparisons[split][left+' minus '+right]=dict(delta=vals.mean().item(),wins=int((vals>0).sum()),
            interval=np.quantile(vals[boot].mean(1),[.025,.975]).tolist(),by_seed=d.mean(1).tolist())
    with open(split+'.csv','w') as f:
        w=csv.writer(f)
        w.writerow(['perturbation']+[f'{k}_{s}' for k in data for s in seeds])
        w.writerows([[p,*[v[i,j] for v in data.values() for i in range(3)]] for j,p in enumerate(ids)])
Path('summary.json').write_text(json.dumps(dict(scores=summary,comparisons=comparisons),indent=2,allow_nan=False))
for k in data: print(k, *(round(summary[q][k]['mean'],7) for q in ('tune','hold')))
for k,v in comparisons['hold'].items():print(k,round(v['delta'],7),v['wins'],np.round(v['interval'],7),np.round(v['by_seed'],7))
```
