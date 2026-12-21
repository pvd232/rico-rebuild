# RICO MIL residual recovery

[RICO-MIL-residual-recovery.zip](archives/RICO-MIL-residual-recovery.zip) contains the original scripts, score arrays and TUNE records. The excerpts below reproduce complete files from that archive.

SHA-256 `6b44bf1e611513865ecc4ded5737c0b3029c6d218c305fa5bf570cadf6b1b0e1`

## trial/residual.py

```python
"""Replay one locked MIL model and score fixed off-basis corrections.

The uniform correction uses the same FIT bank and projection as the
learned one. Only the weights differ. The centered diagnostic subtracts
the uniform correction from the learned one to remove any shared offset.
"""
import json,sys,hashlib,os
from pathlib import Path
import numpy as np
from build import build
seed=int(os.environ['seed'])
split=sys.argv[1]
assert split in ('tune','hold')
ref=json.loads(Path('trial/refs.json').read_text())[str(seed)]

arm=sys.argv[2]
assert arm in ('rank','family')
if arm=='rank':
    spec=build('rank8',Path('replay')/split/str(os.getpid()))
else:
    sys.path.insert(0,str(Path('sensitivity/lib').resolve()))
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

src=Path('mil_final/svd_off' if arm=='rank' else 'original')
manifest=read_manifest(src/'manifest.json')
data=load_response_data(src/'response_data.pt',manifest)

if arm=='rank':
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

else:
    path=Path(f'family_{seed}.pt')
    assert file_sha256(path)==ref['family']['model']
    ck=gpu(path)
    data.prepared_proxy_geometry=proxy_geometry(data.episodes,data.split_rows,ck["dependency"])
seed_all(seed)
env=data.environment(ck['dependency'])
model,_=construct_model(data,env,seed,ck['program_rank'],ck['propagation_depth'],ModelConfig(**ck['architecture']))
if arm=='rank':
    env.context['annotations']=data.annotations
    model.delta=torch.nn.Parameter(torch.zeros((6766,8),device='cuda'))
    model.right=torch.nn.Parameter(torch.zeros((8,256),device='cuda'))
model.load_state_dict(ck['model'],strict=True)
rows=np.arange(82)
if split=='hold':
    assert json.load(open('lock.json'))['selected'][arm]['alpha']>=0
    sel=np.load('M/benchmark_split.npz')
    rows=sel['rows']
    assert len(set(rows))==len(rows)==272
    truth=np.load('M/benchmark_truth.npz')
    for source in (truth,sel):
        np.testing.assert_array_equal(source['perts'],np.asarray(data.perturbations[split])[rows])
else:
    truth=np.load('M/tune_truth.npz')
target=torch.as_tensor(truth['historical'],device='cuda')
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
    print('REPLAY',arm,seed,float(corr(rank,target).mean()),ref[arm]['tune'])
    assert abs(float(corr(rank,target).mean())-float(ref[arm]['tune']))<1e-7

# Each FIT perturbation is one row of Y. QR spans the 128 columns of
# the decoder basis without assuming those columns are orthogonal.
Y=data.fit_truth.double()
D=env.context['decoder'].double()
assert D.shape==(5000,128) and Y.shape==(1703,5000)
Q,R=torch.linalg.qr(D,mode='reduced')
assert torch.linalg.matrix_rank(R)==128
bank=Y-(Y@Q)@Q.T
assert (bank@Q).abs().max()<1e-8
retrieved=W@bank
mean=bank.mean(0,keepdim=True)
# The nonlinear decoder may already emit some off-basis signal.
# Measure the consequence of replacing that part instead of adding.
base=rank.double()
present=base-(base@Q)@Q.T
values=dict(base=corr(base,target),replacement=corr(base-present+retrieved,target))
for mode,delta in [('learned',retrieved),('uniform',mean),('centered',retrieved-mean)]:
    for alpha in [0.25,0.5,0.75,1.,1.25,1.5,2.]:
        values[f'{mode}_{alpha:g}']=corr(base+alpha*delta,target)
out=f'{split}_{arm}_{seed}'
np.savez(out+'.npz',perts=np.asarray(data.perturbations[split])[rows],**values)
print('RESULT',out,[(k,round(float(v.mean()),7)) for k,v in values.items()])
```

## lock.py

```python
"""Choose one strength per model using TUNE. All variants share the same three seeds."""
from pathlib import Path
import json,hashlib,numpy as np
R=Path('receipts')
arms=['rank','family']
seeds=[123464,123465,123466]
grid=[0,.25,.5,.75,1,1.25,1.5,2]

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def scores(split,arm):
    data=[]
    for seed in seeds:
        with np.load(R/f'{split}_{arm}_{seed}.npz') as z, np.load(R/f'{split}_{seed}.npz') as parent:
            np.testing.assert_array_equal(z['perts'],parent['perts'])
            assert len(set(z['perts']))==dict(tune=82,hold=272)[split]
            np.testing.assert_allclose(z['base'],parent[dict(rank='rank8',family='family64')[arm]],atol=1e-7,rtol=0)
            if arm=='rank':
                np.testing.assert_allclose(z['learned_1'],parent['residual'],atol=1e-7,rtol=0)
            data.append({k:z[k] for k in z.files if k!='perts'})
    out={k:np.stack([d[k] for d in data]) for k in data[0]}
    assert all(np.isfinite(x).all() for x in out.values())
    return out

def choose():
    selected={}
    for arm in arms:
        means={k:float(v.mean()) for k,v in scores('tune',arm).items()}
        options=['base']+[f'learned_{a:g}' for a in grid[1:]]
        index=int(np.argmax([means[k] for k in options]))
        selected[arm]=dict(alpha=grid[index],key=options[index],scores=means)
    best=max(arms,key=lambda a:selected[a]['scores'][selected[a]['key']])
    files=[Path('trial/residual.py'),Path('trial/build.py'),Path('trial/refs.json'),Path('lock.py'),*sorted(R.glob('tune_*.npz'))]
    return dict(selected=selected,primary=best,seeds=seeds,hashes={str(p):sha(p) for p in files})

if __name__=='__main__':
    path=R/'lock.json'
    result=choose()
    if path.exists():
        assert json.loads(path.read_text())==result
    else:
        path.write_text(json.dumps(result,indent=2))
    print(result['primary'],[(k,v['key'],v['scores'][v['key']]) for k,v in result['selected'].items()])
```

## audit.py

```python
"""Check the TUNE decision, then compare models on identical perturbations."""
import csv,json
from pathlib import Path
import numpy as np
from lock import choose, scores, seeds, arms, R, sha

lock=json.loads((R/'lock.json').read_text())
assert choose()==lock
result={'lock':lock,'scores':{},'paired':{}}
for split,n in [('tune',82),('hold',272)]:
    with np.load(R/f'{split}_{seeds[0]}.npz') as z:
        ids=z['perts']
    for seed in seeds:
        with np.load(R/f'{split}_{seed}.npz') as z:
            np.testing.assert_array_equal(ids,z['perts'])
    samples=np.random.default_rng(20261221).integers(0,n,(10000,n))
    result['scores'][split]={}
    result['paired'][split]={}
    rows={}
    for arm in arms:
        values=scores(split,arm)
        key=lock['selected'][arm]['key']
        for k,a in values.items():
            rows[arm+'_'+k]=a
            result['scores'][split][arm+'_'+k]={'mean':float(a.mean()),'seed_means':a.mean(1).tolist()}
        rows[arm+'_selected']=values[key]
        rows[arm+'_control']=values[key.replace('learned','uniform')]
        rows[arm+'_specific']=values[key.replace('learned','centered')]
        print(split,arm,key,[(k,round(float(rows[arm+'_'+k].mean()),7)) for k in ['base','selected','control','specific','learned_1','replacement']])
    pairs=[(arm+'_'+k,arm+'_base') for arm in arms for k in ('selected','control','specific','learned_1','replacement')]
    pairs+=[(arm+'_selected',arm+'_control') for arm in arms]
    pairs+=[('rank_selected','family_base'),('rank_selected','family_selected')]
    for l,r in pairs:
        delta=rows[l]-rows[r]
        d=delta.mean(0)
        ci=np.quantile(d[samples].mean(1),[.025,.975])
        result['paired'][split][l+' minus '+r]=dict(delta=float(d.mean()),seed_changes=delta.mean(1).tolist(),interval=ci.tolist(),wins=int((d>0).sum()),all_seeds=int((delta>0).all(0).sum()))
        if split=='hold':
            print(l,r,round(float(d.mean()),7),np.round(ci,7),int((d>0).sum()),np.round(delta.mean(1),7))
    with open(split+'.csv','w') as f:
        w=csv.writer(f)
        w.writerow(['perturbation','seed',*rows])
        for i,s in enumerate(seeds):
            w.writerows([[p,s,*[v[i,j] for v in rows.values()]] for j,p in enumerate(ids)])
result['digests']={p.name:sha(p) for p in sorted(R.glob('*.npz'))}
Path('summary.json').write_text(json.dumps(result,indent=2,allow_nan=False))
```

## trial/build.py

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
    sys.path.insert(0,str(lib.resolve()))
    return dict(arm=arm,width=width,noise=noise,graph_temperature=temp,frozen_teacher=freeze,
                patches={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in d.glob('*.py')})
```
