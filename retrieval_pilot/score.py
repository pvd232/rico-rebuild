import numpy as np,os,json,hashlib,time,sys
from pathlib import Path
root=Path('quick')
p=json.loads(Path('study/protocol.json').read_bytes())
labels={}
for sp in ['tune','hold']:
 f=Path('study/labels')/(sp+'.npz')
 assert hashlib.sha256(f.read_bytes()).hexdigest()==p['truth_sha256'][sp]
 with np.load(f) as z:
    a=z['historical'].astype('float64')
    a-=a.mean(1,keepdims=True);a/=np.linalg.norm(a,axis=1,keepdims=True)
    labels[sp]=z['perts'].tolist(),a
eight=np.isin(labels['hold'][0],'ZCRB1 MTPAP GFER ELP5 SRBD1 RNMT SAP18 CDC123'.split())
assert eight.sum()==8
def corr(x,keys,sp):
    names,y=labels[sp]
    assert len(keys)==len(set(keys))==len(names) and set(keys)==set(names)
    x=x[[keys.index(n) for n in names]].astype('float64')
    assert x.shape==y.shape
    x-=x.mean(1,keepdims=True);x/=np.linalg.norm(x,axis=1,keepdims=True)
    r=(x*y).sum(1);assert np.isfinite(r).all()
    return r
def assess(f):
 with np.load(f) as z:
    scores={}; meta={}
    for sp in ['tune','hold']:
        ids=z[sp+'_names'].tolist()
        if sp+'_grid' in z:
            grid=np.array([corr(v,ids,sp) for v in z[sp+'_grid']])
            if sp=='tune':pick=grid.mean(1).argmax();meta['chosen']=float(z['grid'][pick])
            scores[sp+'_chosen']=grid[pick]
            meta[sp+'_grid']=list(zip(z['grid'].tolist(),grid.mean(1).tolist()))
            meta[sp+'_median_temperature']=float(np.median(z[sp+'_temp']))
        scores[sp]=corr(z[sp],ids,sp)
    if 'trace' in z:
        meta['first_last_20']=[z['trace'][sl].mean(0).tolist() for sl in (slice(20),slice(-20,None))]
    if 'hold_weights' in z:
        w=z['hold_weights'].astype(float)
        eff=1/(w**2).sum(1)
        meta['effective_eight']=float(eff[np.isin(z['hold_names'],np.array(labels['hold'][0])[eight])].mean())
    return scores,meta
out={};raw={};info={}
def add(name,f):
 s,m=assess(f)
 info[name]=m
 for suffix in ('','_chosen'):
    if 'hold'+suffix not in s:continue
    t=s['tune'+suffix];h=s['hold'+suffix];key=name+suffix
    raw[key]=h;out[key]=[float(x.mean()) for x in (t,h,h[eight],h[~eight])]
    print(key,' '.join('%+.6f'%x for x in out[key]),'T',m.get('chosen',''),'n8',round(m.get('effective_eight',0),1))
for arm in ['R','W180','G180','G','M','Q','J','D']:add(arm,root/'archives'/(arm+'.npz'))
for f in sorted((root/'output').glob('*.npz')):add(f.stem,f)
changes={}
for a,b in [('temp_G180','G180'),('temp_J','J'),('temp_G','G'),('temp_D','D'),('RG','G180'),('RG','W180'),('RW','M'),('RW','Q'),('RJ','RW'),('RJ','J'),('RJ','M'),('RGK','W180'),('RGK','RG')]:
 if a in raw and b in raw:
    v=raw[a]-raw[b]
    rng=np.random.default_rng(1221)
    boot=v[rng.integers(len(v),size=(20000,len(v)),dtype=np.int32)].mean(1)
    changes[a+'-'+b]={'delta':float(v.mean()),'eight':float(v[eight].mean()),'win':float((v>0).mean()),'ci':np.quantile(boot,[.025,.975]).tolist()}
result=dict(columns=['TUNE','HOLD','eight','other'],scores=out,diagnostics=info,paired=changes)
(root/'metrics.tmp').write_text(json.dumps(result,indent=2))
(root/'metrics.tmp').replace(root/'metrics.json')
