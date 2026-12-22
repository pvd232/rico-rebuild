"""Create an auditable binary panel, using exact sums on FP32 inputs."""
from pathlib import Path
from math import isqrt
import subprocess
import numpy as np
from plan import HERE,P,jobs
UNIT=10**12

def as32(x):
    z=np.asarray(x)
    if z.dtype.kind!='f' or z.shape[-1]!=5000 or not np.isfinite(z).all():
        raise ValueError('invalid transcript vector')
    a=np.ascontiguousarray(z,dtype='<f4')
    if not np.array_equal(a,z):raise ValueError('lossy conversion to binary32')
    return a

def integer_row(z):
    # Independent Python implementation via exact float ratios.
    parts=[a.as_integer_ratio() for a in z.tolist()]
    den=max(q for _,q in parts)
    return [p*(den//q) for p,q in parts]

def bin_score(a,b):
    x,y=integer_row(a),integer_row(b)
    n=len(x)
    sx,sy=sum(x),sum(y)
    xx=n*sum(t*t for t in x)-sx*sx
    yy=n*sum(t*t for t in y)-sy*sy
    xy=n*sum(v*w for v,w in zip(x,y,strict=True))-sx*sy
    if min(xx,yy)<=0:raise ValueError('zero variance')
    q=isqrt((xy*UNIT)**2//(xx*yy))
    if q>UNIT:raise ValueError('correlation outside [-1,1]')
    return -q if xy<0 else q

def align(order,names):
    pos={n:i for i,n in enumerate(order)}
    if len(pos)!=len(order) or len(set(names))!=len(names) or set(pos)!=set(names):
        raise ValueError('mismatched or duplicate IDs')
    return [pos[k] for k in names]

def replay(rows,bins,n):
    args=['lake','env','lean','--run','Replay.lean',str(rows.resolve()),str(bins.resolve())]
    p=subprocess.run(args,cwd=HERE/'lean',text=True,capture_output=True)
    if p.returncode or p.stdout.strip()!=f'checked {n}':
        raise ValueError('Lean replay rejected: '+p.stdout[-500:]+p.stderr[-500:])

def matrix(root,truth,split,tmp):
    if split not in ('tune','hold'):raise ValueError(split)
    with np.load(truth,allow_pickle=False) as a:
        names=a['perts'].tolist()
        y=as32(a['historical'])
    if len(names)!=P[split] or y.shape!=(len(names),5000):raise ValueError('truth shape')
    align(names,names)
    rows,bins=tmp/'rows.bin',tmp/'bins.txt'
    out={s:{a:[] for a in P['arms']} for s in P['static']}
    with rows.open('xb') as raw,bins.open('x') as f:
        for j in jobs():
            with np.load(root/j['key']/j['arm']/'predictions.npz') as a:
                order=a[split+'_names'].tolist()
                x=as32(a[split])
                if x.shape!=y.shape:raise ValueError('prediction shape')
                x=x[align(order,names)]
            v=[]
            for pred,target in zip(x,y,strict=True):
                raw.write(pred.tobytes());raw.write(target.tobytes())
                q=bin_score(pred,target)
                v.append(q);f.write(str(q)+'\n')
            out[j['key'].split('_')[0]][j['arm']].append(v)
    replay(rows,bins,len(names)*len(list(jobs())))
    return names,{s:{a:np.array(v,dtype=np.int64) for a,v in scores.items()} for s,scores in out.items()}
