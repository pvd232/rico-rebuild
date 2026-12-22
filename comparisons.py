"""Paired endpoints. All sums use int64 within 48 × 272 × 10^12 bounds."""
from fractions import Fraction
import numpy as np
from plan import P
from panel import UNIT

PAIRS=[('G180','W180'),('G','R'),('J','Q'),('J','G'),('D','J'),('D','M'),('Q','M'),('G180','R'),('M','R')]

def contrasts(s):
    for static,by in s.items():
        for a,b in PAIRS:
            yield f'{static}/{a}-{b}',by[a],by[b]
        yield static+'/W_by_G',by['G180']+by['R'],by['G']+by['W180']
    a,b=s['both'],s['direct']
    yield 'static_by_G180',a['G180']+b['W180'],a['W180']+b['G180']

def panels(names,split):
    yield 'all',np.ones(len(names),bool)
    if split=='hold':
        mask=np.isin(names,'ZCRB1 MTPAP GFER ELP5 SRBD1 RNMT SAP18 CDC123'.split())
        if mask.sum()!=8:raise ValueError('missing selected perturbations')
        yield 'eight',mask
        yield 'other',~mask

def endpoints(names,split,s):
    for group,mask in panels(names,split):
        k=int(mask.sum())
        rng=np.random.Generator(np.random.PCG64(P['decisions']['bootstrap_seed']))
        draw=rng.integers(k,size=(20000,k),dtype=np.int32)
        for static,by in s.items():
            for a,mat in by.items():
                yield f'{group}/{static}/{a}', (Fraction(int(mat[:,mask].sum()),UNIT),3*k)
        for key,x,y in contrasts(s):
            tag=group+'/'+key
            a,b=x[:,mask],y[:,mask]
            yield tag, (Fraction(int(a.sum()),UNIT),Fraction(int(b.sum()),UNIT),3*k)
            diff=a-b
            for i,seed in enumerate(P['seeds']):
                yield f'{tag}/seed_{seed}',(Fraction(int(a[i].sum()),UNIT),Fraction(int(b[i].sum()),UNIT),k)
            v=diff.sum(0)
            # The 500th and 19,500th ordered bootstrap means (nearest rank).
            sums=v[draw].sum(1)
            sums.sort()
            for label,idx in [('lower',499),('upper',19499)]:
                yield tag+'/'+label,(Fraction(int(sums[idx]),UNIT),3*k)
            yield tag+'/win_fraction',(int((v>0).sum()),k)
