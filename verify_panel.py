"""Independent exact endpoint audit, separate from the VIPER metric invocation."""
from fractions import Fraction
from pathlib import Path
import numpy as np
from panel import UNIT
from plan import P,jobs
from controls import require

def recompute(names,split,raw):
    work=list(jobs())
    bins=[int(x) for x in raw.splitlines()]
    n=len(names)
    require(len(bins)==len(work)*n and all(abs(x)<=UNIT for x in bins),'panel length or bounds')
    bank={}
    for i,j in enumerate(work):
        bank[j['key'].split('_')[0],j['arm'],j['seed']]=bins[n*i:n*(i+1)]
    groups={'all':list(range(n))}
    if split=='hold':
        chosen={'RNMT','MTPAP','ZCRB1','ELP5','GFER','SAP18','SRBD1','CDC123'}
        groups['eight']=[i for i,x in enumerate(names) if x in chosen]
        groups['other']=[i for i,x in enumerate(names) if x not in chosen]
        require(len(groups['eight'])==8,'selected group')
    specs=('G180-W180','G-R','J-Q','J-G','D-J','D-M','Q-M','G180-R','M-R')
    for group,inds in groups.items():
        k=len(inds)
        rng=np.random.Generator(np.random.PCG64(1221))
        idx=rng.integers(0,k,(20000,k),dtype=np.int32)
        counts=np.zeros((20000,k),dtype='int64')
        np.add.at(counts,(np.arange(20000)[:,None],idx),1)
        results={}
        for static in ['both','direct']:
            rows={a:np.array([[bank[static,a,seed][i] for i in inds] for seed in (123464,123465,123466)],
                             dtype='int64') for a in P['arms']}
            for a,v in rows.items():
                yield f'{group}/{static}/{a}',Fraction(sum(map(int,v.flat)),3*k*UNIT)
            for pair in specs:
                a,b=pair.split('-')
                results[static+'/'+pair]=rows[a]-rows[b]
            results[static+'/W_by_G']=results[static+'/G180-W180']-results[static+'/G-R']
        results['static_by_G180']=results['both/G180-W180']-results['direct/G180-W180']
        for name,rows in results.items():
            prefix=group+'/'+name
            per=np.array([sum(map(int,col)) for col in rows.T],dtype=np.int64)
            yield prefix,Fraction(sum(map(int,per)),3*k*UNIT)
            for seed,v in zip([123464,123465,123466],rows,strict=True):
                yield prefix+'/seed_'+str(seed),Fraction(sum(map(int,v)),k*UNIT)
            yield prefix+'/win_fraction',Fraction(sum(int(x)>0 for x in per),k)
            ranks=np.partition(counts@per,[499,19499])
            yield prefix+'/lower',Fraction(int(ranks[499]),3*k*UNIT)
            yield prefix+'/upper',Fraction(int(ranks[19499]),3*k*UNIT)
