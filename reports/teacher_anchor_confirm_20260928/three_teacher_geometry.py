from pathlib import Path
import json,itertools,numpy as np
root=Path('/home/machina/rico-controlstate-stopping-experiment')
paths={123460:root/'teacher_anchor/36394624253-1',123461:root/'teacher_anchor/36394624253-1',123462:root/'teacher_anchor_confirm/36395019174-1'}
out={}
for mode in ('control','coordinate1'):
 keys={s:np.load(p/'teachers'/mode/str(s)/'keys.npy').astype(np.float64) for s,p in paths.items()}
 pairs=[]
 for a,b in itertools.combinations(keys,2):
  x,y=keys[a],keys[b];mask=~np.eye(len(x),dtype=bool);gx=x@x.T;gy=y@y.T
  u,sv,vt=np.linalg.svd(x.T@y,full_matrices=False)
  mx=np.where(mask,gx,-np.inf);my=np.where(mask,gy,-np.inf)
  nx=np.argpartition(mx,-16,axis=1)[:,-16:];ny=np.argpartition(my,-16,axis=1)[:,-16:]
  pairs.append(dict(teacher_seed_a=a,teacher_seed_b=b,raw_mean_cosine=float((x*y).sum(1).mean()),procrustes_mean_cosine=float(((x@(u@vt))*y).sum(1).mean()),gram_correlation=float(np.corrcoef(gx[mask],gy[mask])[0,1]),top16_overlap=float(np.mean([len(set(a)&set(b))/16 for a,b in zip(nx,ny)]))))
 out[mode]=pairs
print(json.dumps(out))
