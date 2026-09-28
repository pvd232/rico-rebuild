from pathlib import Path
import numpy as np,torch,json
p=Path('/home/machina/rico-controlstate-stopping-experiment/seed_cross/36392816309-1')
fit=torch.load(p/'fit_inputs.pt',map_location='cpu',weights_only=True)
c=fit['memory'].numpy().astype(np.float64); f=fit['features'].numpy()[:,:64].astype(np.float64)
norm=lambda x:x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
def corr(a,b):
 a=a.ravel()-np.mean(a);b=b.ravel()-np.mean(b)
 return float(a@b/np.sqrt((a@a)*(b@b)))
def soft(x):
 x=x-np.max(x,axis=1,keepdims=True);x=np.exp(x);return x/x.sum(1,keepdims=True)
def rowcorr(a,b):
 a=a-a.mean(1,keepdims=True);b=b-b.mean(1,keepdims=True)
 return (norm(a)*norm(b)).sum(1)
off=~np.eye(len(c),dtype=bool)
kernels={'response_raw':norm(c)@norm(c).T,'response_std':norm((c-c.mean(0))/np.maximum(c.std(0),1e-6))@norm((c-c.mean(0))/np.maximum(c.std(0),1e-6)).T,'family':norm(f)@norm(f).T}
ks={f'{s}_e{e}':np.load(p/'teachers'/str(s)/f'keys_epoch{e}.npy').astype(np.float64) for s in [123460,123461] for e in [15,30]}
result={'teachers':{},'pairs':{}}
probs={}
for name,k in ks.items():
 g=k@k.T;l=g/.1;np.fill_diagonal(l,-np.inf);prob=soft(l);probs[name]=prob
 centered=k-k.mean(0);ev=np.linalg.svd(centered,compute_uv=False)**2;ev=ev/ev.sum()
 result['teachers'][name]={'mean_key_norm':float(np.linalg.norm(k.mean(0))),'effective_centered_rank':float(np.exp(-np.sum(ev*np.log(np.maximum(ev,1e-30))))),'kernel_corr':{n:corr(g[off],v[off]) for n,v in kernels.items()}}
for a,b in [('123460_e15','123461_e15'),('123460_e30','123461_e30'),('123460_e15','123460_e30'),('123461_e15','123461_e30')]:
 x,y=ks[a],ks[b];u,s,vt=np.linalg.svd(x.T@y,full_matrices=False);xr=x@(u@vt)
 xc=x-x.mean(0);yc=y-y.mean(0);u,s,vt=np.linalg.svd(xc.T@yc,full_matrices=False)
 px,py=probs[a],probs[b];mid=(px+py)/2
 js=.5*np.sum(px*np.log(np.maximum(px,1e-30)/np.maximum(mid,1e-30))+py*np.log(np.maximum(py,1e-30)/np.maximum(mid,1e-30)),axis=1).mean()
 ix=np.argsort(px,axis=1)[:,-16:];iy=np.argsort(py,axis=1)[:,-16:]
 result['pairs'][a+'__'+b]={'raw_mean_cosine':float(np.mean(np.sum(x*y,1))),'procrustes_mean_cosine':float(np.mean(np.sum(xr*y,1))),'centered_procrustes_explained_fraction':float(1-np.sum((xc@(u@vt)-yc)**2)/np.sum(yc**2)),'kernel_corr':corr((x@x.T)[off],(y@y.T)[off]),'mean_donor_JS':float(js),'top16_overlap_fraction':float(np.mean([len(set(i)&set(j))/16 for i,j in zip(ix,iy)])),'retrieval_predictions_mean_corr':float(rowcorr(px@c,py@c).mean())}
print(json.dumps(result,indent=2))
