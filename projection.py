import numpy as np, torch, hashlib
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def features(p='priors.npz'):
 x=torch.tensor(np.load(p)['modern_annotations'],dtype=torch.float64)
 sd=x[:1703].std(0,unbiased=False)
 x=(x-x[:1703].mean(0))/sd.clamp_min((.01*sd.square().mean().sqrt()).clamp_min(1e-6))
 x-=x[:1703].mean(0)
 assert int((sd==0).sum())==403
 x[:,sd==0]=0
 return (x/x.shape[1]**.5).float()
