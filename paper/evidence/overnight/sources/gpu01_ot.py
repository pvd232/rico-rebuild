import numpy as np,torch,sys
from pathlib import Path
def _whiten_on_controls(
    coefficients: np.ndarray,
    control_mask: np.ndarray,
    *,
    ridge: float,
) -> np.ndarray:
    """Center and whiten control using only canonical control cells."""
    controls = coefficients[control_mask]
    if controls.shape[0] == 0:
        raise ValueError("transport requires canonical control cells")
    mean = controls.mean(axis=0, keepdims=True)
    centered = np.asarray(coefficients - mean, dtype=np.float32)
    control_centered = centered[control_mask]
    covariance = (control_centered.T @ control_centered) / float(
        control_centered.shape[0]
    )
    covariance += np.eye(covariance.shape[0], dtype=np.float32) * ridge
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    eigenvalues = np.maximum(eigenvalues, 1.0e-8)
    whitening = eigenvectors @ np.diag(1.0 / np.sqrt(eigenvalues)) @ eigenvectors.T
    return np.asarray(centered @ whitening, dtype=np.float32, order="C")


def match(c,t,m,groups):
    c=torch.tensor(c,device='cuda')
    x=torch.tensor(t,device='cuda')
    mi=torch.tensor(m,device='cuda')
    cost=(x.square().sum(-1,keepdim=True)+c.square().sum(1)-2*(x@c.T)).clamp_min(0)/c.shape[1]
    k=torch.exp(-cost/.5).clamp_min(1e-30)*mi[:,:,None]
    a=mi/mi.sum(1,keepdim=True)
    b=torch.full((len(m),len(c)),1/len(c),device='cuda')
    u,v=a,b
    for i in range(60):
        up=((a/(k*v[:,None,:]).sum(2).clamp_min(1e-30))**(2/3))
        vp=((b/(k*up[:,:,None]).sum(1).clamp_min(1e-30))**(2/3))
        if i==59:
            err=torch.maximum((u-up).abs().max(),(v-vp).abs().max())
        u,v=up,vp
    plan=k*u[:,:,None]*v[:,None]
    prob=plan/plan.sum(2,keepdim=True).clamp_min(1e-30)
    return prob[mi],err
def transport(mode):
    import torch.nn.functional as F
    a=np.load('axis.npz')
    z=np.load('coords.npy')
    y=np.load('observed.npy',mmap_mode='r')
    g,b=a['gem'],a['pert']
    assert z.shape==(len(g),22) and np.isfinite(z).all()
    out=np.lib.format.open_memmap(mode+'.tmp',mode='w+',dtype='f4',shape=y.shape)
    ok=np.zeros(len(b),bool)
    err=[]
    for lane in (range(1,49) if mode=='W' else [0]):
        mask=(g==lane) if lane else np.ones(len(g),bool)
        keep=np.flatnonzero(mask&(b<0))
        r=np.flatnonzero(mask&(b>=0))
        x=_whiten_on_controls(np.concatenate((z[keep],z[r])),np.arange(len(keep)+len(r))<len(keep),ridge=1e-4)
        c,t=x[:len(keep)],x[len(keep):]
        ctrl=torch.tensor(y[keep],device='cuda')
        if mode=='M':
            hot=F.one_hot(torch.tensor(g[keep].astype('int64'),device='cuda')-1,48).float()
            mu=(hot.T@ctrl)/hot.sum(0)[:,None]
        seq=np.argsort(b[r],kind='stable')
        bags=sorted(np.split(seq,np.where(np.diff(b[r][seq]))[0]+1),key=len)
        j=0
        while j<len(bags):
            end=min(len(bags),j+128)
            while end-j>1 and (end-j)*len(bags[end-1])*len(c)>5500000:end-=1
            part=bags[j:end]
            j=end
            arr=np.full((len(part),len(part[-1])),-1,np.int64)
            for k,v in enumerate(part):arr[k,:len(v)]=v
            prob,e=match(c,t[arr],arr>=0,arr)
            err.append(e)
            ix=r[np.concatenate(part)]
            assert not ok[ix].any()
            ok[ix]=True
            ref=(prob@hot)@mu if mode=='M' else prob@ctrl
            if mode=="M":
                check=prob@ctrl
                measured=torch.tensor(y[ix],device='cuda')-check
                observed.extend(v.mean(0).cpu() for v in measured.split(list(map(len,part))))
                labels.extend(b[r[v[0]]] for v in part)
            assert torch.isfinite(ref).all() and (prob.sum(1)-1).abs().max()<1e-5
            out[ix]=ref.cpu().numpy()
        print('lane',lane,'max scaling update',float(torch.stack(err).max()))
    assert np.array_equal(ok,b>=0)
    assert torch.stack(err).max()<1e-5
    if mode=='M':
        d=torch.load('corrected/work/sensitivity/independent/response_data.pt',weights_only=True,map_location='cpu',mmap=True)['data']
        delta=(torch.stack(observed)-d['response_deltas'][labels]).abs()
        print('O replay error',delta.max().item(),delta.mean().item())
        assert delta.max()<1e-5
    out.flush()
    Path(mode+'.tmp').rename(mode+'.npy')
observed=[];labels=[]
transport(sys.argv[1])
