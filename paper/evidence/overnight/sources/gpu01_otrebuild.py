from __future__ import annotations
import torch, numpy as np, hashlib, json,sys,os
from pathlib import Path
from types import SimpleNamespace
from torch.nn import functional as F
def ResponseGeometryConfig():return SimpleNamespace(frame_width=256,basis_width=128,cell_width=64,anchor_width=128,farthest_cells=192,family_width=64,family_whiten=True)
def tensor_sha256(t):return hashlib.sha256(t.contiguous().cpu().numpy().tobytes()).hexdigest()
def digest(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
@torch.no_grad()
def fit_projection(
    values: torch.Tensor, width: int, *, center: bool, whiten: bool
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Fit one signed SVD frame using only the supplied FIT matrix."""
    mean = (
        values.mean(0, keepdim=True) if center else values.new_zeros(1, values.shape[1])
    )
    _, singular, right = torch.linalg.svd((values - mean).double(), full_matrices=False)
    projection = right[:width].T.float()
    if whiten:
        projection = projection / singular[:width].float().clamp_min(1e-6)[None]
    pivot = projection.abs().argmax(0)
    sign = projection[pivot, torch.arange(width, device=values.device)].sign()
    projection *= torch.where(sign == 0, torch.ones_like(sign), sign)[None]
    return (values - mean) @ projection, {"projection": projection, "mean": mean}


@torch.no_grad()
def fit_response_basis(
    responses: torch.Tensor, config: ResponseGeometryConfig = ResponseGeometryConfig()
) -> torch.Tensor:
    """Build the QR frame from FIT perturbation means and retain its leading directions."""
    if responses.ndim != 2 or min(responses.shape) < config.frame_width:
        raise ValueError(
            f"Response basis requires at least {config.frame_width} FIT rows and genes"
        )
    responses = responses.float()
    values, left = torch.linalg.eigh(responses @ responses.T)
    initial = (responses.T @ left[:, -config.frame_width :]) / values[
        -config.frame_width :
    ].clamp_min(1e-10).sqrt()[None]
    basis, triangular = torch.linalg.qr(initial.flip(1).contiguous(), mode="reduced")
    basis *= torch.where(triangular.diag() < 0, -1.0, 1.0)[None]
    return basis[:, : config.basis_width].contiguous()



def geometry(response,counts,project,subtraction):
    config=ResponseGeometryConfig()
    device='cuda'
    basis = fit_response_basis(response, config)
    memory = response @ basis
    family, family_frame = fit_projection(
        memory, config.family_width, center=True, whiten=config.family_whiten
    )
    target, response_frame = fit_projection(
        memory, config.cell_width, center=False, whiten=False
    )
    standardized = (memory - memory.mean(0)) / memory.std(0, unbiased=False).clamp_min(
        1e-6
    )

    anchor,anchor_frame=fit_projection(standardized,128,center=False,whiten=False)
    offsets=np.r_[0,counts.cumsum()]
    projected=project(basis,basis @ response_frame['projection'])
    if not torch.isfinite(projected).all():
        raise ValueError("FIT cell projections must be finite")
    mean = projected.mean(0)
    std = projected.std(0, unbiased=False).clamp_min(1e-6)
    values = (projected - mean) / std
    owner = torch.repeat_interleave(
        torch.arange(len(counts), device=device), torch.as_tensor(counts, device=device)
    )
    sums = projected.new_zeros(len(counts), projected.shape[1]).index_add_(
        0, owner, projected
    )
    squares = torch.zeros_like(sums).index_add_(0, owner, projected.square())
    count = torch.as_tensor(counts, device=device).float()[:, None]
    means = sums / count
    variance = (
        (squares - count * means.square()) / (count - 1).clamp_min(1)
    ).clamp_min(0)
    signal = means.square().sum(1)
    noise = (variance / count).sum(1)
    reliability = ((signal - noise).clamp_min(0) / signal.clamp_min(1e-12)).float()
    geometry = (projected / std).cpu().numpy()
    farthest = {}
    for index, (lo, hi) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
        group = geometry[lo:hi]
        radius = np.square(group - group.mean(0)).sum(1)
        farthest[index] = np.sort(
            np.argsort(-radius, kind="stable")[: min(config.farthest_cells, len(group))]
            + lo
        )
    state: dict[str, torch.Tensor | dict[str, torch.Tensor] | str] = {
        "control_subtraction": subtraction,
        "basis": basis,
        "encoder": basis.clone(),
        "basis_sha256": tensor_sha256(basis),
        "memory": memory,
        "family_target": family,
        "family_frame": family_frame,
        "response_target": target,
        "response_frame": response_frame,
        "anchor_target": anchor,
        "anchor_frame": anchor_frame,
        "anchors": F.normalize(anchor, dim=1),
        # Only the graph shares its 64 channels with GenePT. Keep cell bags
        # at their fitted width for the attention teacher.
        "graph_values": F.pad(
            (target - target.mean(0)) / target.std(0, unbiased=False).clamp_min(1e-6),
            (0, 64 - target.shape[1]),
        ),
        "memory_mean": memory.mean(0),
        "memory_std": memory.std(0, unbiased=False).clamp_min(1e-6),
        "cell_mean": mean,
        "cell_std": std,
        "reliability_raw": reliability,
        "reliability": reliability / reliability.mean().clamp_min(1e-8),
        "farthest_sha256": tensor_sha256(
            torch.as_tensor(np.concatenate(list(farthest.values())))
        ),
    }

    return state,dict(values=values.cpu(),offsets=torch.from_numpy(offsets),farthest={i:torch.from_numpy(v) for i,v in farthest.items()})

def run(label,anchor,cap,draw):
 src=Path('corrected/work/sensitivity/independent')
 root=Path(label)
 dst=root/'work/sensitivity/independent'
 dst.mkdir(parents=True)
 for item in ('M','priors.npz','sensitivity/lib'):
    (root/'work'/item).symlink_to((Path('corrected/work')/item).resolve())
 def load(k):return torch.load(src/(k+'.pt'),weights_only=True,map_location='cpu',mmap=True)
 packet=load('response_data')
 d=packet['data']
 a=np.load('axis.npz')
 np.testing.assert_array_equal(a['names'],d['perturbations']['fit'])
 np.testing.assert_array_equal(a['gene'],d['gene_ids'])
 y=np.load('observed.npy',mmap_mode='r')
 gem,pert=a['gem'],a['pert']
 c=pert<0
 ctrl=y[c].astype('f8')
 mu=ctrl.mean(0)
 lane=np.stack([mu]+[ctrl[gem[c]==j].mean(0) for j in range(1,49)])
 assert np.isfinite(lane).all()
 rng=np.random.default_rng(draw)
 groups=[]
 for i in range(1703):
    r=np.flatnonzero(pert==i)
    if cap:
        b=gem[r]
        order=rng.permutation(len(r))
        t=np.empty(len(r))
        for j in np.unique(b):
            k=order[b[order]==j]
            t[k]=(np.arange(len(k))+rng.random(len(k)))/len(k)
        r=r[np.argsort(t)[:cap]]
    groups.append(r)
 n=np.array(list(map(len,groups)))
 assert min(n)>0
 np.savez(root/'subset.npz',rows=np.concatenate(groups),counts=n,draw=draw)
 print(label,n.sum(),n.min(),n.max())
 def blocks():
    for j in range(0,len(groups),24):
        g=groups[j:j+24]
        r=np.concatenate(g)
        x=torch.as_tensor(y[r],device='cuda')
        sizes=list(map(len,g))
        yield x,sizes,r
 means=[];resp=[]
 assert anchor in ['W','M']
 ref=np.load(anchor+'.npy',mmap_mode='r')
 lane=torch.tensor(lane,device='cuda',dtype=torch.float)
 def residual(x,r):return x-torch.as_tensor(ref[r],device='cuda')
 for x,sizes,r in blocks():
    means.extend(v.mean(0) for v in (x-lane[0]).split(sizes))
    resp.extend(v.mean(0) for v in residual(x,r).split(sizes))
 truth=torch.stack(means)
 response=torch.stack(resp)
 if not cap:
    err=(truth.cpu()-d['fit_truth']).abs()
    print('full global error',float(err.max()),float(err.std()),float(err.mean()))
    assert err.max()<1e-5
 def project(basis,proj):
    z=[];tr=[]
    q=torch.linalg.qr(basis.double()).Q
    signal=(truth.double()-(truth.double()@q)@q.T).square().sum(1)
    for x,sizes,r in blocks():
        z.append(residual(x,r)@proj)
        if min(n)>1:
            u=torch.cat([v-v.mean(0) for v in x.double().split(sizes)])
            e=(u-(u@q)@q.T).square().sum(1)
            tr.extend(v.sum() for v in e.split(sizes))
    w=(1-torch.stack(tr)/torch.as_tensor(n*(n-1),device='cuda')/signal).clamp(.05,1) if tr else torch.ones_like(signal)
    np.savez(root/'noise.npz',weight=w.float().cpu().numpy(),n=n,perts=a['names'])
    return torch.cat(z)
 state,pool=geometry(response,n,project,anchor)
 old=load('dependency')
 state={k:state[k].cpu() if torch.is_tensor(state[k]) else {j:v.cpu() for j,v in state[k].items()} if isinstance(state[k],dict) else state[k] for k in old if k!='shift'}
 assert all(not v.count_nonzero() for v in old['shift'].values())
 state['shift']=old['shift']
 d['episodes']['values']=state['graph_values']
 d['fit_truth']=truth.cpu()
 d['fit_loss_targets']=truth.cpu().clone()
 d['response_deltas']=response.cpu()
 centered=response-response.mean(0)
 d['normalized_responses']=(centered/centered.square().mean().sqrt()).cpu()
 m=json.loads((src/'manifest.json').read_text())
 for k,v in [('cell_pool',pool),('dependency',state),('response_data',packet)]:
    p=dst/(k+'.pt')
    torch.save(v,p)
    m['files'][k].update(sha256=digest(p),bytes=p.stat().st_size)
 (dst/'manifest.json').write_text(json.dumps(m,indent=2))
 print('READY',label)
if __name__=='__main__':run(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
