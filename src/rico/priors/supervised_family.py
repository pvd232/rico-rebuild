"""FIT-only source-decomposable ridge coordinates for biological priors.

Input blocks share canonical gene rows. Observed FIT targets define the output
frame; no query outcomes enter centering, scaling or coefficient fitting.
"""
import torch
from rico.domain.shared_program.serialization import tensor_sha256


def fit_grouped(blocks,rows,target,penalties):
    tensors=[];widths={}
    for name,raw in blocks.items():
        v=torch.as_tensor(raw,device='cuda',dtype=torch.float64);std=v[rows].std(0,unbiased=False)
        floor=max(1e-6,.01*float(std.square().mean().sqrt())) if std.max()>0 else 1.
        v=(v-v[rows].mean(0))/std.clamp_min(floor);tensors.append(v);widths[name]=v.shape[1]
    x=torch.cat(tensors,1);mu=x[rows].mean(0);x=x-mu;support=x[rows]
    penalty=torch.cat([torch.full((widths[n],),100000.*penalties[n],device='cuda',dtype=torch.float64) for n in blocks])
    k=(support/penalty)@support.T;k=(k+k.T)*.5;k.diagonal().add_(1.)
    y=target.double();ym=y.mean(0);dual=torch.cholesky_solve(y-ym,torch.linalg.cholesky(k))
    beta=(support.T@dual)/penalty[:,None];pred=x@beta+ym
    pm=pred[rows].mean(0);sd=pred[rows].std(0,unbiased=False).clamp_min(1e-6)
    full=((pred-pm)/sd).float();parts={};at=0
    for name,width in widths.items():
        val=x[:,at:at+width]@beta[at:at+width];at+=width
        parts[name]=((val-val[rows].mean(0))/sd).float()
    torch.testing.assert_close(sum(parts.values()),full,rtol=1e-4,atol=5e-5)
    return full,parts,dict(widths=widths,penalties=penalties,fit_only=True,standardization='FIT columns; 1% block RMS floor',precision='float64',operator_sha256=tensor_sha256(beta))

