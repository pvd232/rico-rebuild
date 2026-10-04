"""FIT-only profiled ridge supervision of biological gene states.

The readout is solved at the current states and has no inference path into the
student. With the ridge penalty included, the envelope derivative through the
standardized features equals differentiation through the optimal solve.
"""
from contextlib import nullcontext
import torch
from torch.nn import functional as F


def profiled_ridge(features,targets,alpha=.01,*,differentiate_solve=False):
    if features.ndim!=2 or targets.ndim!=2 or len(features)!=len(targets) or alpha<=0:
        raise ValueError('Expected aligned FIT matrices and positive ridge penalty')
    targets=targets.detach()
    mean=features.mean(0);scale=features.std(0,unbiased=False).clamp_min(1e-6)
    z=(features-mean)/scale;target_mean=targets.mean(0);y=targets-target_mean
    with nullcontext() if differentiate_solve else torch.no_grad():
        gram=z.T@z+len(z)*alpha*torch.eye(z.shape[1],device=z.device,dtype=z.dtype)
        weight=torch.cholesky_solve(z.T@y,torch.linalg.cholesky(gram))
    prediction=z@weight+target_mean
    mse=(prediction-targets).square().mean()
    penalty=alpha*weight.square().sum()/targets.shape[1]
    return dict(total=mse+penalty,mse=mse,penalty=penalty,weight=weight,
                mean=mean,scale=scale,target_mean=target_mean)


def calibrate(task_loss,gene_loss,genes):
    task_grad=torch.autograd.grad(task_loss,genes,retain_graph=True)[0]
    gene_grad=torch.autograd.grad(gene_loss,genes,retain_graph=True)[0]
    task_norm=task_grad.norm();gene_norm=gene_grad.norm()
    if not bool(torch.isfinite(task_norm)&torch.isfinite(gene_norm)&(task_norm>0)&(gene_norm>0)):
        raise ValueError('Cannot calibrate direct gene supervision from zero/nonfinite gradients')
    return dict(weight=float((task_norm/gene_norm).detach()),task_gradient_norm=float(task_norm),
                gene_gradient_norm=float(gene_norm))


@torch.no_grad()
def evaluate_probe(model,env,state,truth,alpha):
    from rico.domain.shared_program.archive.biological import biological_environment
    with biological_environment(model,env):
        genes=model.core._unified_genes;roots=env.episodes.roots
        fit=profiled_ridge(genes[roots['fit']],env.episodes.values,alpha)
        value=((genes[roots['tune']]-fit['mean'])/fit['scale'])@fit['weight']+fit['target_mean']
    target=state['response_target'];mu=target.mean(0);sd=target.std(0,unbiased=False).clamp_min(1e-6)
    prediction=(value*sd+mu)@state['response_frame']['projection'].T@state['basis'].T+state['shift']['tune']
    p=prediction.double();t=truth.double()
    score=F.cosine_similarity(p-p.mean(1,keepdim=True),t-t.mean(1,keepdim=True),dim=1).mean()
    return dict(fit_mse=float(fit['mse']),fit_penalty=float(fit['penalty']),tune_PD=float(score))
