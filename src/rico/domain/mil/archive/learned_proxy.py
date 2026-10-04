"""Response-supervised donor similarity from the outcome-free biological graph.

One full gene-by-FIT kernel per objective. Query exclusion uses exact
leave-one-out sufficient-statistic algebra (up to floating-point rounding),
without a query-by-gene-by-donor attention tensor.
"""
import torch
from torch import nn
from torch.nn import functional as F


class GraphProxyHead(nn.Module):
    def __init__(self, width, device):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(width,128,device=device),nn.SiLU(),
                                    nn.Linear(128,64,device=device))

    def forward(self, genes, fit_roots):
        embedding = F.normalize(self.layers(genes),dim=1)
        return (embedding @ embedding[fit_roots].T) / .18


def statistics(episodes, hidden=None):
    """Masked donors are zeroed before multiplication, including their values."""
    ep=episodes;key=None if hidden is None else id(hidden)
    if key not in ep.learned_proxy_cache:
        logits=ep.learned_proxy_logits
        if hidden is not None:
            torch._assert_async((~hidden).any(),'No eligible proxy donors')
            logits=logits.masked_fill(hidden[None],-torch.inf)
        weights=(logits-logits.detach().amax(1,keepdim=True)).exp()
        values=ep.values if hidden is None else ep.values.masked_fill(hidden[:,None],0.)
        ep.learned_proxy_cache[key]=(weights,weights@values,weights.sum(1,keepdim=True),values)
    return ep.learned_proxy_cache[key]


def dense_proxy(episodes, genes, query_rows, hidden=None):
    """Each requested gene's proxy excludes its owning query and hidden donors."""
    weights,numerator,denominator,values=statistics(episodes,hidden)
    qr=query_rows.clamp_min(0)
    excluded=weights[genes,qr]*(query_rows>=0)
    if hidden is not None:
        # A hidden query already has exactly zero weight.
        excluded=excluded.masked_fill(hidden[qr],0.)
    divisor=denominator[genes]-excluded[:,None]
    torch._assert_async((divisor>0).all(),'No eligible donor after query exclusion')
    return (numerator[genes]-excluded[:,None]*values[qr])/divisor


def reconstruction(episodes, hidden):
    """Mean response64 error on every hidden FIT row, with all hidden rows excluded."""
    ep=episodes;rows=torch.where(hidden)[0];genes=ep.roots['fit'][rows]
    if hasattr(ep,'learned_proxy_logits'):
        _,numerator,denominator,_=statistics(ep,hidden)
        prediction=numerator[genes]/denominator[genes]
    else:
        top=ep.similarity[genes].masked_fill(hidden[None],-torch.inf).topk(16,dim=1)
        prediction=(top.values.div(.18).softmax(1)[...,None]*ep.values[top.indices]).sum(1)
    target=ep.values[rows].detach()
    mse=(prediction-target).square().mean()
    eligible_mean=ep.values[~hidden].mean(0)
    null_mse=(target-eligible_mean).square().mean()
    return mse,null_mse
