"""Mask perturbation checks at the actual archived graph boundary."""
from unittest.mock import patch
import torch
from fit import graph_bank, ce, allowlist
from plan import schedule

@torch.enable_grad()
def preflight(model,env,seed,t):
    ep=env.episodes
    original=ep.values
    device=original.device
    assert original.shape[0]==1703
    groups,_=allowlist(model,'J')
    params=groups['W']+groups['G']
    model.core.checkpoint_graph=True
    rows,hidden=next(schedule(1703,seed))
    mask=torch.zeros(1703,dtype=torch.bool,device=device)
    mask[hidden]=True
    rows=torch.tensor(rows,device=device)
    visible=int((~mask).nonzero()[0].item())
    def capture(packed,proxies):
        # ep.prepare reads the seed table. The dynamic helper reads ep.values.
        prepare=ep.prepare
        def override(roots,hidden=None,values=None):
            assert values is None and hidden is mask
            return prepare(roots,hidden,packed)
        with patch.object(ep,'prepare',override),patch.object(ep,'values',proxies):
            z=graph_bank(model,env,mask)
            value=ce(z,rows,t)
            grad=torch.autograd.grad(value,params,allow_unused=True)
            return z.detach(),value.detach(),[None if v is None else v.detach() for v in grad]
    def equal(u,v):
        for a,b in zip([*u[:2],*u[2]],[*v[:2],*v[2]],strict=True):
            if a is None or b is None:assert a is b
            else:torch.testing.assert_close(a,b,rtol=0,atol=0)
    base=capture(original,original)
    hidden_change=original.clone()
    hidden_change[mask]+=17
    equal(base,capture(hidden_change,original))
    equal(base,capture(original,hidden_change))
    own=original.clone()
    own[visible]+=17
    changed=capture(own,own)
    torch.testing.assert_close(base[0][visible],changed[0][visible],rtol=0,atol=0)
    # Positive control ensures the perturbation actually reached a graph.
    seen=original.clone()
    seen[~mask]+=7
    assert not torch.equal(base[0],capture(seen,seen)[0])
    equal(base,capture(original,original))
    model.core.checkpoint_graph=False
    model.requires_grad_(False)
    return dict(hidden=len(hidden),own_root=visible,packed=True,proxy=True,visible=True,repeat=True)
