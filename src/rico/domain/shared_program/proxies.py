"""Canonical donor-proxy refresh on the prepared response graph."""
import torch


def proxy_pack(episodes, pack, roots, hidden=None):
    """Refresh only numerical proxy fields; preserve the compiled graph topology."""
    ep=episodes;pack=dict(pack);nodes=pack['nodes']
    gp=torch.where(nodes<ep.gene_count)[0];gn=nodes[gp]
    qr=ep.row[roots][pack['owner'][gp]]
    if hasattr(ep,'learned_proxy_logits'):
        from .archive.learned_proxy import dense_proxy
        proxy=dense_proxy(ep,gn,qr,hidden)
    else:
        key=None if hidden is None else id(hidden)
        if key not in ep.biological_top:
            ep.biological_top[key]=ep.similarity.masked_fill(hidden[None],-torch.inf).topk(17,dim=-1)
        top=ep.biological_top[key]
        candidates,logits=top.indices[gn],top.values[gn]
        valid=(candidates!=qr[:,None]) | (qr[:,None]<0)
        position=torch.arange(17,device=nodes.device).expand_as(candidates)
        choice=position.masked_fill(~valid,18).topk(16,largest=False,sorted=True).indices
        donors=candidates.gather(1,choice);logits=logits.gather(1,choice)
        torch._assert_async(torch.isfinite(logits).all(),'Insufficient eligible biological proxy donors')
        torch._assert_async(~((donors==qr[:,None]) & (qr[:,None]>=0)).any(),'Query entered biological proxies')
        if hidden is not None:torch._assert_async(~hidden[donors].any(),'Hidden donor entered biological proxies')
        proxy=(logits.div(.18).softmax(1)[...,None]*ep.values[donors]).sum(1)
    row=ep.row[gn];observed=(row>=0)&(row!=qr)
    if hidden is not None:observed=observed & ~hidden[row.clamp_min(0)]
    seed=ep.values.new_zeros(len(nodes),64)
    seed[gp]=torch.where(observed[:,None],ep.values[row.clamp_min(0)],proxy)
    text=torch.zeros_like(seed);text[gp]=ep.text[gn]*(~observed)[:,None]
    pack.update(seed=seed,text=text)
    return pack
