"""Separate post-fit experiment. Only the archived model adapter imports RICO."""
import torch
from torch.nn.functional import normalize
from plan import P, schedule

@torch.no_grad()
def target(y, k=96):
    if not torch.isfinite(y).all() or not (y.norm(dim=1)>0).all():
        raise ValueError("invalid FIT response")
    unit = normalize(y.float(),dim=1)
    values, idx = (unit @ unit.T).fill_diagonal_(-torch.inf).topk(k+1,dim=1)
    if (values[:,k-1]==values[:,k]).any():
        # Canonical FIT index resolves equal scores at the truncation boundary.
        sim=(unit@unit.T).fill_diagonal_(-torch.inf)
        idx=sim.argsort(dim=1,descending=True,stable=True)
        values=sim.gather(1,idx)
    return idx[:,:k], (values[:,:k]/P["teacher"]["temperature"]).softmax(1)

def ce(z, rows, teacher):
    ids, probs = teacher
    v=normalize((z-z.mean(0))/z.std(0,unbiased=False).clamp_min(1e-6),dim=1)
    logits=(v[rows] @ v.T / P["student_temperature"]).scatter(1,rows[:,None],-torch.inf)
    logp=logits.log_softmax(1).gather(1,ids[rows])
    return -(probs[rows]*logp).sum(1).mean()

def allowlist(model, arm):
    spec=P["arms"][arm]
    model.eval().requires_grad_(False)
    model.zero_grad(set_to_none=True)
    groups={"W":[],"G":[]}
    if "W" in spec["train"]:
        groups["W"].append(model.step_weight)
    if "G" in spec["train"]:
        assert len(model.core.layers)==2
        for layer in model.core.layers:
            ops=list(layer.messages.values())
            assert len(ops)==len(model.core.active)==12
            for op,active in zip(ops,model.core.active,strict=True):
                if active:
                    groups["G"].extend([op.source.weight,op.target.weight,op.value.weight,op.attention])
    ids=[id(x) for v in groups.values() for x in v]
    assert len(ids)==len(set(ids))
    for values in groups.values():
        for p in values:
            p.requires_grad_(True)
    names=[k for k,p in model.named_parameters() if p.requires_grad]
    assert len(names)==len(ids)
    return groups,names

def graph_bank(model,env,hidden):
    from arm.raw_fit import features
    from rico.domain.mil.inference import prepare
    ep=env.episodes
    assert model.dynamic_proxy and model.core.episode is ep
    graph=prepare(ep,ep.roots["fit"],hidden)
    assert graph["hidden"] is hidden and "packs" not in graph
    identity=features(model,env,"fit")
    z=model.query(identity,graph)
    assert z.shape==(len(hidden),128)
    return z

def objective(model, env, arm, rows, mask, teacher, bank=graph_bank):
    if not mask[rows].all() or len(rows.unique())!=len(rows):
        raise ValueError("all anchors must be distinct and hidden")
    spec=P["arms"][arm]
    terms={}
    if spec["annotation_CE"]:
        terms["annotation_CE"]=ce(model.step_x[:len(mask)] @ model.step_weight,rows,teacher)
    if spec["query_CE"]:
        terms["query_CE"]=ce(bank(model,env,mask),rows,teacher)
    if not terms:
        raise ValueError("replay only")
    return sum(spec[k]*v for k,v in terms.items()),terms

def optimizer(groups):
    cfg=P["optimizer"]
    buckets=[dict(params=v,weight_decay=cfg["graph_weight_decay" if k=="G" else "weight_decay"]) for k,v in groups.items() if v]
    return torch.optim.AdamW(buckets,lr=cfg["lr"],betas=tuple(cfg["betas"]),eps=cfg["eps"],foreach=False)

@torch.enable_grad()
def continue_fit(model,env,arm,seed,teacher,log):
    """Input is a fresh W0 or W180 model chosen by the work order."""
    groups,names=allowlist(model,arm)
    if not names:
        return names
    params=[p for g in groups.values() for p in g]
    inactive=model.step_x[:P["fit"]].abs().amax(0)==0
    assert inactive.sum()==403 and not model.step_weight[inactive].count_nonzero()
    opt=optimizer(groups)
    model.core.checkpoint_graph=True
    dev=model.step_weight.device
    batches=list(schedule(P["fit"],seed,P["steps"],P["anchors"],P["hidden"]))
    anchors=torch.tensor([x for x,_ in batches],device=dev)
    hidden=torch.zeros(P["steps"],P["fit"],dtype=torch.bool,device=dev)
    hidden.scatter_(1,torch.tensor([h for _,h in batches],device=dev),True)
    for step,(rows,mask) in enumerate(zip(anchors,hidden,strict=True),1):
        opt.zero_grad(set_to_none=True)
        value,terms=objective(model,env,arm,rows,mask,teacher)
        if not torch.isfinite(value):
            raise FloatingPointError(step)
        value.backward()
        norms={}
        for group,block in groups.items():
            if block:
                parts=[p.grad.norm() for p in block if p.grad is not None]
                if not parts or not (torch.stack(parts).norm()>0):
                    raise RuntimeError(f"missing gradient at step {step} for {group}")
                norms[group]=float(torch.stack(parts).norm())
        before=[p.detach().clone() for p in params]
        raw=torch.nn.utils.clip_grad_norm_(params,P["optimizer"]["global_clip"],error_if_nonfinite=True)
        opt.step()
        if model.step_weight[inactive].count_nonzero():
            raise RuntimeError("unsupported annotation updated")
        movement=torch.stack([(p.detach()-old).norm() for p,old in zip(params,before,strict=True)]).norm()
        if not torch.isfinite(movement) or not movement>0:
            raise RuntimeError("invalid parameter movement")
        log.append(dict(step=step,loss=value.item(),grad=norms,preclip=raw.item(),
                        movement=movement.item(),**{k:v.item() for k,v in terms.items()}))
    model.core.checkpoint_graph=False
    return names
