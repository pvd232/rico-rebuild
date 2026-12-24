"""Matched fixed-graph MIL experiments with separate auxiliary gradients.

Prepare the private arm package with this script, then run arm.raw_fit.
The main graph always uses the original annotation proxy. Only the auxiliary
loss recomputes neighbors from the student's current annotation projection.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

FIT = 1703
ARMS = ("aux256", "real256", "perm256")


def digest(tensor: Tensor) -> str:
    return hashlib.sha256(
        tensor.detach().cpu().contiguous().numpy().tobytes()
    ).hexdigest()


def shuffle_rows(p: Tensor) -> Tensor:
    """Rotate randomly ordered covered rows within exact nonzero-count strata.

    Leave singleton strata and uncovered rows in place. The seed is independent
    of the student seed. The resulting assignment is identical for all fits.
    """
    count = p.count_nonzero(dim=1)
    rng = torch.Generator().manual_seed(1221)
    order = torch.arange(len(p))
    for size in torch.unique(count[count > 0], sorted=True):
        ids = torch.where(count == size)[0]
        ids = ids[torch.randperm(len(ids), generator=rng)]
        order[ids] = ids.roll(1)
    assert torch.equal(count[order], count) and torch.equal(
        order.sort().values, torch.arange(len(p))
    )
    return order


@torch.no_grad()
def snapshot() -> tuple[Tensor, Tensor]:
    """Reconstruct direct, signed activities with untouched role initialization."""
    import os

    from rico.domain.mil.programs import ProcessProgramEncoder

    root = Path(os.environ["MIL_PRIORS"]).parent
    data = torch.load(
        root / "sensitivity/independent/response_data.pt",
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )["data"]
    graph = {k: np.asarray(v) for k, v in data["mechanism_graph"].items()}
    with torch.random.fork_rng(devices=[]):
        initial = ProcessProgramEncoder(graph, torch.zeros(5000, 128))
    rows = torch.cat([data["split_rows"][s] for s in ("fit", "tune", "hold")])
    assert torch.equal(rows, torch.arange(2057))
    p = torch.cat([initial.activities(q) for q in rows.split(64)])
    assert p.shape == (2057, 2981) and torch.isfinite(p).all()
    assert int((p[:FIT].abs().sum(1) > 0).sum()) == 1404
    return p, shuffle_rows(p[:FIT])


def head(seed: int, device: torch.device) -> nn.Parameter:
    """Bypass the global generator so all training noise stays paired."""
    generator = torch.Generator().manual_seed(69000 + seed)
    weights = torch.empty(256, 2981).uniform_(-1 / 16, 1 / 16, generator=generator)
    return nn.Parameter(weights.to(device))


def attach(
    model: nn.Module, seed: int, arm: str, optimizer: torch.optim.Optimizer | None
) -> None:
    """Keep the head in the training checkpoint for audit. Replay drops it."""
    assert arm in ARMS
    if arm == "aux256":
        return
    param = head(seed, next(model.parameters()).device)
    model.register_parameter("aux_process", param)
    if optimizer is not None:
        optimizer.add_param_group(
            dict(params=[param], multiplier=1.0, weight_decay=0.0)
        )


@torch.no_grad()
def setup(
    arm: str,
    device: torch.device,
    initial: Tensor,
    weight: Tensor,
    head_param: Tensor | None,
) -> Tensor | None:
    """Record exact input, permutation and initialization identities once."""
    p, order = snapshot()
    fit = p[:FIT]
    y = fit[order] if arm == "perm256" else fit
    covered = fit.abs().sum(1) > 0
    info = dict(
        arm=arm,
        fixed=digest(initial),
        encoder=digest(weight),
        activities=digest(fit),
        permutation=digest(order),
        head=digest(head_param) if head_param is not None else None,
        targets=digest(y) if head_param is not None else None,
        unmoved=int(((order == torch.arange(FIT)) & covered).sum()),
        unchanged=int(((fit == fit[order]).all(1) & covered).sum()),
        covered=int(covered.sum()),
        assignment=order.tolist(),
    )
    Path("../assignment.json").write_text(json.dumps(info))
    return y.to(device) if arm != "aux256" else None


def penalties(
    z: Tensor,
    rows: Tensor,
    hidden: Tensor,
    values: Tensor,
    targets: Tensor | None,
    head_param: Tensor | None,
) -> dict[str, Tensor]:
    """Use clean 256D codes, independent of the main graph's cached scores."""
    assert z.shape == (2057, 256) and values.shape == (FIT, 64)
    fit = z[:FIT]
    unit = F.normalize(
        (fit - fit.mean(0)) / fit.std(0, unbiased=False).clamp_min(1e-6), dim=1
    )
    score = (unit[rows] @ unit.T).masked_fill(hidden[None], -torch.inf)
    logits, ids = score.topk(16, dim=1)
    safe = hidden[rows].all() & torch.isfinite(logits).all() & ~hidden[ids].any()
    torch.ops.aten._assert_async.msg(safe, "Ineligible masked reconstruction donor")
    value = values.detach().float()
    estimate = ((logits / 0.18).softmax(-1)[..., None] * value[ids]).sum(1)
    terms = {
        "masked_proxy": (estimate - value[rows]).square().mean()
        / value.square().mean().clamp_min(1e-12)
    }
    if targets is not None:
        assert head_param is not None and not targets.requires_grad
        target = targets[rows]
        valid = target.abs().sum(1) > 0
        loss = 1 - F.cosine_similarity(fit[rows] @ head_param, target, dim=1)
        terms["process_cosine"] = (loss * valid).sum() / valid.sum().clamp_min(1)
    return terms


def audit(epoch: int, terms: dict[str, Tensor], weight: Tensor) -> None:
    """Inspect gradients on the common weights once per epoch before clipping."""
    grads = {
        k: torch.autograd.grad(v, weight, retain_graph=True)[0].detach().flatten()
        for k, v in terms.items()
    }
    for g in grads.values():
        assert torch.isfinite(g).all() and g.norm() > 0
    norms = {k: float(g.norm()) for k, g in grads.items()}
    angles = {
        a + "_" + b: float(F.cosine_similarity(g, h, dim=0))
        for a, g in grads.items()
        for b, h in grads.items()
        if a < b
    }
    with Path("../gradients.jsonl").open("a") as f:
        print(json.dumps(dict(epoch=epoch, norms=norms, cosine=angles)), file=f)
    print("SHARED_GRAD", epoch, norms, flush=True)


def prepare(out: Path) -> None:
    """Apply checked changes to the existing wide drivers in a private copy."""
    from . import wide

    wide.prepare(out)
    runner = out / "raw_fit.py"
    text = runner.read_text()
    text = text.replace(
        '    "learn256",', '    "aux256","real256","perm256",\n    "learn256",'
    )
    text = text.replace(
        "def identity(model:",
        """    from arm.shared import attach as process_attach
    process_attach(model,seed,arm,optimizer)


def identity(model:""",
    )
    addition = """    from arm.shared import setup
    initial=env.episodes.similarity
    assert not initial.requires_grad and not hasattr(model.core,"step_similarity")
    fixed_copy=initial.clone()
    process_target=setup(os.environ["MIL_ARM"],initial.device,initial,model.step_weight,getattr(model,"aux_process",None))
    model.register_buffer("process_target",process_target,persistent=False)
    model.register_buffer("frozen_snapshot",fixed_copy,persistent=False)
"""
    loss = """        from arm.shared import penalties,audit
        assert not hasattr(model.core,"step_similarity")
        extra=penalties(steps.identity(model),rows,hidden,env.episodes.values,model.process_target,getattr(model,"aux_process",None))
        weighted={k:v*(0.1 if k=="masked_proxy" else 0.01) for k,v in extra.items()}
        if batch_number==1:
            assert torch.equal(model.frozen_snapshot,env.episodes.similarity)
            audit(epoch,{"mil":total,**weighted},model.step_weight)
        parts={**parts,**extra}
        total=total+sum(weighted.values())
        total.backward()
        if batch_number==1 and hasattr(model,"aux_process"):
            assert model.aux_process.grad is not None and model.aux_process.grad.norm()>0"""
    anchor = '    if arm == "mask256":'
    assert text.count(anchor) == 1
    text = text.replace(
        anchor,
        f"""    if arm in ("aux256","real256","perm256"):
        substitute(t, "    best, selected_epoch = -float(\\"inf\\"), None", {addition!r} + '    best, selected_epoch = -float("inf"), None')
        substitute(t, "        total.backward()", {loss!r})
        hashes["shared"] = digest(Path(__file__).with_name("shared.py"))
"""
        + anchor,
    )
    assert text.count("process_attach(model,seed,arm,optimizer)") == 1
    compile(text, str(runner), "exec")
    runner.write_text(text)
    score = out / "raw_score.py"
    text = score.read_text().replace('ROOT = Path("wide")', 'ROOT = Path("shared")')
    anchor = '        model.load_state_dict(ck["model"], strict=True)'
    assert text.count(anchor) == 1
    text = text.replace(
        anchor,
        anchor
        + """
        if hasattr(model,"aux_process"):
            delattr(model,"aux_process")""",
    )
    compile(text, str(score), "exec")
    score.write_text(text)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
