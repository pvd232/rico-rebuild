"""Student-only reconstruction from the current batch's visible FIT subgraph."""

import os
from pathlib import Path
from typing import Protocol, override

import torch
from torch import Tensor, nn
from torch.nn import functional as F

FIT = 1703


class LinkModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.direct = nn.Linear(8, 32)
        self.messages = nn.Linear(7, 32, bias=False)
        self.out = nn.Sequential(
            nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1)
        )

    @override
    def forward(self, y: Tensor, phys: Tensor, cos: Tensor) -> Tensor:
        degree = y.gt(0).float().sum(0).log1p().expand_as(cos)
        direct = torch.cat((degree[None], 5 * cos[None], phys), 0)
        adj = torch.cat((cos[None].pow(4), phys), 0)
        adj = adj / adj.sum(2, keepdim=True).clamp_min(1e-12)
        msg = (100 * (adj @ y)).log1p()
        return self.out(
            self.direct(direct.movedim(0, 2)) + self.messages(msg.movedim(0, 2))
        ).squeeze(2)


class Student(Protocol):
    """Training and replay fields on the adapted response predictor."""

    step_weight: Tensor
    links: LinkModel
    condition: str
    variant: str
    priors: dict[str, Tensor]
    codes: Tensor
    edge_logits: Tensor
    link_target: Tensor
    mask_checked: bool
    eval_logits: Tensor
    oracle: Tensor
    missing: dict[str, Tensor]


def attach(model: Student, params: list[nn.Parameter], seed: int) -> None:
    device = model.step_weight.device
    with torch.random.fork_rng(devices=[device]):
        torch.manual_seed(seed + 120)
        model.links = LinkModel().to(device)
    params.extend(model.links.parameters())
    model.condition = os.environ["CONDITION"]
    assert model.condition in ("zero", "response", "joint")
    model.variant = "cold"
    model.priors = torch.load(
        Path(os.environ["BASE"]) / "train.pt", map_location=device, weights_only=True
    )
    model.codes = torch.randn(
        (FIT, 112), generator=torch.Generator().manual_seed(1221)
    ).to(device)


def estimate(
    model: Student, q: Tensor, v: Tensor, visible: Tensor
) -> tuple[Tensor, Tensor]:
    # All STRING-dependent operations receive the induced visible subgraph only.
    p = model.priors["p"][:, q][:, :, v]
    c = model.priors["cos"][q][:, v]
    support = (c.amax(1) > 0) | p.any(0).any(1)
    logits = model.links(visible, p, c)
    weights = F.normalize(logits.softmax(1), dim=1)
    return logits, (weights @ model.codes[v]) * support[:, None]


def training_inputs(
    model: Student, features: Tensor, rows: Tensor, hidden: Tensor
) -> Tensor:
    q = hidden.nonzero().flatten()
    v = (~hidden).nonzero().flatten()
    assert len(q) == 341 and len(v) == 1362
    torch.ops.aten._assert_async.msg(hidden[rows].all(), "Query not hidden")
    y = model.priors["y"]
    visible = y[v][:, v]
    bank = F.normalize(visible, dim=1) @ model.codes[v]
    block = features.new_zeros((FIT, 112)).index_copy(0, v, bank)
    # The complete batch, including auxiliary full-gene reconstruction, shares this mask.
    if model.condition != "zero":
        logits, est = estimate(model, q, v, visible)
        block = block.index_copy(0, q, est)
        model.edge_logits = logits
        model.link_target = F.normalize((y[q][:, v] > 0).float(), p=1, dim=1)
        if not hasattr(model, "mask_checked"):
            poison = y.clone()
            poison[q] = torch.nan
            poison[:, q] = torch.nan
            with torch.no_grad():
                alt = poison[v][:, v]
                assert torch.equal(alt, visible)
                assert torch.equal(estimate(model, q, v, alt)[0], logits)
            model.mask_checked = True
            print("MASK_CHECK", len(q), len(v))
    return torch.cat((features[:, :256], block, features[:, 368:]), 1)


def supervise(
    model: Student, total: Tensor, task: Tensor, epoch: int, batch: int
) -> tuple[Tensor, Tensor]:
    if model.condition == "zero":
        return total, total.new_zeros(())
    logits = model.edge_logits
    target = model.link_target
    aux = -(target * logits.log_softmax(1)).sum() / target.any(1).sum().clamp_min(1)
    if batch == 1 and epoch in (1, 2, 8, 16):
        w = model.links.messages.weight
        g = torch.autograd.grad(task, w, retain_graph=True)[0]
        a = torch.autograd.grad(aux, w, retain_graph=True)[0]
        assert (
            torch.isfinite(g).all()
            and torch.isfinite(a).all()
            and min(float(g.norm()), float(a.norm())) > 0
        )
        print(
            "JOINT_GRAD",
            epoch,
            float(g.norm()),
            float(a.norm()),
            float(F.cosine_similarity(g.flatten(), a.flatten(), dim=0)),
        )
    return total + (0.05 if model.condition == "joint" else 0.0) * aux, aux


def inputs(model: Student, features: Tensor, split: str) -> Tensor:
    y = model.priors["y"]
    if split == "fit":
        block = F.normalize(y, dim=1) @ model.codes
    else:
        lo, hi = {"tune": (1703, 1785), "hold": (1785, 2057)}[split]
        q = torch.arange(lo, hi, device=y.device)
        v = torch.arange(FIT, device=y.device)
        if model.condition == "zero":
            logits = y.new_zeros((len(q), FIT))
            block = y.new_zeros((len(q), 112))
        else:
            logits, block = estimate(model, q, v, y)
        model.eval_logits = logits
        if model.variant == "zero":
            block = torch.zeros_like(block)
        elif model.variant == "observed":
            obs = model.oracle[lo - FIT : hi - FIT]
            block = torch.where(
                obs.any(1, keepdim=True), F.normalize(obs, dim=1) @ model.codes, block
            )
        elif model.variant == "shuffled":
            block = block.roll(1, 0)
        elif model.variant.startswith("swap"):
            idx = model.missing[split]
            block = block.index_copy(0, idx, block[idx].roll(int(model.variant[4:]), 0))
        else:
            assert model.variant == "cold"
    return torch.cat((features[:, :256], block, features[:, 368:]), 1)
