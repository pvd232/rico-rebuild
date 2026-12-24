"""Single-change P7 router experiments, with support-aware vectorized routing."""

import math
import os
from pathlib import Path
from typing import Protocol

import torch
from torch import Tensor, nn
from torch.nn import functional as F

ARMS = (
    "p7",
    "fixed",
    "competitive",
    "null",
    "evidence",
    "dropout",
    "residual",
    "cross",
    "decorrelate",
)


class Activity(Protocol):
    gate: nn.Sequential
    training: bool
    p8_penalty: Tensor
    p8_density: Tensor


def gram(fields: Tensor) -> Tensor:
    features = F.normalize(fields.transpose(1, 2), dim=2, eps=1e-6)
    return torch.bmm(features, features.transpose(1, 2))


def penalty(fields: Tensor, active: Tensor) -> Tensor:
    pairs = (active[:, :, None] & active[:, None, :]).triu(1)
    return (gram(fields).square() * pairs).sum() / pairs.sum().clamp_min(1)


def mix(kind: str, scores: Tensor, active: Tensor, fields: Tensor) -> Tensor:
    n = active.sum(1, keepdim=True).to(scores.dtype)
    centered = scores - math.log(9.0)
    if kind == "fixed":
        return scores * 0 + 0.9
    if kind == "residual":
        return 0.9 + 0.1 * centered.tanh()
    if kind in ("competitive", "null"):
        logits = centered.masked_fill(~active, -1e9)
        if kind == "null":
            null = (n.clamp_min(1) / 9).log()
            return n * torch.cat((logits, null), dim=1).softmax(1)[:, :6]
        return (0.9 * n) * logits.softmax(1) * active
    if kind == "cross":
        attention = (
            (gram(fields.detach()) * 2)
            .masked_fill(~active[:, None, :], -1e9)
            .softmax(2)
        )
        scores = scores + torch.bmm(
            attention, (centered * active).unsqueeze(2)
        ).squeeze(2)
    return scores.sigmoid()


def route(layer: Activity, query: Tensor, rows: Tensor, fields: Tensor) -> Tensor:
    kind = os.environ["P8_ARM"]
    active = fields.detach().abs().amax(1) > 0
    if kind == "evidence":
        rms = fields.detach().square().mean(1).sqrt()
        query = torch.cat(
            (layer.gate[0](query), active.float(), rms, layer.p8_density[rows]), dim=1
        )
        logits = layer.gate[3](layer.gate[2](layer.gate[1](query)))
    else:
        logits = layer.gate(query)
    result = mix(kind, logits, active, fields)
    if layer.training and torch.is_grad_enabled():
        if kind == "decorrelate":
            layer.p8_penalty = penalty(fields, active)
        if kind == "dropout":
            from importlib import import_module

            step = import_module("placement.hooks").record["step"]
            rng = torch.Generator(device=query.device).manual_seed(800000 + step)
            u = torch.rand(result.shape, device=result.device, generator=rng)
            keep = (u >= 0.1) & active
            best = u.masked_fill(~active, -1).argmax(1, keepdim=True)
            keep = keep | (
                ~keep.any(1, keepdim=True)
                & torch.zeros_like(keep).scatter(1, best, True)
                & active
            )
            n = active.sum(1, keepdim=True).clamp_min(1)
            result = result * keep / (0.9 + 0.1**n / n)
    return result


def patch(mil: Path) -> None:
    kind = os.environ["P8_ARM"]
    if kind not in ARMS:
        raise ValueError(kind)
    if kind == "p7":
        return
    inf = mil / "inference.py"
    replace(
        inf,
        "gate = model.activity.gate(query).sigmoid()",
        "from rtx.p8_router import route\n    gate = route(model.activity, query, rows, activity)",
    )
    if kind == "evidence":
        replace(
            mil / "programs.py",
            "nn.init.constant_(self.gate[-1].bias, math.log(9.0))",
            """nn.init.constant_(self.gate[-1].bias, math.log(9.0))
        density = np.zeros((len(graph["hgnc_ids"]),6),dtype=np.float32)
        np.add.at(density,(graph["seed_query"],labels[graph["seed_node"]]),graph["seed_value"]!=0)
        self.register_buffer("p8_density",torch.as_tensor(np.log1p(density),device=basis.device),persistent=False)
        old = self.gate[1]
        with torch.random.fork_rng(devices=[basis.device.index or 0]):
            wide = nn.Linear(146,32,device=basis.device)
        with torch.no_grad():
            wide.weight.zero_()
            wide.weight[:,:128].copy_(old.weight)
            wide.bias.copy_(old.bias)
        self.gate[1] = wide""",
        )
    if kind == "decorrelate":
        replace(
            mil / "training.py",
            "        total.backward()",
            "        total = total + 0.001 * model.activity.p8_penalty\n        total.backward()",
        )


def replace(path: Path, before: str, after: str) -> None:
    text = path.read_text()
    if text.count(before) != 1:
        raise ValueError((path, before))
    updated = text.replace(before, after)
    compile(updated, str(path), "exec")
    path.write_text(updated)
