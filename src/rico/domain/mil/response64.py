"""Supervised two-step identity and the fixed off-basis correction for the MIL replay."""

from __future__ import annotations

from collections.abc import Mapping

import h5py
import numpy as np
import torch
from torch import Tensor, nn

from rico.files import FileSource, open_binary


def scaled(features: Tensor, count: int) -> Tensor:
    fit = features[:count]
    return (features - fit.mean(0)) / fit.std(0, unbiased=False).clamp_min(1e-6)


@torch.no_grad()
def initialize(x: Tensor, target: Tensor) -> tuple[Tensor, Tensor]:
    """Two updates from zero on centered FIT targets, then rescale for AdamW."""
    n, width = len(target), x.shape[1]
    x = x.double()
    sd = x[:n].std(0, unbiased=False)
    floor = (0.01 * sd.square().mean().sqrt()).clamp_min(1e-6)
    x = (x - x[:n].mean(0)) / sd.clamp_min(floor)
    x = x - x[:n].mean(0)
    a = x[:n]
    y = target.double()
    y = y - y.mean(0)
    rate = torch.linalg.eigvalsh(a @ a.T)[-1].reciprocal()
    w = rate * (a.T @ y)
    w = w + rate * (a.T @ (y - a @ w))
    scale = (a @ w).std(0, unbiased=False).clamp_min(1e-6)
    return (x / width**0.5).float(), (w * width**0.5 / scale).float()


@torch.no_grad()
def residual_inputs(
    atlas: FileSource, names: list[str], genes: list[str], truth: Tensor, basis: Tensor
) -> tuple[Tensor, Tensor]:
    """Estimate noise of the FIT mean using cells orthogonal to the response basis."""
    q, r = torch.linalg.qr(basis.double(), mode="reduced")
    if torch.linalg.matrix_rank(r) != basis.shape[1]:
        raise ValueError("Response basis lost rank")
    y = truth.double()
    bank = y - (y @ q) @ q.T
    signal = bank.square().sum(1)
    device = truth.device
    with open_binary(atlas) as stream, h5py.File(stream, "r") as h:
        axis = {v: i for i, v in enumerate(h["var/gene_id"].asstr()[:])}
        columns = np.array([axis[v] for v in genes])
        labels = h["obs/gene"]
        perts = labels["categories"].asstr()[:][labels["codes"][:]]
        lookup = {v: i for i, v in enumerate(names)}
        owner = np.array([lookup.get(v, -1) for v in perts])
        rows = np.flatnonzero(owner >= 0)
        counts = np.bincount(owner[rows], minlength=len(names))
        if counts.min() < 2:
            raise ValueError("Need two or more cells per FIT perturbation")
        cells = torch.empty((len(rows), len(genes)), device=device, dtype=torch.float32)
        for start in range(0, len(owner), 4848):
            end = start + 4848
            lo, hi = np.searchsorted(rows, [start, end])
            block = h["X"][start:end]
            cells[lo:hi] = torch.as_tensor(
                block[(rows[lo:hi] - start)[:, None], columns], device=device
            )
    order = np.argsort(owner[rows], kind="stable")
    means: list[Tensor] = []
    traces: list[Tensor] = []
    offset = 0
    for start in range(0, len(counts), 32):
        sizes = counts[start : start + 32].tolist()
        sel = order[offset : offset + sum(sizes)]
        offset += len(sel)
        groups = cells[sel].double().split(sizes)
        mu = torch.stack([v.mean(0) for v in groups])
        means.append(mu)
        centered = torch.cat([v - m for v, m in zip(groups, mu, strict=True)])
        proj = centered - (centered @ q) @ q.T
        traces.append(torch.stack([v.sum() for v in proj.square().sum(1).split(sizes)]))
    ref = torch.cat(means) - y
    err = (ref - ref.mean(0)).abs().amax()
    if not err < 1e-5 or not (signal > 0).all():
        raise ValueError(f"Check global control and cell axes, maximum deviation {err}")
    noise = torch.cat(traces) / torch.as_tensor(counts * (counts - 1), device=device)
    return bank.to(basis.dtype), (1 - noise / signal).clamp(0.05, 1).float()


class SupervisedIdentity(nn.Module):
    """Keep teacher and graph inputs fixed while learning one student map."""

    def __init__(self, tensors: Mapping[str, Tensor], target: Tensor) -> None:
        super().__init__()
        self.weight = nn.Parameter(tensors["weight"].clone())
        self.x = tensors["annotations"]
        self.target = scaled(target.float(), len(target))
        self.bank = tensors["bank"]
        self.reliability = tensors["reliability"]

    def coordinates(self) -> Tensor:
        return scaled(self.x @ self.weight, len(self.target))

    def penalty(self) -> Tensor:
        return (
            0.1 * (self.coordinates()[: len(self.target)] - self.target).square().mean()
        )

    def features(self, original: Tensor, offset: int) -> Tensor:
        learned = self.coordinates()[offset : offset + len(original)]
        return torch.cat((learned, original[:, learned.shape[1] :]), 1)

    def correct(self, prediction: Tensor, weights: Tensor, *, adjusted: bool) -> Tensor:
        if adjusted:
            weights = weights * self.reliability
            weights = weights / weights.sum(1, keepdim=True)
        return prediction + 0.75 * (weights @ self.bank)
