"""Off-basis donor residuals for ridge Family64."""

from __future__ import annotations

import h5py
import numpy as np
import torch
from torch import Tensor

from rico.files import FileSource, open_binary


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


def correct(
    prediction: Tensor,
    weights: Tensor,
    residual: dict[str, Tensor] | None,
    *,
    adjusted: bool,
) -> Tensor:
    """Fit 0.75 times the residual jointly. Only final scoring reweights donors."""
    if residual is None:
        return prediction
    if adjusted:
        weights = weights * residual["reliability"]
        weights = weights / weights.sum(1, keepdim=True)
    return prediction + 0.75 * (weights @ residual["bank"])
