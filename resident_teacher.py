"""CUDA index packing for FIT cell views and deterministic donor withholding."""

import torch
from torch import Tensor


def gather_cells(
    values: Tensor, offsets: Tensor, rows: Tensor, positions: Tensor,
    farthest: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Pack padded cell bags without reading CUDA lengths on the host."""
    starts = offsets[rows]
    lengths = offsets[rows + 1] - starts
    indices = starts[:, None] + positions
    width = positions.numel()
    if farthest is None:
        torch.ops.aten._assert_async.msg((lengths <= width).all(), "FIT cell bag overflow")
    else:
        indices = torch.where(lengths[:, None] > width, farthest[rows], indices)
    mask = positions < lengths[:, None]
    return values[indices.masked_fill(~mask, 0)] * mask.unsqueeze(-1), mask


def hidden_donors(rows: Tensor, total: int, count: int, rng: torch.Generator) -> Tensor:
    """Use the original sorted complement and CUDA permutation at fixed size."""
    domain = torch.arange(total, device=rows.device)
    hidden = torch.zeros(total, device=rows.device, dtype=torch.bool)
    hidden[rows] = True
    pool = domain.masked_fill(hidden, total).sort().values[:total - rows.numel()]
    order = torch.randperm(pool.numel(), generator=rng, device=rows.device)
    hidden[pool[order[:count - rows.numel()]]] = True
    return hidden
