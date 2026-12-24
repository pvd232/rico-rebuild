"""CUDA index packing for FIT cell views and deterministic donor withholding."""

from collections.abc import Callable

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


def train_farthest192(
    identity: Tensor,
    values: Tensor,
    offsets: Tensor,
    farthest: Tensor,
    teacher: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    objective: Callable[[Tensor, Tensor, Tensor], Tensor],
    seed: int,
    epoch: int,
) -> None:
    """Advance one teacher pass using CUDA permutations, gathers, and gradients."""
    device = identity.device
    if device.type != "cuda" or any(t.device != device for t in (values, offsets, farthest)):
        raise ValueError("The teacher and its prepared training bank require one CUDA device")
    torch.manual_seed(seed + 501771 + epoch)
    torch.cuda.manual_seed(seed + 501771 + epoch)
    order = torch.randperm(
        len(identity), device=device,
        generator=torch.Generator(device=device).manual_seed(seed + 91 + epoch),
    )
    positions = torch.arange(192, device=device)
    teacher.train()
    for batch in order.split(128):
        optimizer.zero_grad(set_to_none=True)
        # 108 × 192² fits the reference attention working-set limit.
        for rows in batch.split(108):
            bag, mask = gather_cells(values, offsets, rows, positions, farthest)
            key, coeff = teacher(identity[rows], bag, mask)
            (objective(key, coeff, rows) * (len(rows) / len(batch))).backward()
        norm = torch.nn.utils.clip_grad_norm_(teacher.parameters(), 5.0)
        torch.ops.aten._assert_async.msg(norm.isfinite(), "Nonfinite teacher gradient")
        optimizer.step()


@torch.no_grad()
def all_cell_bank(
    identity: Tensor,
    values: Tensor,
    offsets: Tensor,
    teacher: torch.nn.Module,
    schedule: tuple[tuple[int, int], ...],
) -> Tensor:
    """Refresh ordered FIT keys with static `(end_row, max_cells)` metadata."""
    device = identity.device
    if device.type != "cuda" or values.device != device or offsets.device != device:
        raise ValueError("The teacher bank requires one CUDA device")
    keys = []
    start = 0
    teacher.eval()
    for stop, width in schedule:
        if not start < stop <= len(identity) or width <= 0:
            raise ValueError("Invalid FIT cell bank schedule")
        rows = torch.arange(start, stop, device=device)
        bag, mask = gather_cells(values, offsets, rows, torch.arange(width, device=device))
        key, _ = teacher(identity[rows], bag, mask)
        keys.append(key)
        start = stop
    if start != len(identity):
        raise ValueError("FIT cell bank schedule leaves rows uncovered")
    return torch.cat(keys)
