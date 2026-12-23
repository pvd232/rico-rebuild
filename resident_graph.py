"""Pack variable-size P7 neighborhoods into fixed-capacity CUDA batches."""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class PackedRows:
    """A CSR gather with the valid rows left in their original compact order."""

    indices: Tensor
    owners: Tensor
    offsets: Tensor
    valid: Tensor


def pack_rows(pointer: Tensor, roots: Tensor, capacity: int) -> PackedRows:
    """Gather CSR rows without reading the gathered length back from CUDA."""
    if (
        roots.device.type != "cuda"
        or roots.device != pointer.device
        or roots.ndim != 1
        or roots.numel() == 0
        or capacity <= 0
    ):
        raise ValueError("CUDA roots and a positive static capacity are required")
    starts = pointer[roots]
    lengths = pointer[roots + 1] - starts
    ends = lengths.cumsum(0)
    offsets = ends - lengths
    torch.ops.aten._assert_async.msg(ends[-1] <= capacity, "Graph pack capacity exceeded")
    positions = torch.arange(capacity, device=pointer.device)
    owner = torch.searchsorted(ends, positions, right=True)
    valid = owner < roots.numel()
    owner = owner.clamp_max(roots.numel() - 1)
    indices = starts[owner] + positions - offsets[owner]
    return PackedRows(indices.masked_fill(~valid, 0), owner, offsets, valid)


def fixed_edge_slots(
    rows: PackedRows,
    sources: Tensor,
    targets: Tensor,
    source_offsets: Tensor,
    target_offsets: Tensor,
    dummy_source: int,
    dummy_target: int,
) -> tuple[Tensor, Tensor]:
    """Keep padded attention edges isolated at a dummy output."""
    src = sources[rows.indices] + source_offsets[rows.owners]
    dst = targets[rows.indices] + target_offsets[rows.owners]
    return (
        src.masked_fill(~rows.valid, dummy_source),
        dst.masked_fill(~rows.valid, dummy_target),
    )


def donor_proxy(
    nodes: Tensor,
    owners: Tensor,
    query_rows: Tensor,
    fit_rows: Tensor,
    values: Tensor,
    scores: Tensor,
    indices: Tensor,
    valid: Tensor,
    hidden: Tensor,
) -> Tensor:
    """Replace missing gene seeds without compacting CUDA masks on the host."""
    locate = nodes.clamp(0, fit_rows.numel() - 1)
    row = fit_rows[locate]
    query = query_rows[owners]
    observed = (row >= 0) & (row != query) & ~hidden[row.clamp_min(0)]
    candidates = indices[locate]
    position = torch.arange(candidates.shape[-1], device=candidates.device)
    slots = position.expand_as(candidates).masked_fill(candidates == query[:, None], 18)
    selected = slots.topk(16, largest=False).indices
    donors = candidates.gather(-1, selected)
    logits = scores[locate].gather(-1, selected)
    proxy = ((logits / 0.18).softmax(-1)[..., None] * values[donors]).sum(-2)
    return torch.where(observed[:, None], values[row.clamp_min(0)], proxy).masked_fill(
        ~valid[:, None], 0
    )
