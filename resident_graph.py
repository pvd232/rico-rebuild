"""Pack variable-size P7 neighborhoods into fixed-capacity CUDA batches."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import TypedDict

import torch
from torch import Tensor


@dataclass(frozen=True)
class EdgeTable:
    pointer: Tensor
    source: Tensor
    target: Tensor
    prior: Tensor
    pair: Tensor
    relation: Tensor
    capacity: int
    active: tuple[bool, ...]


@dataclass(frozen=True)
class PackedRows:
    """A CSR gather with the valid rows left in their original compact order."""

    indices: Tensor
    owners: Tensor
    offsets: Tensor
    valid: Tensor


class PackedTopology(TypedDict):
    nodes: Tensor
    owners: Tensor
    valid: Tensor
    first: Tensor
    root_first: Tensor
    packed_edges: list[dict[str, Tensor | int | tuple[bool, ...]]]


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


def pack_layer(
    table: EdgeTable,
    roots: Tensor,
    source_offsets: Tensor,
    target_offsets: Tensor,
    source_count: int,
    target_count: int,
) -> dict[str, Tensor | int | tuple[bool, ...]]:
    """Prepare a packed attention layer with a dedicated final dummy node."""
    present = torch.zeros(12 * target_count, dtype=torch.bool, device=roots.device)
    if table.source.numel() == 0:
        src, dst, relation, prior, pair = (
            table.source, table.target, table.relation, table.prior, table.pair,
        )
    else:
        rows = pack_rows(table.pointer, roots, table.capacity)
        src, dst = fixed_edge_slots(
            rows, table.source, table.target, source_offsets, target_offsets,
            source_count - 1, target_count - 1,
        )
        relation = table.relation[rows.indices].masked_fill(~rows.valid, 0)
        prior = table.prior[rows.indices].masked_fill(~rows.valid, 1)
        pair = table.pair[rows.indices].masked_fill(~rows.valid, 0)
        present[relation * target_count + dst] = True
    return {
        "src": src, "dst": dst, "prior": prior, "log_prior": prior.log(),
        "pair": pair, "relation": relation, "present": present.reshape(12, target_count).T,
        "source_count": source_count, "target_count": target_count, "active": table.active,
    }


def append_dummy(value: Tensor, dummy: int = 0) -> Tensor:
    """Reserve one position for padding traffic, separate from every real node."""
    return torch.cat((value, value.new_full((1,), dummy)))


def padded_topology(
    roots: Tensor,
    node_ids: Tensor,
    node_pointer: Tensor,
    first_ids: Tensor,
    first_pointer: Tensor,
    root_to_first: Tensor,
    layers: tuple[EdgeTable, EdgeTable],
    node_capacity: int,
    first_capacity: int,
) -> PackedTopology:
    """Pack two layers and one root per query in fixed-size CUDA tensors."""
    node_rows = pack_rows(node_pointer, roots, node_capacity)
    first_rows = pack_rows(first_pointer, roots, first_capacity)
    nodes = node_ids[node_rows.indices].masked_fill(~node_rows.valid, -1)
    first = first_ids[first_rows.indices] + node_rows.offsets[first_rows.owners]
    first = first.masked_fill(~first_rows.valid, node_capacity)
    root_first = root_to_first[roots] + first_rows.offsets
    query_offsets = torch.arange(roots.numel(), device=roots.device)
    return {
        "nodes": append_dummy(nodes, -1),
        "owners": append_dummy(node_rows.owners),
        "valid": append_dummy(node_rows.valid),
        "first": append_dummy(first, node_capacity),
        "root_first": append_dummy(root_first, first_capacity),
        "packed_edges": [
            pack_layer(
                layers[0], roots, node_rows.offsets, first_rows.offsets,
                node_capacity + 1, first_capacity + 1,
            ),
            pack_layer(
                layers[1], roots, first_rows.offsets, query_offsets,
                first_capacity + 1, roots.numel() + 1,
            ),
        ],
    }


def encode_padded(
    topology: PackedTopology,
    seed: Tensor,
    region_encoding: Tensor,
    gene_count: int,
    attention: Callable[
        [int, Tensor, Tensor, dict[str, Tensor | int | tuple[bool, ...]], Tensor], Tensor
    ],
) -> Tensor:
    """Apply both attention layers while keeping padded messages off real targets."""
    nodes = topology["nodes"]
    is_region = topology["valid"] & (nodes >= gene_count)
    index = (nodes - gene_count).clamp(0, len(region_encoding) - 1)
    initial = seed + region_encoding[index] * is_region[:, None]
    first = topology["first"]
    edges = topology["packed_edges"]
    first_output = attention(
        0, initial, initial[first], edges[0], nodes[first] < gene_count,
    )
    roots = topology["root_first"]
    root_kind = torch.ones(roots.shape, dtype=torch.bool, device=roots.device)
    return attention(1, first_output, first_output[roots], edges[1], root_kind)[:-1]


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
    missing = valid & ~observed
    eligible = logits.isfinite() & (donors != query[:, None]) & ~hidden[donors]
    torch.ops.aten._assert_async.msg(
        (eligible | ~missing[:, None]).all(), "Insufficient eligible FIT graph donors",
    )
    logits = logits.masked_fill(~missing[:, None], 0)
    proxy = ((logits / 0.18).softmax(-1)[..., None] * values[donors]).sum(-2)
    return torch.where(observed[:, None], values[row.clamp_min(0)], proxy).masked_fill(
        ~valid[:, None], 0
    )
