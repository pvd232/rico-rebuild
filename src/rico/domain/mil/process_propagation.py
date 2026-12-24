"""Finite directed transport across directly signed GO-CAM activity relationships."""

from __future__ import annotations

from collections.abc import Mapping
from typing import override

import numpy as np
import torch
from torch import nn

# Explicit directly signed RO predicates only. Generic causal precedence,
# provides-input, membership and unsigned regulation do not supply a sign.
ACTIVITY_PREFIX = "v2:functional:gocam:"
DIRECT_SIGNS = {
    "RO_0002629": 1,
    "RO_0002630": -1,
}


def direct_edges(
    graph: Mapping[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select unique directly signed activity pairs and normalize incoming mass.

    The graph artifact retains every relation and its witness. An unsupported
    predicate must be unsigned (zero); contradictory direct signs fail closed.
    """
    names = ("edge_source", "edge_target", "edge_relation", "edge_sign", "edge_witness")
    if not set(names).issubset(graph):
        raise ValueError(
            "Causal propagation requires a declared activity-level edge inventory"
        )
    src, dst, relation, sign, witness = (graph[name] for name in names)
    n = len(graph["state_ids"])
    if (
        any(x.ndim != 1 or x.shape != src.shape for x in (dst, relation, sign, witness))
        or src.ndim != 1
        or any(x.dtype.kind not in "iu" for x in (src, dst, sign))
        or np.any((src < 0) | (src >= n))
        or np.any((dst < 0) | (dst >= n))
        or relation.dtype.kind not in "US"
        or witness.dtype.kind not in "US"
        or np.any(np.char.str_len(witness.astype(str)) == 0)
    ):
        raise ValueError("Invalid directed process edge inventory")
    pairs: dict[tuple[int, int], int] = {}
    states = graph["state_ids"].astype(str)
    for u, v, predicate, recorded in zip(src, dst, relation, sign, strict=True):
        # Accept compact RO or its exact canonical OBO IRI spelling.
        predicate = (
            str(predicate)
            .removeprefix("http://purl.obolibrary.org/obo/")
            .removeprefix("https://purl.obolibrary.org/obo/")
        )
        if predicate.startswith("RO:"):
            predicate = predicate.replace(":", "_", 1)
        expected = DIRECT_SIGNS.get(predicate, 0)
        if int(recorded) != expected:
            raise ValueError("Process edge sign disagrees with its typed relation")
        if expected:
            if not states[int(u)].startswith(ACTIVITY_PREFIX) or not states[
                int(v)
            ].startswith(ACTIVITY_PREFIX):
                raise ValueError(
                    "Direct GO-CAM regulation requires explicit activity-level endpoints"
                )
            pair = (int(u), int(v))
            if pair in pairs and pairs[pair] != expected:
                raise ValueError("Contradictory directly signed process edges")
            pairs[pair] = expected
    if not pairs:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty.copy(), np.empty(0, dtype=np.float32)
    links = sorted(pairs)
    source, target = np.asarray(links, dtype=np.int64).T
    incoming = np.bincount(target, minlength=n)
    weight = (
        np.asarray([pairs[pair] for pair in links], dtype=np.float32) / incoming[target]
    )
    return source, target, weight.astype(np.float32)


class DirectedProcessPropagation(nn.Module):
    """Fixed finite polynomial s + αAs + ... + α^depth A^depth s."""

    source: torch.Tensor
    target: torch.Tensor
    weight: torch.Tensor

    def __init__(
        self,
        graph: Mapping[str, np.ndarray],
        device: torch.device,
        *,
        depth: int,
        alpha: float,
    ) -> None:
        super().__init__()
        if depth not in (1, 2) or not 0 <= alpha <= 1:
            raise ValueError("Expected propagation depth 1–2 and alpha in [0, 1]")
        self.depth = depth
        self.alpha = alpha
        source, target, weight = direct_edges(graph)
        self.register_buffer(
            "source", torch.as_tensor(source, device=device), persistent=False
        )
        self.register_buffer(
            "target", torch.as_tensor(target, device=device), persistent=False
        )
        self.register_buffer(
            "weight", torch.as_tensor(weight, device=device), persistent=False
        )

    @override
    def forward(self, seed: torch.Tensor) -> torch.Tensor:
        if self.source.numel() == 0 or self.alpha == 0:
            return seed
        result, term = seed, seed
        for _ in range(self.depth):
            # A has one row per target; no reverse edges are manufactured.
            term = (
                torch.zeros_like(seed).index_add(
                    1,
                    self.target,
                    term.index_select(1, self.source) * self.weight.to(seed.dtype),
                )
                * self.alpha
            )
            result = result + term
        return result


@torch.no_grad()
def hop_diagnostics(
    propagation: DirectedProcessPropagation, seed: torch.Tensor
) -> list[dict[str, float | int]]:
    """TUNE-only message magnitude, newly active states and signed cancellation per hop."""
    result, term = seed, seed
    rows = []
    source, target, weight = propagation.source, propagation.target, propagation.weight
    seed_rms = seed.square().mean().sqrt().clamp_min(1e-12)
    for hop in range(1, propagation.depth + 1):
        messages = (
            term.index_select(1, source) * weight.to(seed.dtype) * propagation.alpha
        )
        term = torch.zeros_like(seed).index_add(1, target, messages)
        absolute = messages.abs().sum()
        rows.append(
            dict(
                hop=hop,
                new_active_query_state_pairs=int(((term != 0) & (result == 0)).sum()),
                new_active_states=int(((term != 0) & (result == 0)).any(0).sum()),
                message_rms=float(term.square().mean().sqrt()),
                rms_over_seed=float(term.square().mean().sqrt() / seed_rms),
                cancellation=float(1 - term.abs().sum() / absolute)
                if bool(absolute > 0)
                else 0.0,
            )
        )
        result = result + term
    return rows
