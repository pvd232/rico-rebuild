"""Zero-initialized GO BP sharing across independently normalized process fields."""

from __future__ import annotations

from collections.abc import Mapping
from typing import override

import numpy as np
import torch
from torch import nn

from rico.domain.mil.programs import SourceProgramEncoder, spectral
from rico.domain.mil.serialization import file_sha256
from rico.files import FileSource, open_binary

MEMBERSHIP_SHA = "cd6f2dd2221b3c2614b7246843fe70c5038148df36c331a6dd59b75c55d0eda2"


def attach_membership(
    graph: dict[str, np.ndarray], source: FileSource
) -> dict[str, np.ndarray]:
    """Bind the exact native membership artifact to the authenticated state order."""
    if file_sha256(source) != MEMBERSHIP_SHA:
        raise ValueError("GO membership does not match the predeclared native artifact")
    with open_binary(source) as raw, np.load(raw, allow_pickle=False) as mapping:
        np.testing.assert_array_equal(mapping["state_ids"], graph["state_ids"])
        return {
            **graph,
            "prototype_state": mapping["state"],
            "prototype_term": mapping["term"],
            "prototype_weight": mapping["state_weight"],
            "prototype_terms": mapping["terms"],
        }


class GOPrototypeEncoder(SourceProgramEncoder):
    """Retain each state factor U and learn one shared GO prototype table C."""

    prototype_rows: torch.Tensor
    prototype_terms: torch.Tensor
    prototype_weights: torch.Tensor

    def __init__(
        self,
        graph: Mapping[str, np.ndarray],
        basis: torch.Tensor,
        rank: int = 32,
        *,
        query_width: int = 128,
    ) -> None:
        super().__init__(
            graph, basis, rank, query_width=query_width, representation="identity"
        )
        states, terms, weights, labels = (
            graph[k]
            for k in (
                "prototype_state",
                "prototype_term",
                "prototype_weight",
                "prototype_terms",
            )
        )
        if (
            states.ndim != 1
            or terms.shape != states.shape
            or weights.shape != states.shape
            or states.dtype.kind not in "iu"
            or terms.dtype.kind not in "iu"
            or len(states) == 0
            or len(labels) == 0
            or len(np.unique(labels)) != len(labels)
            or not np.isfinite(weights).all()
            or np.any(weights <= 0)
            or np.any((states < 0) | (states >= len(graph["state_ids"])))
            or np.any((terms < 0) | (terms >= len(labels)))
            or len(set(zip(states.tolist(), terms.tolist()))) != len(states)
        ):
            raise ValueError("Invalid explicit GO state memberships")
        mass = np.bincount(states, weights=weights, minlength=len(graph["state_ids"]))
        np.testing.assert_allclose(mass[mass > 0], 1.0, atol=1e-7, rtol=0)
        # U uses source-sorted process nodes; preserve exact original graph IDs.
        inverse = np.full(len(graph["state_ids"]), -1, dtype=np.int64)
        inverse[self.process_nodes.cpu().numpy()] = np.arange(len(self.U))
        if np.any(inverse[states] < 0):
            raise ValueError("Prototype membership names an excluded process")
        self.register_buffer(
            "prototype_rows",
            torch.as_tensor(inverse[states], device=basis.device),
            persistent=False,
        )
        self.register_buffer(
            "prototype_terms",
            torch.as_tensor(terms, device=basis.device),
            persistent=False,
        )
        self.register_buffer(
            "prototype_weights",
            torch.as_tensor(weights, device=basis.device, dtype=basis.dtype),
            persistent=False,
        )
        self.C = nn.Parameter(basis.new_zeros(len(labels), rank))

    def shared(self) -> torch.Tensor:
        """Compute M C from sparse weighted incidences without a dense M."""
        values = (
            self.C.index_select(0, self.prototype_terms)
            * self.prototype_weights[:, None]
        )
        return torch.zeros_like(self.U).index_add(0, self.prototype_rows, values)

    @override
    def factors(self) -> torch.Tensor:
        return self.U + self.shared()

    @torch.no_grad()
    @override
    def constrain(self) -> None:
        """Constrain C and each effective U+MC; retain the shared prototype parameter."""
        self.C.div_((spectral(self.C) / 1.5).clamp_min(1.0))
        shared = self.shared()
        effective = self.U + shared
        for factor in (*effective.split(self.sizes, 0), *self.A.chunk(self.fields, 1)):
            factor.div_((spectral(factor) / 1.5).clamp_min(1.0))
        self.U.copy_(effective - shared)
