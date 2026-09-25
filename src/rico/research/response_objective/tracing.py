"""Observe loss derivatives without accumulating gradients or changing parameters.

A gradient norm is a local sensitivity, not a causal attribution of validation
performance. The observer exports all executed autograd nodes and every parameter,
plus named activation boundaries; it does not construct a dense full Jacobian.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn

from .objectives import LossWeights


def graph_record(terms: dict[str, Tensor], named: dict[str, Tensor]) -> dict[str, Any]:
    """Walk every reachable autograd node and identify named tensor boundaries."""
    pending = [value.grad_fn for value in terms.values() if value.grad_fn is not None]
    objects: list[Any] = []
    index: dict[Any, int] = {}
    while pending:
        node = pending.pop()
        if node is None or node in index:
            continue
        index[node] = len(objects)
        objects.append(node)
        pending.extend(child for child, _ in node.next_functions if child is not None)
    nodes = []
    for node in objects:
        parents = [
            index[child] for child, _ in node.next_functions if child is not None
        ]
        leaf = getattr(node, "variable", None)
        names = [name for name, value in named.items() if value is leaf]
        nodes.append(
            {
                "id": index[node],
                "operator": node.name(),
                "parents": parents,
                "leaf_names": names,
            }
        )
    boundaries = {}
    for name, value in named.items():
        boundaries[name] = {
            "shape": list(value.shape),
            "requires_grad": value.requires_grad,
            "grad_node": index.get(value.grad_fn),
            "is_leaf": value.is_leaf,
        }
    return {
        "nodes": nodes,
        "boundaries": boundaries,
        "roots": {name: index.get(value.grad_fn) for name, value in terms.items()},
    }


def derivative_ledger(
    terms: dict[str, Tensor],
    named: dict[str, Tensor],
    weights: LossWeights,
) -> tuple[dict[str, Any], dict[str, Tensor]]:
    """Measure raw and weighted loss sensitivities at every registered boundary.

    Returned vectors contain parameter gradients only and support FIT/TUNE cosine
    diagnostics. autograd.grad leaves parameter .grad buffers unchanged.
    """
    names = [name for name, value in named.items() if value.requires_grad]
    tensors = [named[name] for name in names]
    if len({id(value) for value in tensors}) != len(tensors):
        raise ValueError("A tensor must have one canonical derivative boundary name")
    records: dict[str, Any] = {}
    vectors: dict[str, Tensor] = {}
    for term, scalar in terms.items():
        gradients = torch.autograd.grad(
            scalar, tensors, retain_graph=True, allow_unused=True
        )
        statistics = []
        parameter_gradients = []
        for name, value, grad in zip(names, tensors, gradients):
            effective = torch.zeros_like(value) if grad is None else grad
            statistics.extend((effective.square().sum().sqrt(), effective.abs().max()))
            if name.startswith("parameter."):
                parameter_gradients.append(effective.reshape(-1))
        values = torch.stack(statistics).detach().cpu().tolist()
        entries = {}
        weight = float(getattr(weights, term))
        for i, (name, grad) in enumerate(zip(names, gradients)):
            norm, maximum = values[2 * i : 2 * i + 2]
            status = (
                "disconnected" if grad is None else "zero" if norm == 0 else "nonzero"
            )
            entries[name] = {
                "status": status,
                "norm": norm,
                "max_abs": maximum,
                "weighted_norm": abs(weight) * norm,
            }
        vectors[term] = torch.cat(parameter_gradients).detach()
        records[term] = {
            "raw": float(scalar.detach()),
            "weight": weight,
            "weighted": weight * float(scalar.detach()),
            "derivatives": entries,
        }
    cosines = {}
    for i, left in enumerate(vectors):
        for right in list(vectors)[i + 1 :]:
            a, b = vectors[left], vectors[right]
            denominator = a.norm() * b.norm()
            cosines[left + ":" + right] = (
                None if float(denominator) == 0 else float(a @ b / denominator)
            )
    return {"terms": records, "parameter_gradient_cosines": cosines}, vectors


class EncoderTrace:
    """Capture both query and donor passes through a shared encoder's leaf modules."""

    def __init__(self, model: nn.Module) -> None:
        """Install removable forward observers without mutating model computation."""
        self.phase = "unset"
        self.nodes: dict[str, Tensor] = {}
        self.handles = []
        for name, module in model.named_modules():
            if name and not list(module.children()):
                self.handles.append(module.register_forward_hook(self._observer(name)))

    def _observer(self, name: str) -> Any:
        """Bind a stable module name into a forward-only observation hook."""

        def observe(
            module: nn.Module, inputs: tuple[Tensor, ...], output: Tensor
        ) -> None:
            """Retain the current output until this diagnostic pass is released."""
            del module, inputs
            self.nodes[self.phase + "." + name] = output

        return observe

    def close(self) -> None:
        """Remove all hooks and release retained intermediate tensors."""
        for handle in self.handles:
            handle.remove()
        self.nodes.clear()
