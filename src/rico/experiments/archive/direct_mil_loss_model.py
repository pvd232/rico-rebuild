"""Exact Direct-MIL loss accounting with a dense, fixed-order graph operator.

This experiment module leaves the archived intervention model untouched. Its
state dictionary and mathematical graph are unchanged; each incoming attention
matrix is materialized once and multiplied with dense GEMM. The objective is
coefficient MSE + 0.2 coefficient correlation loss + teacher alignment by default.
FIT retrieval excludes its own donor. TUNE responses never enter an optimizer.

Gradient diagnostics report the Euclidean gradient at each named parameter,
before clipping and before AdamW preconditioning or decoupled weight decay.
Query/donor role attribution is explicitly at the identity-vector boundary.
"""

from __future__ import annotations

import argparse
import copy
import json
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, Mapping, TypedDict

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from rico.experiments.archive import direct_mil_intervention_model as original

RELATIONS = original.RELATIONS
TERMS = ("coefficient_MSE", "coefficient_corr_loss", "teacher_identity")
Data = Mapping[str, Any]
Gradients = dict[str, Tensor | None]


class Pair(TypedDict):
    """Inner product and cosine; the latter is undefined for a zero vector."""

    dot: float
    cosine: float | None


@dataclass(frozen=True)
class LossWeights:
    """Nonnegative objective multipliers, applied after each term's mean reduction."""

    mse: float = field(
        default=1.0,
        metadata={
            "description": "Multiplier of coefficient MSE averaged across FIT rows and response coordinates."
        },
    )
    corr: float = field(
        default=0.2,
        metadata={"description": "Multiplier of the selected mean row correlation loss."},
    )
    teacher: float = field(
        default=1.0,
        metadata={"description": "Multiplier of cosine alignment to frozen FIT teacher keys."},
    )
    correlation_space: str = field(
        default="coefficient",
        metadata={
            "description": "Correlation coordinates: coefficient or decoder-projected matched-response genes."
        },
    )

    def __post_init__(self) -> None:
        """Reject undefined, negative, or entirely disabled objectives."""
        if self.correlation_space not in {"coefficient", "projected_gene"}:
            raise ValueError("Unknown response correlation space")
        values = torch.tensor([self.mse, self.corr, self.teacher], dtype=torch.float64)
        if (
            not bool(torch.isfinite(values).all())
            or bool((values < 0).any())
            or not bool((values > 0).any())
        ):
            raise ValueError("Loss weights must be finite, nonnegative, and not all zero")

    def as_dict(self) -> dict[str, float]:
        """Return the stable serialized term-name to multiplier mapping."""
        correlation = (
            "coefficient_corr_loss"
            if self.correlation_space == "coefficient"
            else "projected_gene_corr_loss"
        )
        return {
            "coefficient_MSE": self.mse,
            correlation: self.corr,
            "teacher_identity": self.teacher,
        }


def dense_message(operator: Tensor, values: Tensor) -> Tensor:
    """Multiply incoming matrix [destination, source] by [batch, node, hidden]."""
    batch, nodes, hidden = values.shape
    flat = values.permute(1, 0, 2).reshape(nodes, batch * hidden)
    return (operator @ flat).reshape(nodes, batch, hidden).permute(1, 0, 2)


class DenseLayer(nn.Module):
    """Reuse archived layer parameters with an equivalent dense message operator."""

    def __init__(self, layer: Any) -> None:
        """Adopt existing parameter modules without any new random initialization."""
        super().__init__()
        self.source = layer.source
        self.target = layer.target
        self.score = layer.score
        self.value = layer.value
        self.gate = layer.gate
        self.norm = layer.norm

    def context(self, node: Tensor, edges: Any) -> tuple[Tensor, tuple[Tensor, ...]]:
        """Cache dense incoming softmax matrices and the unchanged basal update."""
        active = torch.stack([edges.relations[r][2] for r in RELATIONS], dim=1)
        gates = torch.sigmoid(self.gate(node)) * active.to(node.dtype)
        operators: list[Tensor] = []
        messages = torch.zeros_like(node)
        nodes = len(node)
        for index, relation in enumerate(RELATIONS):
            source, destination, present = edges.relations[relation]
            if source.numel() == 0:
                operators.append(node.new_zeros((nodes, nodes)))
                continue
            mixed = self.source[relation](node)[source] + self.target[relation](node)[destination]
            scores = (torch.tanh(mixed) * self.score[relation]).sum(-1)
            matrix = node.new_full((nodes, nodes), -torch.inf)
            matrix = matrix.index_put((destination, source), scores)
            # Rows without neighbors must remain zero without computing NaN softmax.
            matrix = torch.where(present[:, None], matrix, torch.zeros_like(matrix))
            operator = matrix.softmax(1) * present[:, None].to(node.dtype)
            operators.append(operator)
            message = operator @ self.value[relation](node)
            messages = messages + gates[:, index : index + 1] * message
        pre = node + messages
        return self.norm(pre), (pre, gates, *operators)

    def propagate(
        self,
        signal: Tensor,
        pre: Tensor,
        gates: Tensor,
        operators: list[Tensor],
        edges: Any,
        message_scale: float = 1.0,
    ) -> Tensor:
        """Transmit intervention values using cached basal attention and relation gates."""
        message = torch.zeros_like(signal)
        for index, relation in enumerate(RELATIONS):
            if edges.relations[relation][0].numel() == 0:
                continue
            message = message + gates[None, :, index : index + 1] * dense_message(
                operators[index], self.value[relation](signal)
            )
        return self.norm(pre[None] + signal + message_scale * message) - self.norm(pre)[None]


class Model(original.Model):
    """State-compatible intervention model with dense fixed-order graph messages."""

    def __init__(self, block_dims: Mapping[str, int], hidden: int = 128, layers: int = 4) -> None:
        """Initialize exactly the archived parameters, then replace their graph operator."""
        super().__init__(block_dims, hidden, layers)
        self.layers = nn.ModuleList([DenseLayer(layer) for layer in self.layers])


def objective_terms(
    model: Model,
    query_z: Tensor,
    donor_z: Tensor,
    data: Data,
    split: str,
    weights: LossWeights = LossWeights(),
) -> tuple[Tensor, dict[str, Tensor], dict[str, Any]]:
    """Evaluate full-donor retrieval and available terms for one named split.

    Query and donor tensors may share storage (FIT) or be independent (TUNE).
    Teacher targets are available only where explicitly supplied; FIT defaults to
    frozen donor keys. A TUNE total is therefore a response subtotal, not the full
    training objective. No absent teacher term is fabricated as zero.
    """
    rows = data["indices"][split]
    query = model.query(query_z, data["controls"][rows])
    logits = F.normalize(query, dim=1) @ data["keys"].T / 0.20
    logits = logits + 4.0 * (F.normalize(query_z, dim=1) @ F.normalize(donor_z, dim=1).T)
    if split == "fit":
        if len(query_z) != len(donor_z):
            raise ValueError("FIT rows must have the complete donor order")
        logits = logits.masked_fill(
            torch.eye(len(query_z), dtype=torch.bool, device=query_z.device), -torch.inf
        )
    attention = logits.softmax(1)
    prediction = attention @ data["memory"]
    target = data.get("targets", {}).get(split, data["memory"] if split == "fit" else None)
    if target is None or target.shape != prediction.shape:
        raise ValueError("Missing or misaligned response targets: " + split)
    raw = {
        "coefficient_MSE": F.mse_loss(prediction, target),
        "coefficient_corr_loss": 1.0 - original.row_correlation(prediction, target).mean(),
    }
    decoder = data.get("decoder_gpu")
    if decoder is not None:
        raw["projected_gene_corr_loss"] = (
            1.0 - original.row_correlation(prediction @ decoder.T, target @ decoder.T).mean()
        )
    elif weights.correlation_space == "projected_gene":
        raise ValueError("Projected gene correlation requires decoder_gpu")
    teacher = data.get("teacher_targets", {}).get(split, data["keys"] if split == "fit" else None)
    if teacher is not None:
        if teacher.shape != query.shape:
            raise ValueError("Teacher target shape mismatch")
        raw["teacher_identity"] = 1.0 - F.cosine_similarity(query, teacher, dim=1).mean()
    multipliers = weights.as_dict()
    total = prediction.new_zeros(())
    for name, multiplier in multipliers.items():
        if name in raw:
            total = total + multiplier * raw[name]
    return (
        total,
        raw,
        {
            "coefficients": prediction,
            "query": query,
            "weights": attention,
            "available_terms": list(raw),
            "total_is_response_subtotal": teacher is None,
        },
    )


def objective(
    model: Model,
    z: Tensor,
    data: Data,
    weights: LossWeights = LossWeights(),
) -> tuple[Tensor, dict[str, Tensor]]:
    """Return the exact full-FIT scalar objective and raw reduced terms."""
    total, raw, _ = objective_terms(model, z, z, data, "fit", weights)
    return total, raw


def _encode_rows(
    model: Model, context: tuple[Tensor, ...], data: Data, rows: Tensor, arm: str, chunk_size: int
) -> Tensor:
    """Encode each requested identity once with bounded intermediate activation memory."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    chunks = [
        model.encode(
            context, data["edges"], data["controls"], rows[start : start + chunk_size], arm
        )
        for start in range(0, len(rows), chunk_size)
    ]
    return torch.cat(chunks)


def _rows(data: Data, split: str) -> tuple[Tensor, int]:
    """Arrange donor rows first and independent held-out query rows second."""
    fit = data["indices"]["fit"]
    return (
        (fit, len(fit)) if split == "fit" else (torch.cat((fit, data["indices"][split])), len(fit))
    )


def _cached_backward(
    model: Model,
    data: Data,
    arm: str,
    chunk_size: int,
    weights: LossWeights,
    split: str = "fit",
    selected_term: str | None = None,
) -> tuple[dict[str, float], Gradients, Tensor]:
    """Compute one exact gradient including both donor roles and shared graph context.

    Cached identities and shared context are differentiable cut points, not
    stopped-gradient approximations. Every derivative crossing either cut is
    recomputed as a VJP before returning parameter gradients. No optimizer or RNG
    operation occurs here. Each invocation starts with fresh gradient buffers.
    """
    model.zero_grad(set_to_none=True)
    rows, fit_count = _rows(data, split)
    context = model.context(data["blocks"], data["masks"], data["edges"])
    boundary = tuple(value.detach().requires_grad_(True) for value in context)
    with torch.no_grad():
        cached = _encode_rows(model, boundary, data, rows, arm, chunk_size)
    leaf = cached.detach().requires_grad_(True)
    query_z = leaf if split == "fit" else leaf[fit_count:]
    total, raw, extras = objective_terms(model, query_z, leaf[:fit_count], data, split, weights)
    if selected_term == "global_gene_PD_loss":
        predicted_gene = extras["coefficients"] @ data["decoder_gpu"].T + data["shifts_gpu"][split]
        truth_gene = data["truth_gpu"][split]
        centered_prediction = predicted_gene.double() - predicted_gene.double().mean(
            1, keepdim=True
        )
        centered_truth = truth_gene.double() - truth_gene.double().mean(1, keepdim=True)
        correlation = (centered_prediction * centered_truth).sum(1) / (
            centered_prediction.norm(dim=1) * centered_truth.norm(dim=1) + 1e-8
        )
        scalar = 1.0 - correlation.mean()
    else:
        scalar = total if selected_term is None else raw[selected_term]
    if not bool(torch.isfinite(scalar)):
        raise RuntimeError("Nonfinite loss")
    scalar.backward()
    if leaf.grad is None:
        raise RuntimeError("Loss has no identity derivative")
    derivative = leaf.grad.detach().clone()
    for start in range(0, len(rows), chunk_size):
        encoded = model.encode(
            boundary, data["edges"], data["controls"], rows[start : start + chunk_size], arm
        )
        encoded.backward(derivative[start : start + chunk_size])
    sources = [
        source for source, cut in zip(context, boundary, strict=True) if cut.grad is not None
    ]
    derivatives = [cut.grad for cut in boundary if cut.grad is not None]
    torch.autograd.backward(sources, derivatives)
    gradients = {
        name: None if parameter.grad is None else parameter.grad.detach().clone()
        for name, parameter in model.named_parameters()
    }
    if any(
        value is not None and not bool(torch.isfinite(value).all()) for value in gradients.values()
    ):
        raise RuntimeError("Nonfinite full-chain gradient")
    if any(not bool(torch.isfinite(value)) for value in raw.values()):
        raise RuntimeError("Nonfinite raw loss term")
    values = {name: float(value.detach()) for name, value in raw.items()}
    values["loss"] = float(total.detach())
    return values, gradients, derivative


def _norm(gradients: Mapping[str, Tensor | None]) -> float:
    """Return a stable float64 Euclidean norm, treating absent gradients as zero."""
    values = [value.double().square().sum() for value in gradients.values() if value is not None]
    return float(torch.stack(values).sum().sqrt()) if values else 0.0


def _groups(gradients: Mapping[str, Tensor | None]) -> dict[str, float]:
    """Summarize norms by the first parameter-path component without dropping tensors."""
    prefixes = sorted({name.split(".")[0] for name in gradients})
    return {
        prefix: _norm(
            {name: value for name, value in gradients.items() if name.split(".")[0] == prefix}
        )
        for prefix in prefixes
    }


def exact_train_step(
    model: Model,
    data: Data,
    arm: str,
    optimizer: torch.optim.Optimizer,
    chunk_size: int,
    weights: LossWeights = LossWeights(),
) -> dict[str, Any]:
    """Perform one exact full-FIT update and report raw losses, clipping, and movement.

    Actual parameter movement includes AdamW moment preconditioning and decoupled
    weight decay. The reported loss gradients exclude both of those operations.
    """
    model.train()
    values, gradients, _ = _cached_backward(model, data, arm, chunk_size, weights)
    if any(
        value is not None and not bool(torch.isfinite(value).all()) for value in gradients.values()
    ):
        raise RuntimeError("Nonfinite gradient")
    before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    after_clip = {name: parameter.grad for name, parameter in model.named_parameters()}
    clip_norm = _norm(after_clip)
    optimizer.step()
    updates = {
        name: parameter.detach() - before[name] for name, parameter in model.named_parameters()
    }
    weighted = {
        name: values[name] * weight for name, weight in weights.as_dict().items() if name in values
    }
    return {
        **values,
        "raw_terms": {name: value for name, value in values.items() if name != "loss"},
        "weighted_terms": weighted,
        "gradient_norm_before_clip": float(total_norm),
        "gradient_norm_after_clip": clip_norm,
        "clip_multiplier": min(1.0, 5.0 / (float(total_norm) + 1e-6)),
        "gradient_group_norms": _groups(gradients),
        "parameter_update_norm": _norm(updates),
        "parameter_update_group_norms": _groups(updates),
        "optimizer_steps": 1,
    }


def _pair(left: Tensor | None, right: Tensor | None) -> Pair:
    """Report a dot product and cosine, with undefined cosine represented as null."""
    if left is None or right is None:
        return {"dot": 0.0, "cosine": None}
    a, b = left.double().reshape(-1), right.double().reshape(-1)
    dot = float(a.dot(b))
    denominator = float(a.norm() * b.norm())
    return {"dot": dot, "cosine": dot / denominator if denominator > 0.0 else None}


def _roles(
    model: Model,
    data: Data,
    arm: str,
    chunk_size: int,
    weights: LossWeights,
    split: str,
    expected: Mapping[str, Tensor],
) -> dict[str, Any]:
    """Resolve per-term query/donor derivatives at the shared identity boundary."""
    rows, fit_count = _rows(data, split)
    with torch.no_grad():
        context = model.context(data["blocks"], data["masks"], data["edges"])
        z = _encode_rows(model, context, data, rows, arm, chunk_size)
    query_z = (z if split == "fit" else z[fit_count:]).detach().requires_grad_(True)
    donor_z = z[:fit_count].detach().requires_grad_(True)
    total, raw, _ = objective_terms(model, query_z, donor_z, data, split, weights)
    scalars = {name: raw[name] for name in weights.as_dict() if name in raw}
    scalars["joint"] = total
    report: dict[str, Any] = {}
    for name, scalar in scalars.items():
        query_grad, donor_grad = torch.autograd.grad(
            scalar, (query_z, donor_z), allow_unused=True, retain_graph=True
        )
        query_connected, donor_connected = query_grad is not None, donor_grad is not None
        query_grad = torch.zeros_like(query_z) if query_grad is None else query_grad
        donor_grad = torch.zeros_like(donor_z) if donor_grad is None else donor_grad
        combined = (
            query_grad + donor_grad if split == "fit" else torch.cat((donor_grad, query_grad))
        )
        torch.testing.assert_close(
            combined,
            expected[name],
            atol=2e-5,
            rtol=2e-4,
            msg="Identity role decomposition: " + name,
        )
        residual = combined - expected[name]
        dropped = (
            query_grad if split == "fit" else torch.cat((torch.zeros_like(donor_grad), query_grad))
        )
        report[name] = {
            "query_connected": query_connected,
            "donor_connected": donor_connected,
            "query_norm": float(query_grad.double().norm()),
            "donor_norm": float(donor_grad.double().norm()),
            "query_donor_alignment": _pair(query_grad, donor_grad) if split == "fit" else None,
            "sum_residual_max_abs": float(residual.abs().max()),
            "sum_residual_relative_l2": float(
                residual.double().norm() / expected[name].double().norm().clamp_min(1e-30)
            ),
            "dropped_donor_negative_control_residual_l2": float(
                (dropped - expected[name]).double().norm()
            ),
            "dropped_donor_would_fail_composition_gate": not torch.allclose(
                dropped, expected[name], atol=2e-5, rtol=2e-4
            ),
        }
    return {
        "boundary": "learned identity z; not parameter gradients",
        "terms": report,
        "sum_residual_max_abs": max(value["sum_residual_max_abs"] for value in report.values()),
        "sum_residual_relative_l2": max(
            value["sum_residual_relative_l2"] for value in report.values()
        ),
    }


def trace_gradients(
    model: Model,
    data: Data,
    arm: str,
    chunk_size: int,
    weights: LossWeights = LossWeights(),
    split: str = "fit",
) -> dict[str, Any]:
    """Audit every trainable parameter against each raw term and their weighted sum.

    This selected-checkpoint observer restores preexisting gradient buffers and
    train/eval mode. It leaves weights, optimizer state, and random state untouched.
    Both numerically zero gradients and disconnected parameters are counted.
    """
    training = model.training
    previous = {
        name: None if parameter.grad is None else parameter.grad.clone()
        for name, parameter in model.named_parameters()
    }
    try:
        model.eval()
        values, joint, joint_z = _cached_backward(model, data, arm, chunk_size, weights, split)
        terms = [name for name in weights.as_dict() if name in values]
        separate: dict[str, Gradients] = {}
        derivatives: dict[str, Tensor] = {"joint": joint_z}
        for name in terms:
            _, separate[name], derivatives[name] = _cached_backward(
                model, data, arm, chunk_size, weights, split, name
            )
        multipliers = weights.as_dict()
        parameters: dict[str, Any] = {}
        residuals: Gradients = {}
        for name, parameter in model.named_parameters():
            total = torch.zeros_like(parameter)
            entries: dict[str, Any] = {}
            for term in terms:
                gradient = separate[term][name]
                norm = _norm({name: gradient})
                agreement = _pair(gradient, joint[name])
                joint_squared = _norm({name: joint[name]}) ** 2
                entries[term] = {
                    "connected": gradient is not None,
                    "raw_norm": norm,
                    "raw_RMS": norm / parameter.numel() ** 0.5,
                    "weighted_dot_joint": multipliers[term] * agreement["dot"],
                    "projection_share": multipliers[term] * agreement["dot"] / joint_squared
                    if joint_squared
                    else None,
                    "weighted_norm": multipliers[term] * norm,
                    "nonzero_entries": 0
                    if gradient is None
                    else int(torch.count_nonzero(gradient)),
                }
                if gradient is not None:
                    total = total + multipliers[term] * gradient
            observed = joint[name]
            reference = torch.zeros_like(parameter) if observed is None else observed
            torch.testing.assert_close(
                total, reference, atol=2e-5, rtol=2e-4, msg="Parameter loss decomposition: " + name
            )
            residual = total - reference
            residuals[name] = residual
            parameters[name] = {
                "shape": list(parameter.shape),
                "numel": parameter.numel(),
                "terms": entries,
                "joint_connected": observed is not None,
                "joint_norm": _norm({name: observed}),
                "weighted_sum_norm": float(total.double().norm()),
                "weighted_sum_residual_max_abs": float(residual.abs().max()),
                "weighted_sum_residual_max_scaled": float(
                    (residual.abs() / (2e-5 + 2e-4 * reference.abs())).max()
                ),
                "pairs": {
                    left + "__" + right: _pair(separate[left][name], separate[right][name])
                    for left, right in combinations(terms, 2)
                },
            }
        global_pairs: dict[str, Any] = {}
        for left, right in combinations(terms, 2):
            dot = sum(_pair(separate[left][name], separate[right][name])["dot"] for name in joint)
            denominator = _norm(separate[left]) * _norm(separate[right])
            global_pairs[left + "__" + right] = {
                "raw_dot": dot,
                "weighted_dot": dot * multipliers[left] * multipliers[right],
                "cosine": dot / denominator if denominator else None,
            }
        metric_alignment: dict[str, Any] | None = None
        if all(key in data for key in ("decoder_gpu", "shifts_gpu", "truth_gpu")):
            _, metric_gradients, _ = _cached_backward(
                model, data, arm, chunk_size, weights, split, "global_gene_PD_loss"
            )
            metric_norm = _norm(metric_gradients)
            alignment: dict[str, Any] = {}
            for term, term_gradients in {**separate, "joint": joint}.items():
                dot = sum(
                    _pair(term_gradients[name], metric_gradients[name])["dot"] for name in joint
                )
                denominator = _norm(term_gradients) * metric_norm
                alignment[term] = {"dot": dot, "cosine": dot / denominator if denominator else None}
            metric_alignment = {
                "metric": "one minus canonical global gene Pearson Delta",
                "gradient_norm": metric_norm,
                "alignments": alignment,
                "optimized": False,
                "FIT_correction_caveat": "Fixed correction is fitted on FIT labels; FIT PD gradients are in-sample diagnostics",
            }
        global_projections: dict[str, Any] = {}
        for term in terms:
            dot = (
                sum(_pair(separate[term][name], joint[name])["dot"] for name in joint)
                * multipliers[term]
            )
            global_projections[term] = {
                "weighted_dot_joint": dot,
                "projection_share": dot / _norm(joint) ** 2 if _norm(joint) else None,
            }
        norm_sum = sum(multipliers[name] * _norm(separate[name]) for name in terms)
        joint_norm = _norm(joint)
        return {
            "split": split,
            "raw_terms": {name: values[name] for name in terms},
            "weighted_terms": {name: values[name] * multipliers[name] for name in terms},
            "total": values["loss"] if "teacher_identity" in terms else None,
            "available_subtotal": values["loss"],
            "total_is_response_subtotal": "teacher_identity" not in terms,
            "global_raw_gradient_norms": {name: _norm(separate[name]) for name in terms},
            "global_weighted_gradient_norms": {
                name: multipliers[name] * _norm(separate[name]) for name in terms
            },
            "global_joint_norm": joint_norm,
            "global_pairs": global_pairs,
            "global_projections": global_projections,
            "group_raw_gradient_norms": {name: _groups(separate[name]) for name in terms},
            "cancellation_fraction": 1.0 - joint_norm / norm_sum if norm_sum else None,
            "weighted_sum_residual_l2": _norm(residuals),
            "weighted_sum_residual_relative_l2": _norm(residuals) / max(joint_norm, 1e-30),
            "weighted_sum_residual_max_abs": max(
                float(value.abs().max()) for value in residuals.values() if value is not None
            ),
            "identity_roles": _roles(model, data, arm, chunk_size, weights, split, derivatives),
            "gene_metric_gradient": metric_alignment,
            "parameters": parameters,
        }
    finally:
        for name, parameter in model.named_parameters():
            parameter.grad = previous[name]
        model.train(training)


def _fixture(device: torch.device) -> tuple[Model, dict[str, Any]]:
    """Construct directed, disconnected, and multiple-incoming-edge fixture nodes."""
    nodes, hidden = 7, 8
    blocks = {"ag": torch.randn(nodes, 9, device=device)}
    masks = {"ag": torch.ones(nodes, dtype=torch.bool, device=device)}
    empty = torch.empty(0, dtype=torch.long, device=device)
    edges = {relation: (empty, empty, torch.empty(0, device=device)) for relation in RELATIONS}
    source = torch.tensor([0, 1, 2, 0], device=device)
    destination = torch.tensor([1, 2, 3, 2], device=device)
    edges["grn"] = (source, destination, torch.ones(4, device=device))
    topology = original.graph.prepare_edges(edges, nodes, device)
    fit = torch.tensor([2, 0, 4, 1], device=device)
    tune = torch.tensor([5, 6], device=device)
    memory = torch.randn(4, 5, device=device)
    keys = F.normalize(torch.randn(4, hidden, device=device), dim=1)
    data = {
        "blocks": blocks,
        "masks": masks,
        "edges": topology,
        "controls": torch.softmax(torch.randn(nodes, 64, device=device), 1),
        "indices": {"fit": fit, "tune": tune},
        "keys": keys,
        "memory": memory,
        "targets": {"fit": memory, "tune": torch.randn(2, 5, device=device)},
        "teacher_targets": {"fit": keys},
        "decoder_gpu": torch.randn(11, 5, device=device),
    }
    return Model({"ag": 9}, hidden, 2).to(device), data


def _finite_difference(model: Model, data: Data) -> dict[str, float]:
    """Check shared graph and intervention parameter derivatives by central difference."""
    checked = copy.deepcopy(model).double()
    converted = dict(data)
    for key in ("controls", "keys", "memory", "decoder_gpu"):
        converted[key] = data[key].double()
    for key in ("blocks", "targets", "teacher_targets"):
        converted[key] = {name: value.double() for name, value in data[key].items()}
    errors: dict[str, float] = {}
    for parameter_name in ("intervention.0.weight", "layers.0.source.grn.weight"):
        parameter = dict(checked.named_parameters())[parameter_name]
        context = checked.context(converted["blocks"], converted["masks"], converted["edges"])
        z = checked.encode(
            context, converted["edges"], converted["controls"], converted["indices"]["fit"], "early"
        )
        scalar = objective(checked, z, converted)[0]
        derivative = torch.autograd.grad(scalar, parameter)[0][0, 0]
        saved = float(parameter[0, 0].detach())
        observed: list[float] = []
        for offset in (1e-5, -1e-5):
            with torch.no_grad():
                parameter[0, 0] = saved + offset
                context = checked.context(
                    converted["blocks"], converted["masks"], converted["edges"]
                )
                z = checked.encode(
                    context,
                    converted["edges"],
                    converted["controls"],
                    converted["indices"]["fit"],
                    "early",
                )
                observed.append(float(objective(checked, z, converted)[0]))
        with torch.no_grad():
            parameter[0, 0] = saved
        numerical = parameter.new_tensor((observed[0] - observed[1]) / 2e-5)
        torch.testing.assert_close(numerical, derivative, atol=1e-7, rtol=1e-3)
        errors[parameter_name] = float((numerical - derivative).abs())
    return errors


def _projection_test(model: Model, data: Data, arm: str) -> None:
    """Verify projected-correlation cache gradients and response-basis sign invariance."""
    weights = LossWeights(correlation_space="projected_gene")
    direct, cached = copy.deepcopy(model), copy.deepcopy(model)
    context = direct.context(data["blocks"], data["masks"], data["edges"])
    z = direct.encode(context, data["edges"], data["controls"], data["indices"]["fit"], arm)
    total, raw = objective(direct, z, data, weights)
    total.backward()
    _, observed, _ = _cached_backward(cached, data, arm, 2, weights)
    for name, parameter in direct.named_parameters():
        if parameter.grad is None:
            assert observed[name] is None, name
        else:
            torch.testing.assert_close(
                observed[name], parameter.grad, atol=2e-5, rtol=2e-4, msg=name
            )
    signs = data["memory"].new_tensor([1, -1, 1, -1, 1])
    rotated = dict(data)
    rotated["memory"] = data["memory"] * signs
    rotated["targets"] = {name: value * signs for name, value in data["targets"].items()}
    rotated["decoder_gpu"] = data["decoder_gpu"] * signs[None]
    rotated_total, rotated_raw = objective(direct, z.detach(), rotated, weights)
    torch.testing.assert_close(
        rotated_raw["projected_gene_corr_loss"],
        raw["projected_gene_corr_loss"],
        atol=1e-6,
        rtol=1e-6,
    )
    torch.testing.assert_close(rotated_total, total.detach(), atol=1e-6, rtol=1e-6)
    optimizer = torch.optim.AdamW(
        cached.parameters(),
        lr=0.001,
        weight_decay=0.0001,
        fused=data["memory"].device.type == "cuda",
    )
    report = exact_train_step(cached, data, arm, optimizer, 2, weights)
    assert "projected_gene_corr_loss" in report["raw_terms"]
    assert abs(sum(report["weighted_terms"].values()) - report["loss"]) < 1e-6


def self_test(device: str = "cpu") -> None:
    """Verify algebra, exact cache gradients, term composition, roles, and update equality."""
    torch.manual_seed(872)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(1)
    model, data = _fixture(torch.device(device))
    weights = LossWeights()
    results: dict[str, Any] = {}
    for arm in ("early", "late"):
        old = original.Model({"ag": 9}, 8, 2).to(device)
        old.load_state_dict(model.state_dict(), strict=True)
        context = model.context(data["blocks"], data["masks"], data["edges"])
        old_context = old.context(data["blocks"], data["masks"], data["edges"])
        encoded = model.encode(
            context, data["edges"], data["controls"], data["indices"]["fit"], arm
        )
        old_encoded = old.encode(
            old_context, data["edges"], data["controls"], data["indices"]["fit"], arm
        )
        torch.testing.assert_close(encoded, old_encoded, atol=2e-5, rtol=2e-4)
        original.objective(old, old_encoded, data)[0].backward()
        objective(model, encoded, data)[0].backward()
        for name, parameter in model.named_parameters():
            old_gradient = dict(old.named_parameters())[name].grad
            if old_gradient is None:
                assert parameter.grad is None, name
            else:
                torch.testing.assert_close(
                    parameter.grad, old_gradient, atol=2e-5, rtol=2e-4, msg=name
                )
        model.zero_grad(set_to_none=True)
        assert (
            torch.count_nonzero(
                model.encode(
                    context, data["edges"], data["controls"], data["indices"]["fit"], arm, null=True
                )
            )
            == 0
        )
        arm_errors: dict[str, Any] = {}
        for split in ("fit", "tune"):
            rows, fit_count = _rows(data, split)
            available = TERMS if split == "fit" else TERMS[:2]
            for term in (*available, None):
                direct, cached = copy.deepcopy(model), copy.deepcopy(model)
                direct_context = direct.context(data["blocks"], data["masks"], data["edges"])
                identities = direct.encode(
                    direct_context, data["edges"], data["controls"], rows, arm
                )
                query_z = identities if split == "fit" else identities[fit_count:]
                total, raw, _ = objective_terms(
                    direct, query_z, identities[:fit_count], data, split, weights
                )
                (total if term is None else raw[term]).backward()
                _, observed, _ = _cached_backward(cached, data, arm, 2, weights, split, term)
                error = 0.0
                for name, parameter in direct.named_parameters():
                    if parameter.grad is None:
                        assert observed[name] is None, name
                    else:
                        torch.testing.assert_close(
                            observed[name], parameter.grad, atol=2e-5, rtol=2e-4, msg=name
                        )
                        observed_value = observed[name]
                        assert observed_value is not None
                        error = max(error, float((observed_value - parameter.grad).abs().max()))
                arm_errors[split + "/" + str(term)] = error
            before = {name: value.clone() for name, value in model.state_dict().items()}
            rng = torch.get_rng_state().clone()
            trace = trace_gradients(model, data, arm, 2, weights, split)
            assert trace["weighted_sum_residual_relative_l2"] < 2e-4
            assert trace["identity_roles"]["sum_residual_relative_l2"] < 2e-4
            assert trace["identity_roles"]["terms"]["coefficient_MSE"][
                "dropped_donor_would_fail_composition_gate"
            ]
            if split == "fit":
                assert (
                    trace["identity_roles"]["terms"]["teacher_identity"]["donor_connected"] is False
                )
            assert torch.equal(rng, torch.get_rng_state())
            for name, value in model.state_dict().items():
                assert torch.equal(before[name], value), name
        direct, cached = copy.deepcopy(model), copy.deepcopy(model)
        first = torch.optim.AdamW(
            direct.parameters(), lr=0.001, weight_decay=0.0001, fused=device == "cuda"
        )
        second = torch.optim.AdamW(
            cached.parameters(), lr=0.001, weight_decay=0.0001, fused=device == "cuda"
        )
        context = direct.context(data["blocks"], data["masks"], data["edges"])
        z = direct.encode(context, data["edges"], data["controls"], data["indices"]["fit"], arm)
        objective(direct, z, data, weights)[0].backward()
        torch.nn.utils.clip_grad_norm_(direct.parameters(), 5.0)
        first.step()
        exact_train_step(cached, data, arm, second, 2, weights)
        for name, parameter in cached.named_parameters():
            torch.testing.assert_close(
                parameter, dict(direct.named_parameters())[name], atol=2e-5, rtol=2e-4, msg=name
            )
        _projection_test(model, data, arm)
        results[arm] = arm_errors
    finite_difference = _finite_difference(model, data)
    print(
        "LOSS_MODEL_SELF_TEST",
        json.dumps(
            {
                "device": device,
                "passed": True,
                "gradient_max_abs": results,
                "finite_difference_errors": finite_difference,
            }
        ),
        flush=True,
    )


def main() -> None:
    """Run the bounded CPU or CUDA fixture without loading any research data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.self_test:
        self_test(args.device)


if __name__ == "__main__":
    main()
