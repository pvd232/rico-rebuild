"""Proto4 objective math for the Step02 MIL trainer.

Context and purpose:
This module contains the proto4 retrieval logits, coefficient decode path,
negative sampling, and loss-term construction used by the proto4 student fit
loop.

Top-level functions:
`build_proto4_logits()` builds donor logits from prototypes and teacher rows.
`predict_proto4_coefficients()` decodes donor logits into coefficient rows.
`prototype_spread_loss()` penalizes pairwise similarity when multiple slots exist.
`build_proto4_loss_terms()` returns the proto4 loss terms for one minibatch.
`reduce_proto4_loss()` combines the configured proto4 loss terms.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from experiments.v1938_sota_clean_repro.src.shared.metrics import row_corr_torch
from experiments.v1938_sota_clean_repro.src.step02.mil_proto.prepare import Proto4TrainBundle
from experiments.v1938_sota_clean_repro.src.step02.mil_proto.spec import Proto4VariantSpec
from experiments.v1938_sota_clean_repro.src.step02.mil_proto.transforms import Proto4AuxiliaryTargets


def ranking_negatives(
    *,
    mode: str,
    idx: torch.Tensor,
    pos: torch.Tensor,
    coeff_hard_logits: torch.Tensor | None,
    n: int,
    negative_count: int,
    generator: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    """Return negatives for random or coefficient-hard ranking loss."""
    if str(mode) == "random":
        return torch.randint(0, int(n), (idx.shape[0], int(negative_count)), generator=generator, device=device)
    if str(mode) == "hard_coeff":
        if coeff_hard_logits is None:
            raise RuntimeError("hard_coeff negatives require coefficient similarity logits")
        scores = coeff_hard_logits[idx].clone()
        scores.scatter_(1, pos, -1.0e9)
        return torch.topk(scores, k=min(int(negative_count), int(scores.shape[1])), dim=1).indices
    raise ValueError(f"unknown --student-negative-mode: {mode}")


def build_proto4_logits(
    *,
    proto: torch.Tensor,
    pi: torch.Tensor,
    z_fit: torch.Tensor,
    student_temp: float,
    eye_mask: torch.Tensor | None = None,
    structure_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build one proto4 donor-logit matrix from prototypes, mixture weights, and optional biases."""
    proto_logits = torch.einsum("bkd,md->bkm", proto, z_fit) / float(student_temp)
    logits = torch.logsumexp(proto_logits + torch.log(pi.clamp_min(1.0e-8))[:, :, None], dim=1)
    if structure_bias is not None:
        logits = logits + structure_bias
    if eye_mask is not None:
        logits = logits.masked_fill(eye_mask, -1.0e9)
    return logits


def predict_proto4_coefficients(
    *,
    logits: torch.Tensor,
    base_rows: torch.Tensor,
    value_fit: torch.Tensor,
    proto_student_value_mode: str,
) -> torch.Tensor:
    """Decode one proto4 donor-logit matrix from direct fit coefficients."""
    if str(proto_student_value_mode).strip() != "direct_coeff":
        raise ValueError("proto_student_value_mode must be direct_coeff")
    weights = torch.softmax(logits, dim=1)
    return weights @ value_fit


def prototype_spread_loss(proto: torch.Tensor) -> torch.Tensor:
    """Return mean squared off-diagonal slot similarity or zero for one slot."""
    if int(proto.shape[1]) <= 1:
        return proto.sum() * 0.0
    pair = torch.einsum("bkd,bld->bkl", proto, proto)
    offdiag = pair[:, ~torch.eye(proto.shape[1], dtype=torch.bool, device=proto.device)]
    return torch.mean(torch.square(offdiag))


def build_proto4_loss_terms(
    *,
    pooled: torch.Tensor,
    proto: torch.Tensor,
    rho_logits: torch.Tensor | None,
    logits: torch.Tensor,
    pred: torch.Tensor,
    idx: torch.Tensor,
    bundle: Proto4TrainBundle,
    aux: Proto4AuxiliaryTargets,
    spec: Proto4VariantSpec,
    generator: torch.Generator,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Return all proto4 training loss terms for one minibatch."""
    target_rows = bundle.teacher_target[idx]
    losses: dict[str, torch.Tensor] = {
        "pool": F.mse_loss(pooled, bundle.z_fit[idx]),
        "coeff": F.mse_loss(pred, bundle.coeff_fit[idx]),
        "corr": 1.0 - row_corr_torch(pred, bundle.coeff_fit[idx]).mean(),
        "attention": F.kl_div(F.log_softmax(logits, dim=1), target_rows, reduction="batchmean"),
    }
    if aux.response_graph_target_fit is not None:
        losses["response_graph"] = F.kl_div(
            F.log_softmax(logits, dim=1),
            aux.response_graph_target_fit[idx],
            reduction="batchmean",
        )
    else:
        losses["response_graph"] = torch.zeros((), dtype=torch.float32, device=device)
    if aux.family_graph_target_fit is not None:
        losses["family_graph"] = F.kl_div(
            F.log_softmax(logits, dim=1),
            aux.family_graph_target_fit[idx],
            reduction="batchmean",
        )
    else:
        losses["family_graph"] = torch.zeros((), dtype=torch.float32, device=device)
    if aux.combined_fixed_fit is not None:
        if aux.response_graph_target_fit is None:
            raise ValueError("proto_combined_graph_weight requires proto_response_graph_weight")
        losses["combined_graph"] = F.kl_div(
            F.log_softmax(logits + aux.combined_fixed_fit[idx], dim=1),
            aux.response_graph_target_fit[idx],
            reduction="batchmean",
        )
    else:
        losses["combined_graph"] = torch.zeros((), dtype=torch.float32, device=device)
    if aux.residual_mode_fit is not None:
        if rho_logits is None:
            raise RuntimeError("residual-mode target was configured but MILPrototypeStudent did not return rho logits")
        losses["residual_mode"] = F.kl_div(
            F.log_softmax(rho_logits, dim=1),
            aux.residual_mode_fit[idx].clamp_min(1.0e-8),
            reduction="batchmean",
        )
    else:
        losses["residual_mode"] = torch.zeros((), dtype=torch.float32, device=device)
    pos = torch.topk(
        target_rows,
        k=min(spec.teacher_distill_topk, target_rows.shape[1]),
        dim=1,
    ).indices
    pos_logits = torch.gather(logits, 1, pos).mean(dim=1)
    neg = ranking_negatives(
        mode=spec.negative_mode,
        idx=idx,
        pos=pos,
        coeff_hard_logits=bundle.coeff_hard_logits,
        n=int(bundle.q_fit.shape[0]),
        negative_count=spec.negative_count,
        generator=generator,
        device=device,
    )
    neg_logits = torch.gather(logits, 1, neg).mean(dim=1)
    losses["rank"] = torch.clamp(
        spec.student_ranking_margin - pos_logits + neg_logits,
        min=0.0,
    ).mean()
    losses["spread"] = prototype_spread_loss(proto)
    return losses


def reduce_proto4_loss(losses: dict[str, torch.Tensor], spec: Proto4VariantSpec) -> torch.Tensor:
    """Combine proto4 loss terms using one variant spec."""
    return (
        spec.student_z_weight * losses["pool"]
        + losses["coeff"]
        + spec.corr_loss_weight * losses["corr"]
        + spec.student_attention_kl_weight * losses["attention"]
        + spec.response_graph_weight * losses["response_graph"]
        + spec.family_graph_weight * losses["family_graph"]
        + spec.combined_graph_weight * losses["combined_graph"]
        + spec.residual_mode_weight * losses["residual_mode"]
        + spec.student_ranking_weight * losses["rank"]
        + spec.proto_spread_weight * losses["spread"]
    )
