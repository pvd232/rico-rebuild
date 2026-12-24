"""Observational process-routing interventions on a declared evaluation split."""

from dataclasses import dataclass

import torch

from rico.metrics.pearson import pearson_rows

from .retrieval import PriorWeightedDonorRetrieval


@dataclass(frozen=True)
class ProcessInterventions:
    """Each score represents one perturbation; field columns follow encoder order."""

    support: torch.Tensor
    field_rms: torch.Tensor
    effective_weights: torch.Tensor
    score: torch.Tensor
    without: torch.Tensor
    constant: torch.Tensor


@torch.no_grad()
def process_interventions(
    model: PriorWeightedDonorRetrieval,
    coefficients: torch.Tensor,
    rows: torch.Tensor,
    query: torch.Tensor,
    targets: torch.Tensor,
    residual: torch.Tensor,
) -> ProcessInterventions:
    """Zero one field at a time without redistributing its gain; compare fixed routing.

    Supply the same already-computed non-program residual correction to each
    intervention. This measures conditional inference effects, not retraining.
    """
    program = model.activity
    decoder = model.shared_decoder
    activity = program(rows)
    support = activity.abs().amax(1) > 0
    logits = program.gate_logits(query)
    weights = decoder.activity_weights(
        logits if program.routing == "relative" else None
    )
    if program.routing == "historical_sigmoid":
        if logits is None:
            raise ValueError("Historical P7 requires gate logits")
        gate = logits.sigmoid()
        mean = (gate * support).sum(0) / support.sum(0).clamp_min(1)
        constant = decoder(coefficients, activity * mean[None, None, :])
        activity = activity * gate[:, None, :]
        weights = weights * gate
        logits = None
    else:
        constant = decoder(coefficients, activity)
        if weights.ndim == 1:
            weights = weights.expand(len(rows), -1)

    score = pearson_rows(
        decoder(coefficients, activity, gate_logits=logits) + residual, targets
    )
    without = []
    for i in range(program.fields):
        masked = activity.clone()
        masked[:, :, i] = 0
        without.append(
            pearson_rows(
                decoder(coefficients, masked, gate_logits=logits) + residual, targets
            )
        )
    return ProcessInterventions(
        support=support,
        field_rms=activity.square().mean(1).sqrt(),
        effective_weights=weights,
        score=score,
        without=torch.stack(without, dim=1),
        constant=pearson_rows(constant + residual, targets),
    )
