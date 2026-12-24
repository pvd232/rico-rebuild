"""Observational process-routing interventions on a declared evaluation split."""

from dataclasses import dataclass

import torch

from rico.metrics.pearson import pearson_rows

from .go_prototypes import GOPrototypeEncoder
from .programs import spectral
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
    all_zero: torch.Tensor
    contribution_rms: torch.Tensor
    prediction: torch.Tensor
    zero_prediction: torch.Tensor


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

    prediction = decoder(coefficients, activity, gate_logits=logits) + residual
    zero_prediction = (
        decoder(coefficients, torch.zeros_like(activity), gate_logits=logits) + residual
    )
    score = pearson_rows(prediction, targets)
    without = []
    contributions = []
    for i in range(program.fields):
        masked = activity.clone()
        masked[:, :, i] = 0
        forced = decoder(coefficients, masked, gate_logits=logits) + residual
        without.append(pearson_rows(forced, targets))
        contributions.append((prediction - forced).square().mean(1).sqrt())
    return ProcessInterventions(
        support=support,
        field_rms=activity.square().mean(1).sqrt(),
        effective_weights=weights,
        score=score,
        without=torch.stack(without, dim=1),
        constant=pearson_rows(constant + residual, targets),
        all_zero=pearson_rows(zero_prediction, targets),
        contribution_rms=torch.stack(contributions, dim=1),
        prediction=prediction,
        zero_prediction=zero_prediction,
    )


def field_factor_stats(
    model: PriorWeightedDonorRetrieval, *, gradients: bool = False
) -> torch.Tensor:
    """Per-source U, A and seeded-role L2 norms (or gradient norms)."""
    activity = model.activity
    role = activity.activities_encoder.seed_logits
    params = (
        activity.U.split(activity.sizes, 0),
        activity.A.chunk(activity.fields, 1),
        tuple(role.reshape(activity.fields, -1).unbind(0)),
    )
    if gradients:
        if any(p.grad is None for p in (activity.U, activity.A, role)):
            raise ValueError("A process parameter did not receive gradients")
        assert (
            activity.U.grad is not None
            and activity.A.grad is not None
            and role.grad is not None
        )
        params = (
            activity.U.grad.split(activity.sizes, 0),
            activity.A.grad.chunk(activity.fields, 1),
            tuple(role.grad.reshape(activity.fields, -1).unbind(0)),
        )
    return torch.stack(
        [
            torch.stack([torch.linalg.vector_norm(x.detach()) for x in field])
            for field in params
        ],
        dim=1,
    )


def effective_rank(weight: torch.Tensor) -> torch.Tensor:
    """Participation ratio of squared singular values; zero map has effective rank zero."""
    values = torch.linalg.eigvalsh(
        weight.detach().double().T @ weight.detach().double()
    ).clamp_min(0)
    return values.sum().square() / values.square().sum().clamp_min(1e-20)


@torch.no_grad()
def fit_state_support(
    model: PriorWeightedDonorRetrieval, fit_count: int
) -> dict[str, object]:
    """Count directly seeded FIT states once, independently of pooled representation."""
    program = model.activity
    source = program.activities_encoder.source
    if source is None:
        raise ValueError("Six-source diagnostics require source labels")
    rows = torch.arange(fit_count, device=program.basis.device)
    counts = torch.zeros(len(source), device=source.device, dtype=torch.long)
    for batch in rows.split(128):
        counts += (program.activities_encoder(batch) != 0).sum(0)
    summaries = []
    for field in range(program.fields):
        selected = counts[source == field]
        summaries.append(
            torch.stack(
                (
                    (selected > 0).sum(),
                    ((selected > 0) & (selected <= 2)).sum(),
                    (selected == 0).sum(),
                )
            )
        )
    rank = torch.stack(
        [
            torch.stack([effective_rank(u), effective_rank(a)])
            for u, a in zip(
                program.factors().split(program.sizes, 0),
                program.A.chunk(program.fields, 1),
                strict=True,
            )
        ]
    )
    prototype = (
        {
            "prototype_norm": float(program.C.norm()),
            "prototype_shared_norm": float(program.shared().norm()),
            "prototype_effective_spectral": [
                float(spectral(u)) for u in program.factors().split(program.sizes, 0)
            ],
        }
        if isinstance(program, GOPrototypeEncoder)
        else {}
    )
    return dict(
        **prototype,
        fit_state_support_columns=["supported", "rare_1_or_2", "unseen"],
        fit_state_support=torch.stack(summaries).cpu().tolist(),
        factor_rank_columns=["U", "A"],
        factor_effective_rank=rank.cpu().tolist(),
        field_norm_columns=["U", "A", "seed_role"],
        field_parameter_norm=field_factor_stats(model).cpu().tolist(),
    )
