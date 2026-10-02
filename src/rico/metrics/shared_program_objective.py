"""Recompute the predictor objective from tensor-level model outputs and targets."""
import torch
from viper.config import MetricConfig
from viper.metrics import MetricContext, metric
from rico.domain.shared_program.objective import ObjectiveInputs, compute_objective


@metric(metric_id='shared_program_objective', mode='stateless')
def shared_program_objective(context: MetricContext[MetricConfig], batch: ObjectiveInputs) -> float:
    if not isinstance(batch, ObjectiveInputs):
        raise TypeError('Expected tensor-level ObjectiveInputs, not precomputed loss terms')
    with torch.no_grad():
        total = compute_objective(batch.detached()).total
    if not bool(torch.isfinite(total)):
        raise ValueError('Nonfinite predictor objective')
    return float(total.detach().cpu())
