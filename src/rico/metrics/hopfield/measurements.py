"""Measure Hopfield training loss on FIT and expression prediction accuracy on TUNE."""

from __future__ import annotations

import torch
from torch import Tensor
from viper.metrics import metric

from rico.loss.hopfield.objective import (
    LossWeights,
    loss_terms,
    weighted_loss,
)
from rico.metrics.pearson import pearson_delta_torch


@metric(metric_id="hopfield_objective")
def hopfield_objective(
    similarity: Tensor,
    reference: Tensor,
    values: Tensor,
    target: Tensor,
    temperature: float,
    donor_kl: float,
    matched_gene_mse: float,
) -> float:
    """Recompute the training loss across all FIT perturbations.

    For each training perturbation, predict its expression change from the
    measured responses of other training perturbations. In ``donor_kl``, a
    donor is a training perturbation that supplies one of those responses.
    Masking the diagonal excludes the perturbation's own response.

    The teacher assigns weights from similarities between reconstructed
    expression profiles. The KL term compares these weights in ``reference``
    with the model's retrieval probabilities. The MSE term compares the
    weighted average of ``values`` with the measured response in ``target``.
    Scale each term by its corresponding loss coefficient and sum the results.
    """
    weights = LossWeights(donor_kl=donor_kl, matched_gene_mse=matched_gene_mse)
    with torch.no_grad():
        terms = loss_terms(
            similarity,
            reference,
            values,
            target,
            temperature,
        )

        return float(weighted_loss(terms, weights))


@metric(metric_id="hopfield_selection_pearson")
def hopfield_selection_pearson(
    predictions: Tensor,
    targets: Tensor,
) -> float:
    """Score the retrieval settings selected at one training epoch.

    For each TUNE perturbation, correlate predicted and measured changes
    across genes. Average the correlations in float64 on the prediction device, using
    the same calculation that ranks the candidate settings.
    """
    return pearson_delta_torch(predictions, targets)
