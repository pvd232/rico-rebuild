"""Fit the Hopfield response dictionary on the shared original-cell FIT population."""

from __future__ import annotations

import numpy as np
import torch

from rico.config import ResponseProgramBankConfig
from rico.domain.control_state import PerturbationSplitOrder
from rico.domain.mil.serialization import file_sha256
from rico.domain.response_programs import fit_response_dictionary
from rico.files import FileSource, open_binary
from rico.solvers.ridge import prepare_ridge_encoder


def fit_hopfield_dictionary(
    populations: FileSource,
    partitions: PerturbationSplitOrder,
    config: ResponseProgramBankConfig,
    *,
    device: str,
) -> dict[str, object]:
    """Fit signed programs and encode observed FIT effects through their centered decoder."""
    if config.refit_scope != "fit_only":
        raise ValueError("Hopfield dictionary fitting requires FIT-only supervision")
    with (
        open_binary(populations) as stream,
        np.load(stream, allow_pickle=False) as archive,
    ):
        if archive["perturbation_labels"].astype(str).tolist() != list(
            partitions.fit + partitions.tune
        ):
            raise ValueError("Hopfield response population order differs")
        residuals = archive["residuals"][: len(partitions.fit)].copy()
        genes = archive["response_gene_ids"].astype(str).tolist()
    if (
        residuals.shape != (len(partitions.fit), config.expected_gene_count)
        or len(genes) != config.expected_gene_count
    ):
        raise ValueError("Hopfield response dictionary gene dimensions differ")
    if len(set(genes)) != len(genes) or not np.isfinite(residuals).all():
        raise ValueError("Hopfield response genes must be unique and effects finite")
    fitted = fit_response_dictionary(residuals, config, device=device)
    centered = fitted.programs - fitted.programs.mean(0, keepdims=True)
    encoder = prepare_ridge_encoder(
        centered, ridge=config.projection_ridge, device=device
    )
    coefficients = torch.as_tensor(residuals, device=device) @ encoder.projection
    return {
        "decoder": torch.from_numpy(fitted.programs),
        "coefficient_fit": coefficients,
        "gene_ids": genes,
        "perturbations": list(partitions.fit),
        "population_sha256": file_sha256(populations),
    }
