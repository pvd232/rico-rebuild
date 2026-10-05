"""Build frozen control probabilities and response shifts from fitted control inputs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from rico.domain.control_state import PerturbationSplitOrder
from rico.metrics.pearson import pearson_delta_torch


def _shift_weights(
    design: torch.Tensor, target: torch.Tensor, penalty: float
) -> torch.Tensor:
    """Fit control-to-gene ridge weights with an unpenalized intercept."""
    regularizer = (
        torch.eye(design.shape[1], dtype=design.dtype, device=design.device) * penalty
    )
    regularizer[-1, -1] = 0.0
    return torch.linalg.solve(design.T @ design + regularizer, design.T @ target)


def _fit_shifts(
    observed: torch.Tensor,
    decoder: np.ndarray,
    probabilities: dict[str, np.ndarray],
    target: torch.Tensor,
    tune_target: torch.Tensor,
) -> dict[str, object]:
    """Keep MIL's fixed penalty and select Hopfield's FIT-fitted map on TUNE."""
    design = torch.cat((observed, observed.new_ones(len(observed), 1)), 1)
    predicted = {
        name: (
            torch.as_tensor(value, device=observed.device)
            @ torch.as_tensor(decoder, device=observed.device).float()
        ).double()
        for name, value in probabilities.items()
    }
    query = {
        name: torch.cat((value, value.new_ones(len(value), 1)), 1)
        for name, value in predicted.items()
    }
    mil_beta = _shift_weights(design, target, 100.0)
    candidates = []
    best_score = -float("inf")
    hopfield_beta = mil_beta
    selected_penalty = 100.0
    for penalty in (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0):
        beta = _shift_weights(design, target, penalty)
        score = pearson_delta_torch(
            (query["tune"] @ beta).float(), tune_target, device=str(observed.device)
        )
        candidates.append({"penalty": penalty, "tune_correlation": score})
        if score > best_score:
            best_score, selected_penalty, hopfield_beta = score, penalty, beta
    if not all(torch.isfinite(beta).all() for beta in (mil_beta, hopfield_beta)):
        raise ValueError("Control shift weights must be finite")
    return {
        "shift": {name: (value @ mil_beta).float() for name, value in query.items()},
        "shift_beta": mil_beta,
        "hopfield_shift": {
            name: (value @ hopfield_beta).float()
            for name, value in {**query, "fit": design}.items()
        },
        "hopfield_shift_beta": hopfield_beta,
        "hopfield_shift_selection": {
            "penalty": selected_penalty,
            "candidates": candidates,
            "refit_on_tune": False,
        },
    }


def _probabilities(
    distribution: Path, partitions: PerturbationSplitOrder
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Read split-aligned probabilities, observed FIT controls and fitted MLP weights."""
    with np.load(distribution, allow_pickle=False) as archive:
        probabilities = {}
        for split, names in (
            ("fit", partitions.fit),
            ("tune", partitions.tune),
            ("hold", partitions.hold),
        ):
            if archive["perts_" + split].astype(str).tolist() != list(names):
                raise ValueError("Control probability perturbation order differs")
            value = archive["cluster_probability_" + split]
            if value.shape != (len(names), 64) or not np.isfinite(value).all():
                raise ValueError(
                    "Control probabilities require 64 finite cluster columns"
                )
            if (value < 0).any() or not np.allclose(
                value.sum(1), 1.0, rtol=1e-5, atol=1e-5
            ):
                raise ValueError("Control probability rows must be distributions")
            probabilities[split] = value.copy()
        weights = {
            name: archive[name].copy()
            for name in archive.files
            if name.startswith("mlp.")
        }
        if not weights:
            raise ValueError("Control distribution requires fitted MLP weights")
        return (
            probabilities,
            archive["ctrl19_fit"].copy(),
            archive["cluster_decoder"].copy(),
            weights,
        )


@torch.no_grad()
def build_control_components(
    *,
    family: Path,
    distribution: Path,
    populations: Path,
    partitions: PerturbationSplitOrder,
    device: str,
) -> dict[str, object]:
    """Fit the response shift on FIT means and apply it to all query partitions."""
    probabilities, observed, decoder, weights = _probabilities(distribution, partitions)
    with np.load(populations, allow_pickle=False) as archive:
        if archive["perturbation_labels"].astype(str).tolist() != list(
            partitions.fit + partitions.tune
        ):
            raise ValueError(
                "Shift responses require exactly FIT and TUNE perturbations"
            )
        truth, residuals = archive["global_control_truth"], archive["residuals"]
        if (
            truth.ndim != 2
            or truth.shape != residuals.shape
            or len(truth) != len(partitions.fit + partitions.tune)
        ):
            raise ValueError("Shift response dimensions differ")
        target = torch.as_tensor(
            (truth[: len(partitions.fit)] - residuals[: len(partitions.fit)]).copy(),
            device=device,
        ).double()
        tune_target = torch.as_tensor(
            (truth[len(partitions.fit) :] - residuals[len(partitions.fit) :]).copy(),
            device=device,
        )
    observed_tensor = torch.as_tensor(observed, device=device).double()
    if observed_tensor.ndim != 2 or len(observed_tensor) != len(partitions.fit):
        raise ValueError("Observed FIT control dimensions differ")
    if not all(
        torch.isfinite(value).all() for value in (observed_tensor, target, tune_target)
    ):
        raise ValueError("Observed controls and response shift targets must be finite")
    if (
        decoder.shape != (64, observed_tensor.shape[1])
        or not np.isfinite(decoder).all()
    ):
        raise ValueError("Control cluster decoder dimensions differ")
    shifts = _fit_shifts(observed_tensor, decoder, probabilities, target, tune_target)
    mean = probabilities["fit"].mean(0)
    scale = np.maximum(probabilities["fit"].std(0), 1e-6)
    control = {
        split: torch.as_tensor((values - mean) / scale, device=device)
        for split, values in probabilities.items()
    }
    with np.load(family, allow_pickle=False) as archive:
        for split, names in (
            ("fit", partitions.fit),
            ("tune", partitions.tune),
            ("hold", partitions.hold),
        ):
            if archive["perts_" + split].astype(str).tolist() != list(names):
                raise ValueError("Control Family64 perturbation order differs")
        full_family = np.concatenate(
            [
                archive[name]
                for name in ("family64_fit", "family64_tune", "family64_hold_proxy")
            ]
        )
    if full_family.shape != (
        len(partitions.fit + partitions.tune + partitions.hold),
        64,
    ):
        raise ValueError("Control Family64 dimensions differ")
    if not np.isfinite(full_family).all():
        raise ValueError("Control coordinates must be finite")
    return {
        "control": control,
        **shifts,
        "perturbations": {
            split: list(getattr(partitions, split)) for split in probabilities
        },
        "control_family": torch.as_tensor(full_family, device=device),
        "control_model": {
            name: torch.as_tensor(value, device=device)
            for name, value in weights.items()
        },
    }
