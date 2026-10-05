"""Build frozen control probabilities and response shifts from fitted control inputs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from rico.domain.control_state import PerturbationSplitOrder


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
    observed_tensor = torch.as_tensor(observed, device=device).double()
    if observed_tensor.ndim != 2 or len(observed_tensor) != len(partitions.fit):
        raise ValueError("Observed FIT control dimensions differ")
    if (
        decoder.shape != (64, observed_tensor.shape[1])
        or not np.isfinite(decoder).all()
    ):
        raise ValueError("Control cluster decoder dimensions differ")
    design = torch.cat(
        (observed_tensor, observed_tensor.new_ones(len(observed_tensor), 1)), 1
    )
    penalty = torch.eye(design.shape[1], dtype=torch.float64, device=device) * 100.0
    penalty[-1, -1] = 0.0
    beta = torch.linalg.solve(design.T @ design + penalty, design.T @ target)
    mean = probabilities["fit"].mean(0)
    scale = np.maximum(probabilities["fit"].std(0), 1e-6)
    control, shifts = {}, {}
    for split, values in probabilities.items():
        control[split] = torch.as_tensor((values - mean) / scale, device=device)
        predicted = (
            torch.as_tensor(values, device=device)
            @ torch.as_tensor(decoder, device=device).float()
        ).double()
        shifts[split] = (
            torch.cat((predicted, predicted.new_ones(len(predicted), 1)), 1) @ beta
        ).float()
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
    if not torch.isfinite(beta).all() or not np.isfinite(full_family).all():
        raise ValueError("Control coordinates and shift weights must be finite")
    return {
        "control": control,
        "shift": shifts,
        "control_family": torch.as_tensor(full_family, device=device),
        "control_model": {
            name: torch.as_tensor(value, device=device)
            for name, value in weights.items()
        },
        "shift_beta": beta,
    }
