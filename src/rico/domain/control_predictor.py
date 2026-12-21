"""Build frozen control probabilities and response shifts from fitted control inputs."""

from __future__ import annotations

import numpy as np
import torch

from rico.domain.control_state import PerturbationSplitOrder
from rico.domain.mil.serialization import load_tensor_file
from rico.files import FileSource, open_binary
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
    return _fit_response_maps(design, query, target, tune_target)


def _fit_response_maps(
    design: torch.Tensor,
    query: dict[str, torch.Tensor],
    target: torch.Tensor,
    tune_target: torch.Tensor,
) -> dict[str, object]:
    """Fit MIL and TUNE-selected Hopfield corrections on the declared FIT design."""
    mil_beta = _shift_weights(design, target, 100.0)
    candidates = []
    best_score = -float("inf")
    hopfield_beta = mil_beta
    selected_penalty = 100.0
    for penalty in (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0):
        beta = _shift_weights(design, target, penalty)
        score = pearson_delta_torch((query["tune"] @ beta).float(), tune_target)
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


def _control_features(
    family: FileSource, partitions: PerturbationSplitOrder
) -> dict[str, np.ndarray]:
    """Check the control predictor inputs before combining the three splits.

    The number of annotation-derived coordinates is
    independent of the number of output clusters.
    """
    result = {}
    with open_binary(family) as stream, np.load(stream, allow_pickle=False) as archive:
        for split, names, key in (
            ("fit", partitions.fit, "family_fit"),
            ("tune", partitions.tune, "family_tune"),
            ("hold", partitions.hold, "family_hold_proxy"),
        ):
            if archive["perts_" + split].astype(str).tolist() != list(names):
                raise ValueError("Control Family perturbation order differs")
            values = archive[
                key if key in archive else key.replace("family_", "family64_")
            ]
            if (
                values.ndim != 2
                or len(values) != len(names)
                or not values.shape[1]
                or not np.isfinite(values).all()
            ):
                raise ValueError(
                    "Expected one finite control feature vector per perturbation"
                )
            result[split] = values
    if len({v.shape[1] for v in result.values()}) != 1:
        raise ValueError("Control feature widths differ between partitions")
    return result


@torch.no_grad()
def build_control_shift_baselines(
    *,
    components: FileSource,
    family: FileSource,
    populations: FileSource,
    partitions: PerturbationSplitOrder,
    device: str,
) -> dict[str, dict[str, object]]:
    """Vary only the correction; preserve common MLP conditioning and OT targets.

    Direct ridge uses the same clean control Family as the distribution MLP.
    FIT outcomes fit coefficients; TUNE selects Hopfield's ridge penalty.
    Neither baseline reads HOLD outcomes.
    """
    base = load_tensor_file(components, device=device)
    features = {}
    for split, block in _control_features(family, partitions).items():
        values = torch.as_tensor(block, device=device).double()
        features[split] = torch.cat((values, values.new_ones(len(values), 1)), 1)
    if base["perturbations"] != {
        split: list(getattr(partitions, split)) for split in features
    }:
        raise ValueError("Control baseline component order differs")
    with (
        open_binary(populations) as stream,
        np.load(stream, allow_pickle=False) as archive,
    ):
        if archive["perturbation_labels"].astype(str).tolist() != list(
            partitions.fit + partitions.tune
        ):
            raise ValueError("Control baseline targets require FIT and TUNE only")
        truth = archive["global_control_truth"]
        residuals = archive["residuals"]
        if (
            truth.ndim != 2
            or truth.shape != residuals.shape
            or len(truth) != len(partitions.fit + partitions.tune)
            or not np.isfinite(truth).all()
            or not np.isfinite(residuals).all()
        ):
            raise ValueError("Control baseline target dimensions or values differ")
        correction = torch.as_tensor((truth - residuals).copy(), device=device).double()
    maps = _fit_response_maps(
        features["fit"],
        features,
        correction[: len(partitions.fit)],
        correction[len(partitions.fit) :].float(),
    )
    direct = {**base, **maps, "correction_method": "direct_ridge"}
    zero = {
        name: value
        for name, value in base.items()
        if name not in {"shift_beta", "hopfield_shift_beta", "hopfield_shift_selection"}
    }
    for key in ("shift", "hopfield_shift"):
        zero[key] = {split: torch.zeros_like(base[key][split]) for split in features}
    zero["correction_method"] = "zero"
    return {"direct_ridge": direct, "zero": zero}


def _probabilities(
    distribution: FileSource, partitions: PerturbationSplitOrder
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Read split-aligned probabilities, observed FIT controls and fitted MLP weights."""
    with (
        open_binary(distribution) as stream,
        np.load(stream, allow_pickle=False) as archive,
    ):
        decoder = archive["cluster_decoder"].copy()
        if decoder.ndim != 2 or len(decoder) < 2:
            raise ValueError("Expected at least two control cluster centroids")
        probabilities = {}
        for split, names in (
            ("fit", partitions.fit),
            ("tune", partitions.tune),
            ("hold", partitions.hold),
        ):
            if archive["perts_" + split].astype(str).tolist() != list(names):
                raise ValueError("Control probability perturbation order differs")
            value = archive["cluster_probability_" + split]
            if (
                value.shape != (len(names), len(decoder))
                or not np.isfinite(value).all()
            ):
                raise ValueError(
                    "Control probabilities must have one finite column per cluster"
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
            archive["control_fit" if "control_fit" in archive else "ctrl19_fit"].copy(),
            decoder,
            weights,
        )


@torch.no_grad()
def build_control_components(
    *,
    family: FileSource,
    distribution: FileSource,
    populations: FileSource,
    partitions: PerturbationSplitOrder,
    device: str,
) -> dict[str, object]:
    """Fit the response shift on FIT means and apply it to all query partitions."""
    probabilities, observed, decoder, weights = _probabilities(distribution, partitions)
    with (
        open_binary(populations) as stream,
        np.load(stream, allow_pickle=False) as archive,
    ):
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
        decoder.shape != (probabilities["fit"].shape[1], observed_tensor.shape[1])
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
    blocks = _control_features(family, partitions)
    full_family = np.concatenate([blocks[s] for s in ("fit", "tune", "hold")])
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
