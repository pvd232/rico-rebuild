"""Predict both splits with all three certified checkpoints on a local device.

`predict_checkpoint` uses the existing Hopfield encoder and calibrated retrieval.
`predict_certified` is the Viper stage that writes immutable per-seed predictions.

Execution: run through `python -m archive.source.viper_reuse_hopfield_20261010.run_check
--label candidate --device mps` from the repository root. All weights stay frozen.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from pydantic import Field
from viper.config import BuildConfig
from viper.stages import StageContext, build

from rico.domain.hopfield.asymmetric.retrieval import calibrated_weights, views
from rico.domain.hopfield.model import HopfieldEncoder, configure_reproducible_torch

SEEDS = (123457, 123458, 123459)
SPLITS = ("tune", "hold")


class LocalPredictionConfig(BuildConfig):
    """Select the local device for checkpoint-only inference."""

    device: Literal["cpu", "mps", "cuda"] = Field(
        description="Torch device used to encode donors and both query splits."
    )


def load_predictions(path: Path) -> Path:
    """Return the verified directory containing per-seed prediction files."""
    if not path.is_dir():
        raise ValueError("Prediction bundle is not a directory")
    return path


def predict_checkpoint(
    checkpoint: Path,
    fit_data: dict[str, Any],
    queries: dict[str, Any],
    donor_keys: torch.Tensor,
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Apply one saved encoder and policy to both ordered query splits."""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = HopfieldEncoder(192, saved["hidden_dim"], saved["latent_dim"]).to(device)
    model.load_state_dict(saved["state_dict"], strict=True)
    model.eval()
    donor_keys = donor_keys.to(device)
    response_values = fit_data["values"].to(device)
    predictions = {}
    with torch.no_grad():
        donors = model(views(torch.zeros_like(donor_keys), donor_keys))
        for split in SPLITS:
            query = model(views(queries["family_" + split].to(device)))
            weights = calibrated_weights(query @ donors.T, saved["policy"])
            predictions[split] = (
                (weights @ response_values + queries["shift_" + split].to(device))
                .cpu()
                .numpy()
            )
    return predictions


@build(config=LocalPredictionConfig)
def predict_certified(context: StageContext[LocalPredictionConfig]) -> None:
    """Persist six predictions from frozen weights and synchronized compute time."""
    device = torch.device(str(context.config.device))
    configure_reproducible_torch(123457, device)
    fit_data = torch.load(
        context.inputs["fit_data"], map_location="cpu", weights_only=True
    )
    queries = torch.load(
        context.inputs["queries"], map_location="cpu", weights_only=True
    )
    donor_keys = torch.load(
        context.inputs["keys"], map_location="cpu", weights_only=True
    )["key"]
    destination = context.outputs["predictions"]
    destination.mkdir(parents=True, exist_ok=True)
    compute_seconds = {}
    for seed in SEEDS:
        if device.type == "cuda":
            torch.cuda.synchronize()
        elif device.type == "mps":
            torch.mps.synchronize()
        started = time.perf_counter()
        predictions = predict_checkpoint(
            context.inputs[f"checkpoint_{seed}"], fit_data, queries, donor_keys, device
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        elif device.type == "mps":
            torch.mps.synchronize()
        compute_seconds[str(seed)] = time.perf_counter() - started
        for split in SPLITS:
            with (destination / f"seed_{seed}_{split}.npz").open("xb") as stream:
                np.savez_compressed(
                    stream,
                    prediction=predictions[split],
                    perts=np.asarray(queries["ids_" + split]).astype(str),
                    genes=np.asarray(queries["gene_ids"]).astype(str),
                )
    (destination / "compute.json").write_text(
        json.dumps(
            {"device": str(device), "compute_seconds": compute_seconds}, indent=2
        )
        + "\n"
    )
