"""Native Viper training for the selected asymmetric encoder."""

from __future__ import annotations

import json

import numpy as np
import torch
from torch import Tensor
from viper.randomness import capture_main_process_rng
from viper.resume import (
    DataLoaderConfiguration,
    DataLoaderResumeState,
    ResumeState,
    save_resume_state,
)
from viper.stages import StageContext, train

from rico.domain.hopfield.asymmetric.training import fit_encoder
from rico.domain.mil.serialization import save_tensor_file
from rico.loss.hopfield.objective import LossWeights
from rico.stages.hopfield.config import HopfieldTrainConfig


@train(config=HopfieldTrainConfig)
def train_encoder(context: StageContext[HopfieldTrainConfig]) -> None:
    """Train on FIT and save the TUNE-selected encoder with its resume state."""
    data = torch.load(
        context.inputs["fit_data"], map_location="cuda", weights_only=True
    )
    queries = torch.load(
        context.inputs["queries"], map_location="cuda", weights_only=True
    )
    validation = torch.load(
        context.inputs["validation"], map_location="cuda", weights_only=True
    )
    if validation["ids"] != queries["ids_tune"]:
        raise ValueError("Validation identities differ")
    key = torch.load(context.inputs["keys"], map_location="cuda", weights_only=True)[
        "key"
    ]
    reference = torch.load(
        context.inputs["teacher"], map_location="cuda", weights_only=True
    )["reference"]
    calibration = json.loads(context.inputs["calibration"].read_text())
    weights = LossWeights(**calibration["weights"]).for_objective(
        context.config.objective
    )

    def loss(
        sim: Tensor,
        ref: Tensor,
        values: Tensor,
        target: Tensor,
        temperature: float,
        weights: LossWeights,
        epoch: int,
    ) -> None:
        """Record the FIT scalar from the same tensors used for the update."""
        context.metrics["hopfield_objective"].record(
            similarity=sim,
            reference=ref,
            values=values,
            target=target,
            temperature=temperature,
            weights=weights,
            epoch=epoch,
            step=epoch,
        )

    def selection(prediction: Tensor, target: Tensor, epoch: int) -> None:
        """Record the checkpoint-selection correlation at its observed epoch."""
        context.metrics["hopfield_selection_pearson"].record(
            predictions=prediction, targets=target, epoch=epoch, step=epoch
        )

    checkpoint, terminal, prediction, history = fit_encoder(
        data,
        key,
        reference,
        weights,
        queries,
        validation["truth"],
        context.config,
        measure_loss=loss,
        measure_selection=selection,
    )
    save_tensor_file(context.outputs["model"], checkpoint)
    save_resume_state(
        context.outputs["resume_state"],
        ResumeState(
            optimizer_state=terminal,
            main_process_rng=capture_main_process_rng(
                context.numpy_generators, capture_legacy_global=True
            ),
            dataloader=DataLoaderResumeState(
                configuration=DataLoaderConfiguration(workers=0),
                state_dict=dict(
                    completed_epoch=context.config.epochs,
                    next_epoch=context.config.epochs + 1,
                ),
            ),
        ),
    )
    np.savez_compressed(
        context.outputs["predictions"],
        prediction=prediction.numpy(),
        target=validation["truth"].cpu().numpy(),
        perts=np.asarray(queries["ids_tune"]),
        genes=np.asarray(queries["gene_ids"]),
    )
    context.outputs["selection"].write_text(
        json.dumps(dict(policy=checkpoint["policy"], history=history), indent=2) + "\n"
    )
