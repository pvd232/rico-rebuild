"""Native Viper training for the selected asymmetric encoder."""

from __future__ import annotations

import json

import numpy as np
from viper.randomness import capture_main_process_rng
from viper.resume import (
    DataLoaderConfiguration,
    DataLoaderResumeState,
    ResumeState,
    save_resume_state,
)
from viper.stages import StageContext, train

from rico.domain.hopfield.asymmetric.training import fit_encoder
from rico.domain.mil.serialization import load_tensor_file, save_tensor_file
from rico.loss.hopfield.objective import LossWeights
from rico.metrics.hopfield.measurements import (
    hopfield_objective,
    hopfield_selection_pearson,
)
from rico.stages.hopfield.config import HopfieldTrainConfig


@train(config=HopfieldTrainConfig)
def train_encoder(context: StageContext[HopfieldTrainConfig]) -> None:
    """Train on FIT and save the TUNE-selected encoder with its resume state."""
    data = load_tensor_file(context.input_file("fit_data"), device="cuda")
    queries = load_tensor_file(context.input_file("queries"), device="cuda")
    validation = load_tensor_file(context.input_file("validation"), device="cuda")
    if validation["ids"] != queries["ids_tune"]:
        raise ValueError("Validation identities differ")
    key = load_tensor_file(context.input_file("keys"), device="cuda")["key"]
    reference = load_tensor_file(context.input_file("teacher"), device="cuda")[
        "reference"
    ]
    calibration = json.loads(context.input_file("calibration").read_text())
    weights = LossWeights(**calibration["weights"]).for_objective(
        context.config.objective
    )

    checkpoint, terminal, prediction, history = fit_encoder(
        data,
        key,
        reference,
        weights,
        queries,
        validation["truth"],
        context.config,
        log_loss=context.metrics[hopfield_objective].log,
        log_selection=context.metrics[hopfield_selection_pearson].log,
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
