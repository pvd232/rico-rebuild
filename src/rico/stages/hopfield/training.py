"""Native Viper training for the selected asymmetric encoder."""

import json
import torch
import numpy as np
from viper.stages import StageContext, train
from viper.resume import (
    ResumeState,
    DataLoaderResumeState,
    DataLoaderConfiguration,
    save_resume_state,
)
from viper.randomness import capture_main_process_rng
from rico.stages.hopfield.config import HopfieldTrainConfig
from rico.domain.hopfield.selected.objectives import LossWeights
from rico.domain.hopfield.selected.training import fit_encoder
from rico.domain.shared_program.serialization import save_tensor_file


@train(config=HopfieldTrainConfig)
def train_encoder(context: StageContext[HopfieldTrainConfig]) -> None:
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
    weights = LossWeights(
        **json.loads(context.inputs["calibration"].read_text())["weights"]
    )

    def loss(sim, ref, data, policy, weights, epoch):
        context.metrics["hopfield_objective"].record(
            similarity=sim,
            reference=ref,
            data=data,
            policy=policy,
            weights=weights,
            epoch=epoch,
            step=epoch,
        )

    def selection(prediction, target, epoch):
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
