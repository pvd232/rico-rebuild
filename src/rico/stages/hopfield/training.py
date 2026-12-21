"""Native Viper training for the selected asymmetric encoder."""

from __future__ import annotations

import json
from typing import Any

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
from rico.stages.hopfield.config import HopfieldCalibrationConfig, HopfieldTrainConfig


def calibration_weights(
    calibration: dict[str, Any], config: HopfieldTrainConfig
) -> LossWeights:
    """Check the reference initialization and measured coefficients before training.

    Older calibration files omit the input hashes and cannot establish which
    FIT rows produced the weights. Recompute those calibrations before reuse.
    """
    settings = HopfieldCalibrationConfig.from_training(config)
    if (
        calibration.get("fit_only") is not True
        or calibration.get("settings") != settings.model_dump()
    ):
        raise ValueError(
            "FIT calibration settings differ or are missing. Recompute calibration."
        )
    digests = calibration.get("input_sha256")
    if (
        not isinstance(digests, dict)
        or set(digests) != {"fit_data", "keys", "teacher"}
        or not all(
            isinstance(value, str) and len(value) == 64 for value in digests.values()
        )
    ):
        raise ValueError("Missing FIT calibration input hashes")
    norms = calibration["gradient_norms"]
    if (
        LossWeights.from_norms(norms, settings.mse_gradient_ratio).model_dump()
        != calibration["weights"]
    ):
        raise ValueError("Saved coefficients differ from the measured FIT gradients")
    # Compare control representations at the same loss scale. The fresh FIT
    # measurement remains available to audit the effect of recalibration.
    if config.fixed_mse_weight is not None:
        return LossWeights(matched_gene_mse=config.fixed_mse_weight)
    return LossWeights.from_norms(norms, settings.mse_gradient_ratio, config.objective)


@train(config=HopfieldTrainConfig)
def train_encoder(context: StageContext[HopfieldTrainConfig]) -> None:
    """Train on FIT and save the TUNE-selected encoder with its resume state."""
    calibration = json.loads(context.input_file("calibration").read_text())
    weights = calibration_weights(calibration, context.config)
    # Hash each archive on the same open stream that torch.load consumes.
    digests = calibration["input_sha256"]
    data = load_tensor_file(
        context.input_file("fit_data"),
        device="cuda",
        expected_sha256=digests["fit_data"],
    )
    queries = load_tensor_file(context.input_file("queries"), device="cuda")
    validation = load_tensor_file(context.input_file("validation"), device="cuda")
    if validation["ids"] != queries["ids_tune"]:
        raise ValueError("Validation identities differ")
    keys = load_tensor_file(
        context.input_file("keys"), device="cuda", expected_sha256=digests["keys"]
    )
    teacher = load_tensor_file(
        context.input_file("teacher"), device="cuda", expected_sha256=digests["teacher"]
    )
    if (
        keys.get("settings") != context.config.keys.model_dump()
        or teacher.get("settings") != context.config.teacher.model_dump()
    ):
        raise ValueError(
            "Prepared response keys or teacher settings changed. Recompute FIT calibration."
        )
    key, reference = keys["key"], teacher["reference"]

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
        json.dumps(
            dict(
                policy=checkpoint["policy"],
                search=checkpoint["search"],
                history=history,
            ),
            indent=2,
        )
        + "\n"
    )
