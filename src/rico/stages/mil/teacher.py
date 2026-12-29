"""Initial MIL teacher training as an independent resumable Viper component."""

from __future__ import annotations

from typing import cast

import numpy as np
from viper.randomness import capture_main_process_rng
from viper.resume import (
    DataLoaderConfiguration,
    DataLoaderResumeState,
    ResumeState,
    save_resume_state,
)
from viper.stages import StageContext, train

from rico.domain.mil.inputs import (
    load_response_data,
    load_tensor_input,
    read_manifest,
)
from rico.domain.mil.learned_identity import GFeatures, install_features
from rico.domain.mil.serialization import (
    file_sha256,
    load_tensor_file,
    save_tensor_file,
)
from rico.domain.mil.teacher import ResidentCellPool, cell_bank
from rico.domain.mil.training import (
    TrainingRecipe,
    initialize_teacher,
    restore_teacher,
)
from rico.metrics.reconstruction_mse import reconstruction_mse
from rico.stages.mil.components import apply_components
from rico.stages.mil.config import CellTeacherConfig, stage_seed


@train(config=CellTeacherConfig)
def initialize_cell_teacher(context: StageContext[CellTeacherConfig]) -> None:
    seed = stage_seed(context.config.seed, context.config.replicate_seeds)
    manifest = read_manifest(context.input_file("manifest"))
    data = load_response_data(context.input_file("response_data"), manifest)
    state = load_tensor_input("dependency", context.input_file("dependency"), manifest)
    if "keys" in state:
        raise ValueError("Expected untrained response dependencies")
    state = apply_components(state, context)
    if context.config.identity_encoder == "learned_g":
        features = cast(
            GFeatures, load_tensor_file(context.input_file("g_features"), device="cuda")
        )
        state = install_features(data, state, features)
    elif "g_features" in context.inputs:
        raise ValueError("Undeclared learned G features")
    pool = ResidentCellPool.from_payload(
        load_tensor_input("cell_pool", context.input_file("cell_pool"), manifest)
    )
    recipe = TrainingRecipe(
        seed=seed,
        teacher=context.config.teacher,
        teacher_initial_epochs=context.config.epochs,
    )
    checkpoint = initialize_teacher(
        data,
        state,
        pool,
        recipe,
        progress=lambda row: print("TEACHER", row["epoch"], row["losses"], flush=True),
    )
    checkpoint["input_sha256"] = {
        name: file_sha256(context.input_file(name)) for name in context.inputs
    }
    save_tensor_file(context.outputs["model"], checkpoint)
    save_resume_state(
        context.outputs["resume_state"],
        ResumeState(
            optimizer_state=dict(
                optimizer=checkpoint["optimizer"], teacher=checkpoint["teacher"]
            ),
            main_process_rng=capture_main_process_rng(
                context.numpy_generators, capture_legacy_global=True
            ),
            dataloader=DataLoaderResumeState(
                configuration=DataLoaderConfiguration(workers=0),
                state_dict=dict(
                    completed_epoch=checkpoint["epochs"], pool_seen=pool.seen
                ),
            ),
        ),
    )
    model, _ = restore_teacher(data, state, pool, recipe, checkpoint)
    _, prediction = cell_bank(model, data.fit_view(state), pool, "all")
    target = (state["memory"] - state["memory_mean"]) / state["memory_std"]
    predicted = prediction.detach().cpu().numpy()
    measured = target.detach().cpu().numpy()
    context.evaluate(reconstruction_mse, predicted, measured)
    np.savez_compressed(
        context.outputs["predictions"],
        prediction=predicted,
        target=measured,
    )
