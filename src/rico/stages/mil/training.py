"""Declared MIL training boundary."""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial
from typing import cast

import numpy as np
import torch
from viper.randomness import capture_main_process_rng
from viper.resume import (
    DataLoaderConfiguration,
    DataLoaderResumeState,
    ResumeState,
    save_resume_state,
)
from viper.stages import StageContext, train

from rico.domain.mil.config import ModelConfig
from rico.domain.mil.inputs import (
    load_response_data,
    load_tensor_input,
    read_manifest,
)
from rico.domain.mil.serialization import (
    file_sha256,
    json_dumps,
    load_tensor_file,
    save_tensor_file,
    save_tune_checkpoint,
)
from rico.domain.mil.teacher import ResidentCellPool
from rico.domain.mil.tensors import ProxyGeometry, TeacherCheckpoint
from rico.domain.mil.training import PREDICTOR_NOISE_SEED, TrainingRecipe
from rico.domain.mil.training import train as fit_model
from rico.files import FileSource, open_binary
from rico.metrics.mil.measurements import mil_objective
from rico.metrics.pearson_delta import pearson_delta
from rico.stages.mil.components import apply_components
from rico.stages.mil.config import MILTrainConfig


def load_teacher_checkpoint(
    inputs: Mapping[str, FileSource],
) -> TeacherCheckpoint | None:
    checkpoint: TeacherCheckpoint | None = None
    if "teacher" in inputs:
        checkpoint = cast(
            TeacherCheckpoint,
            load_tensor_file(inputs["teacher"], device="cuda"),
        )
        input_hashes = checkpoint.get("input_sha256")
        if input_hashes is None:
            raise ValueError("Teacher initialization lacks input identities")
        for name, expected in input_hashes.items():
            if file_sha256(inputs[name]) != expected:
                raise ValueError("Teacher initialization input changed: " + name)
    return checkpoint


def _report_epoch(row: Mapping[str, object]) -> None:
    """Print the predictor loss and TUNE score for the completed epoch."""
    print("SHARED_PROGRAM_EPOCH", json_dumps(row), flush=True)


@train(config=MILTrainConfig)
def train_mil(context: StageContext[MILTrainConfig]) -> None:
    manifest = read_manifest(context.input_file("manifest"))
    data = load_response_data(context.input_file("response_data"), manifest)
    state = load_tensor_input("dependency", context.input_file("dependency"), manifest)
    state = apply_components(state, context)
    proxy = context.config.proxy
    proxy.check_batch(len(data.split_rows["fit"]), context.config.predictor.batch_size)
    state["proxy_settings"] = dict(
        neighbors=proxy.neighbors,
        temperature=proxy.temperature,
        hidden_fraction=proxy.hidden_fraction,
    )
    pool = ResidentCellPool.from_payload(
        load_tensor_input("cell_pool", context.input_file("cell_pool"), manifest)
    )
    if (
        file_sha256(context.input_file("tune_truth"))
        != manifest["files"]["tune_truth"]["sha256"]
    ):
        raise ValueError("TUNE truth hash differs from the prepared input manifest")
    with (
        open_binary(context.input_file("tune_truth")) as stream,
        np.load(stream, allow_pickle=False) as truth,
    ):
        np.testing.assert_array_equal(
            truth["perts"].astype(str), data.perturbations["tune"]
        )
        data.tune_truth = torch.as_tensor(truth["historical"], device="cuda")
    recipe = TrainingRecipe(
        seed=context.config.seed,
        predictor=context.config.predictor,
        teacher=context.config.teacher,
        teacher_refresh_epochs=context.config.teacher_refresh_epochs,
        loss=context.config.loss,
        thresholds=context.config.thresholds,
        predictor_passes=context.config.predictor_passes,
        teacher_initial_epochs=context.config.teacher_initial_epochs,
        program_rank=context.config.program_rank,
        propagation_depth=context.config.propagation_depth,
        architecture=ModelConfig(
            initialization=context.config.initialization,
            program_fields=context.config.program_fields,
            process_fallback=context.config.process_fallback,
            ag_context=context.config.ag_context,
            loading_conditioner=context.config.loading_conditioner,
            program_enabled=context.config.program_enabled,
            heterograph_enabled=context.config.heterograph_enabled,
            identity_encoder=context.config.identity_encoder,
            corum_annotation=context.config.corum_annotation,
            graph_annotation=context.config.graph_annotation,
        ),
        minimum_passes=context.config.minimum_passes,
        plateau_patience=context.config.plateau_patience,
        negative_margin=context.config.negative_margin,
        reference_curve=context.config.reference_curve,
    )
    teacher_checkpoint = load_teacher_checkpoint(
        {name: context.input_file(name) for name in context.inputs}
    )
    if "proxy_geometry" in context.inputs:
        geometry = load_tensor_file(context.input_file("proxy_geometry"), device="cuda")
        data.prepared_proxy_geometry = ProxyGeometry(
            similarity=geometry["similarity"],
            family_sha256=geometry["family_sha256"],
            graph_values_sha256=geometry["graph_values_sha256"],
        )
    save_selected = partial(
        save_tune_checkpoint,
        model_path=context.outputs["model"],
        predictions_path=context.outputs["selection_predictions"],
        manifest_sha256=file_sha256(context.input_file("manifest")),
        axes=(data.perturbations["tune"], data.gene_ids),
    )

    report, snapshot = fit_model(
        data,
        state,
        pool,
        recipe,
        accept=save_selected,
        progress=_report_epoch,
        teacher_checkpoint=teacher_checkpoint,
        log_loss=context.metrics[mil_objective].log,
        log_selection=context.metrics[pearson_delta].log,
    )
    save_tensor_file(context.outputs["training_snapshot"], snapshot)
    resume = ResumeState(
        optimizer_state=dict(
            predictor=snapshot["optimizer"],
            gain=snapshot["gain_optimizer"],
            teacher=snapshot["teacher_optimizer"],
            model=snapshot["model"],
            teacher_model=snapshot["teacher"],
            dependency=snapshot["dependency"],
        ),
        main_process_rng=capture_main_process_rng(
            context.numpy_generators, capture_legacy_global=True
        ),
        dataloader=DataLoaderResumeState(
            configuration=DataLoaderConfiguration(workers=0),
            state_dict=dict(
                completed_epoch=snapshot["completed_epoch"],
                next_epoch=snapshot["completed_epoch"] + 1,
                pool_seen=snapshot["pool_seen"],
                seed=recipe.seed,
                completed_teacher_epochs=snapshot["completed_teacher_epochs"],
                dropout_schedule_base=PREDICTOR_NOISE_SEED,
            ),
        ),
    )
    save_resume_state(context.outputs["resume_state"], resume)
    report["external_preparation"] = manifest["scope"]
    context.outputs["training_record"].write_text(json_dumps(report, indent=2) + "\n")
