"""Declared MIL training boundary."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import cast

import numpy as np
import torch
from viper.config import MetricConfig
from viper.metrics import MetricContext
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
    save_tensor_file,
)
from rico.domain.mil.teacher import ResidentCellPool
from rico.domain.mil.tensors import TeacherCheckpoint
from rico.domain.mil.training import TrainingRecipe
from rico.domain.mil.training import train as fit_model
from rico.loss.mil.objective import ObjectiveInputs
from rico.metrics.pearson_delta import pearson_delta
from rico.stages.mil.components import apply_components
from rico.stages.mil.config import MILTrainConfig


def load_teacher_checkpoint(inputs: Mapping[str, Path]) -> TeacherCheckpoint | None:
    checkpoint: TeacherCheckpoint | None = None
    if "teacher" in inputs:
        checkpoint = cast(
            TeacherCheckpoint,
            torch.load(inputs["teacher"], map_location="cuda", weights_only=True),
        )
        input_hashes = checkpoint.get("input_sha256")
        if input_hashes is None:
            raise ValueError("Teacher initialization lacks input identities")
        for name, expected in input_hashes.items():
            if file_sha256(inputs[name]) != expected:
                raise ValueError("Teacher initialization input changed: " + name)
    return checkpoint


@train(config=MILTrainConfig)
def train_mil(context: StageContext[MILTrainConfig]) -> None:
    manifest = read_manifest(context.inputs["manifest"])
    data = load_response_data(context.inputs["response_data"], manifest)
    state = load_tensor_input("dependency", context.inputs["dependency"], manifest)
    state = apply_components(state, context.inputs)
    pool = ResidentCellPool(
        **load_tensor_input("cell_pool", context.inputs["cell_pool"], manifest)
    )
    if (
        file_sha256(context.inputs["tune_truth"])
        != manifest["files"]["tune_truth"]["sha256"]
    ):
        raise ValueError("TUNE truth hash differs from the prepared input manifest")
    with np.load(context.inputs["tune_truth"], allow_pickle=False) as truth:
        np.testing.assert_array_equal(
            truth["perts"].astype(str), data.perturbations["tune"]
        )
        data.tune_truth = torch.as_tensor(truth["historical"], device="cuda")
    recipe = TrainingRecipe(
        seed=context.config.seed,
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
    teacher_checkpoint = load_teacher_checkpoint(context.inputs)
    if "proxy_geometry" in context.inputs:
        data.prepared_proxy_geometry = torch.load(
            context.inputs["proxy_geometry"], map_location="cuda", weights_only=True
        )
    manifest_hash = file_sha256(context.inputs["manifest"])
    latest_predictions = {}

    tune_truth = data.tune_truth
    assert tune_truth is not None

    def accept(payload: dict[str, object]) -> None:
        save_tensor_file(
            context.outputs["model"], dict(payload, input_manifest_sha256=manifest_hash)
        )
        np.savez_compressed(
            context.outputs["selection_predictions"],
            prediction=latest_predictions["value"],
            target=tune_truth.cpu().numpy(),
            perts=np.asarray(data.perturbations["tune"]),
            genes=np.asarray(data.gene_ids),
            split="tune",
        )

    def score(predictions: torch.Tensor, targets: torch.Tensor, epoch: int) -> float:
        latest_predictions["value"] = predictions.cpu().numpy()
        return pearson_delta(
            MetricContext(config=MetricConfig()),
            predictions=predictions,
            targets=targets,
        )

    def progress(row: Mapping[str, object]) -> None:
        print("SHARED_PROGRAM_EPOCH", json_dumps(row), flush=True)

    def measure_objective(batch: ObjectiveInputs, epoch: int, step: int) -> None:
        context.metrics["shared_program_objective"].record(
            batch=vars(batch), epoch=epoch, step=step
        )

    report, snapshot = fit_model(
        data,
        state,
        pool,
        recipe,
        score=score,
        accept=accept,
        progress=progress,
        teacher_checkpoint=teacher_checkpoint,
        measure_objective=measure_objective,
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
                dropout_schedule_base=343434,
            ),
        ),
    )
    save_resume_state(context.outputs["resume_state"], resume)
    report["external_preparation"] = manifest["scope"]
    context.outputs["training_record"].write_text(json_dumps(report, indent=2) + "\n")
