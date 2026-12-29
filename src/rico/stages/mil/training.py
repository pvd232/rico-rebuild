"""Declared MIL training boundary."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import replace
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
from rico.domain.mil.go_prototypes import attach_membership
from rico.domain.mil.inputs import (
    load_response_data,
    load_tensor_input,
    read_manifest,
)
from rico.domain.mil.learned_identity import GFeatures, install_features
from rico.domain.mil.serialization import (
    file_sha256,
    json_dumps,
    load_tensor_file,
    save_tensor_file,
    save_tune_checkpoint,
)
from rico.domain.mil.teacher import ResidentCellPool
from rico.domain.mil.tensors import InputManifest, ProxyGeometry, TeacherCheckpoint
from rico.domain.mil.training import PREDICTOR_NOISE_SEED, TrainingRecipe
from rico.domain.mil.training import train as fit_model
from rico.files import FileSource, open_binary
from rico.metrics.mil.measurements import (
    direct_student_objective,
    learned_g_objective,
    mil_objective,
)
from rico.metrics.pearson_delta import pearson_delta
from rico.stages.mil.components import apply_components
from rico.stages.mil.config import MILTrainConfig, stage_seed


def load_teacher_checkpoint(
    inputs: Mapping[str, FileSource],
    *,
    learned: bool = False,
) -> TeacherCheckpoint | None:
    checkpoint: TeacherCheckpoint | None = None
    if "teacher" in inputs:
        checkpoint = cast(
            TeacherCheckpoint,
            load_tensor_file(inputs["teacher"], device="cuda"),
        )
        input_hashes = checkpoint.get("input_sha256")
        expected = {
            "response_data",
            "dependency",
            "cell_pool",
            "manifest",
            "response_components",
            "control_components",
        }
        if learned:
            expected = {
                "response_data",
                "dependency",
                "cell_pool",
                "manifest",
                "g_features",
            }
        if not input_hashes or set(input_hashes) != expected:
            raise ValueError("Teacher initialization lacks input identities")
        for name, expected in input_hashes.items():
            if file_sha256(inputs[name]) != expected:
                raise ValueError("Teacher initialization input changed: " + name)
    return checkpoint


def _report_epoch(row: Mapping[str, object]) -> None:
    """Print the predictor loss and TUNE score for the completed epoch."""
    print("SHARED_PROGRAM_EPOCH", json_dumps(row), flush=True)


def training_recipe(config: MILTrainConfig) -> TrainingRecipe:
    """Use the same optimizer, teacher updates and TUNE stopping rule for every MIL fit."""
    return TrainingRecipe(
        seed=stage_seed(config.seed, config.replicate_seeds),
        predictor=config.predictor,
        teacher=config.teacher,
        teacher_refresh_epochs=config.teacher_refresh_epochs,
        loss=config.loss,
        thresholds=config.thresholds,
        predictor_passes=config.predictor_passes,
        teacher_initial_epochs=config.teacher_initial_epochs,
        program_rank=config.program_rank,
        propagation_depth=config.propagation_depth,
        architecture=ModelConfig(
            key_source=config.key_source,
            initialization=config.initialization,
            program_fields=config.program_fields,
            program_routing=config.program_routing,
            process_fallback=config.process_fallback,
            process_representation=config.process_representation,
            propagation_alpha=config.propagation_alpha,
            ag_context=config.ag_context,
            loading_conditioner=config.loading_conditioner,
            program_enabled=config.program_enabled,
            heterograph_enabled=config.heterograph_enabled,
            identity_encoder=config.identity_encoder,
            corum_annotation=config.corum_annotation,
            graph_annotation=config.graph_annotation,
        ),
        minimum_passes=config.minimum_passes,
        plateau_patience=config.plateau_patience,
        negative_margin=config.negative_margin,
        reference_curve=config.reference_curve,
    )


def verify_native_sources(
    source: FileSource, manifest_source: FileSource, manifest: InputManifest
) -> None:
    """Bind the narrow FIT source receipt to the actual prepared manifest."""
    with open_binary(source) as stream:
        receipt = json.load(stream)
    if receipt["manifest_data"] != manifest or receipt["manifest"][
        "sha256"
    ] != file_sha256(manifest_source):
        raise ValueError("Native fold receipt does not identify this manifest")
    for name in ("response_data", "dependency", "cell_pool", "tune_truth"):
        actual, expected = receipt[name], manifest["files"][name]
        if actual["role"] != "tune" or (actual["sha256"], actual["bytes"]) != (
            expected["sha256"],
            expected["bytes"],
        ):
            raise ValueError("Native fold source identity differs: " + name)


@train(config=MILTrainConfig)
def train_mil(context: StageContext[MILTrainConfig]) -> None:
    recipe = training_recipe(context.config)
    manifest_source = context.input_file("manifest")
    manifest = read_manifest(manifest_source)
    if "native_sources" in context.inputs:
        verify_native_sources(
            context.input_file("native_sources"), manifest_source, manifest
        )
    data = load_response_data(context.input_file("response_data"), manifest)
    state = load_tensor_input("dependency", context.input_file("dependency"), manifest)
    state = apply_components(state, context)
    g_features = None
    if context.config.identity_encoder == "learned_g":
        g_features = cast(
            GFeatures, load_tensor_file(context.input_file("g_features"), device="cuda")
        )
        state = install_features(data, state, g_features)
    elif "g_features" in context.inputs:
        raise ValueError("Undeclared learned G features")
    proxy = context.config.proxy
    proxy.check_batch(len(data.split_rows["fit"]), context.config.predictor.batch_size)
    state["proxy_settings"] = dict(
        neighbors=proxy.neighbors,
        temperature=proxy.temperature,
        hidden_fraction=proxy.hidden_fraction,
    )
    pool = None
    if recipe.architecture.uses_teacher:
        pool = ResidentCellPool.from_payload(
            load_tensor_input("cell_pool", context.input_file("cell_pool"), manifest)
        )
    elif {"teacher", "cell_pool"} & context.inputs.keys():
        raise ValueError("Teacher-free variants cannot bind a teacher or cells")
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
    if "go_membership" in context.inputs:
        data.mechanism_graph = attach_membership(
            data.mechanism_graph, context.input_file("go_membership")
        )
        recipe = replace(
            recipe, architecture=replace(recipe.architecture, go_prototype=True)
        )
    teacher_checkpoint = load_teacher_checkpoint(
        {name: context.input_file(name) for name in context.inputs},
        learned=g_features is not None,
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
        g_features=g_features,
        log_loss=context.metrics[
            direct_student_objective
            if context.config.key_source == "direct"
            else learned_g_objective
            if g_features is not None
            else mil_objective
        ].log,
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
