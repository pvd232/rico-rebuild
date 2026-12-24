"""Replay selected fixed P7 weights; HOLD query prediction never reads HOLD truth."""

from __future__ import annotations

import json
import math
from typing import cast

import numpy as np
import torch
from viper.config import BuildConfig
from viper.stages import StageContext, build

from rico.domain.mil.go_prototypes import GOPrototypeEncoder, attach_membership
from rico.domain.mil.inference import predict_split, prepare
from rico.domain.mil.inputs import (
    ResponseEnvironment,
    load_response_data,
    read_manifest,
)
from rico.domain.mil.learned_identity import GFeatures, identity_view
from rico.domain.mil.model import restore_selected_model
from rico.domain.mil.process_diagnostics import fit_state_support, process_interventions
from rico.domain.mil.process_propagation import hop_diagnostics
from rico.domain.mil.response64 import correct
from rico.domain.mil.retrieval import PriorWeightedDonorRetrieval
from rico.domain.mil.serialization import file_sha256, load_tensor_file, seed_all
from rico.files import open_binary
from rico.metrics.pearson import pearson_rows


@torch.no_grad()
def tune_diagnostics(
    model: PriorWeightedDonorRetrieval, env: ResponseEnvironment, multiplier: float
) -> dict[str, object]:
    """Observational selected TUNE interventions; never fit or select on these scores."""
    model.eval()
    rows = torch.arange(
        len(env.context["student_features"]["tune"]), device=env.keys.device
    )
    view = identity_view(model.learned_identity, env)
    identity = view.features["tune"][rows]
    saved = model.log_temperature.clone()
    try:
        model.log_temperature.add_(math.log(multiplier))
        with model.core.reuse_evidence():
            query = model.query(
                identity,
                view.graph(prepare(env.episodes, env.episodes.roots["tune"][rows])),
            )
            coefficients, weights = model.retrieve(
                query,
                identity,
                view.features["fit"],
                env.keys,
                env.context["memory"],
            )
            zeros = env.shifts["tune"][rows]
            residual = correct(
                zeros, weights, env.context.get("off_basis"), adjusted=False
            )
            audit = process_interventions(
                model,
                coefficients,
                rows + env.offsets["tune"],
                query,
                env.targets["tune"],
                residual,
            )
            prototype_score = None
            if isinstance(model.activity, GOPrototypeEncoder):
                saved_prototype = model.activity.C.clone()
                try:
                    model.activity.C.zero_()
                    prototype_score = (
                        process_interventions(
                            model,
                            coefficients,
                            rows + env.offsets["tune"],
                            query,
                            env.targets["tune"],
                            residual,
                        )
                        .score.cpu()
                        .tolist()
                    )
                finally:
                    model.activity.C.copy_(saved_prototype)
    finally:
        model.log_temperature.copy_(saved)
    fit_mean = env.targets["fit"].mean(0)
    seed = model.activity.activities_encoder(rows + env.offsets["tune"])
    propagator = model.activity.propagator
    hops: list[dict[str, float | int]] = (
        [] if propagator is None else hop_diagnostics(propagator, seed)
    )
    return dict(
        **(
            {"tune_without_prototype": prototype_score}
            if prototype_score is not None
            else {}
        ),
        perts=env.context["perts"]["tune"],
        tune_raw=audit.score.cpu().tolist(),
        tune_without_field=audit.without.cpu().tolist(),
        tune_all_process_zero=audit.all_zero.cpu().tolist(),
        supported=audit.support.cpu().tolist(),
        field_rms=audit.field_rms.cpu().tolist(),
        field_contribution_rms=audit.contribution_rms.cpu().tolist(),
        effective_weights=audit.effective_weights.cpu().tolist(),
        tune_fit_mean_residual=pearson_rows(
            audit.prediction - fit_mean, env.targets["tune"] - fit_mean
        )
        .cpu()
        .tolist(),
        tune_zero_fit_mean_residual=pearson_rows(
            audit.zero_prediction - fit_mean, env.targets["tune"] - fit_mean
        )
        .cpu()
        .tolist(),
        hops=hops,
        **fit_state_support(model, len(env.keys)),
    )


@build(config=BuildConfig)
def replay_p7_selection(context: StageContext[BuildConfig]) -> None:
    """Publish selected TUNE diagnostics and unscored, ordered HOLD predictions."""
    manifest = read_manifest(context.input_file("manifest"))
    data = load_response_data(context.input_file("response_data"), manifest)
    saved = load_tensor_file(context.input_file("model"), device="cuda")
    if saved["schema_version"] != 3 or saved["input_manifest_sha256"] != file_sha256(
        context.input_file("manifest")
    ):
        raise ValueError("Selected model and declared prepared inputs differ")
    if (
        file_sha256(context.input_file("tune_truth"))
        != manifest["files"]["tune_truth"]["sha256"]
    ):
        raise ValueError("TUNE target differs from manifest")
    with (
        open_binary(context.input_file("tune_truth")) as stream,
        np.load(stream, allow_pickle=False) as truth,
    ):
        np.testing.assert_array_equal(
            truth["perts"].astype(str), data.perturbations["tune"]
        )
        data.tune_truth = torch.as_tensor(truth["historical"], device="cuda")
    seed_all(saved["seed"])
    features = (
        cast(
            GFeatures, load_tensor_file(context.input_file("g_features"), device="cuda")
        )
        if "g_features" in context.inputs
        else None
    )
    if bool(saved["architecture"].get("go_prototype", False)) != (
        "go_membership" in context.inputs
    ):
        raise ValueError(
            "Prototype checkpoint requires its declared membership artifact"
        )
    if "go_membership" in context.inputs:
        data.mechanism_graph = attach_membership(
            data.mechanism_graph, context.input_file("go_membership")
        )
    multiplier = saved["gene_temperature_multiplier"]
    model, env = restore_selected_model(data, saved, features)
    diagnostics = tune_diagnostics(model, env, multiplier)
    with (
        open_binary(context.input_file("selection_predictions")) as stream,
        np.load(stream, allow_pickle=False) as selected,
    ):
        np.testing.assert_array_equal(
            selected["perts"].astype(str), data.perturbations["tune"]
        )
        from rico.metrics.pearson import pearson_delta_torch

        expected = pearson_delta_torch(selected["prediction"], selected["target"])
    np.testing.assert_allclose(
        np.mean(cast(list[float], diagnostics["tune_raw"])), expected, atol=2e-6, rtol=0
    )
    diagnostics.update(
        seed=saved["seed"],
        selected_epoch=saved["epoch"],
        manifest_sha256=saved["input_manifest_sha256"],
        checkpoint_sha256=file_sha256(context.input_file("model")),
        selection_tune=expected,
        HOLD_outcome_access=False,
    )
    context.outputs["tune_diagnostics"].write_text(
        json.dumps(diagnostics, indent=2) + "\n"
    )
    scored = cast(
        int, manifest["scope"].get("scored_hold", len(data.perturbations["hold"]))
    )
    if not 0 < scored <= len(data.perturbations["hold"]):
        raise ValueError("Invalid scored HOLD membership")
    prediction = predict_split(
        model,
        env,
        "hold",
        torch.arange(scored, device=env.keys.device),
        adjust_residual=True,
        gene_temperature_multiplier=multiplier,
    )
    np.savez_compressed(
        context.outputs["hold_predictions"],
        prediction=prediction.cpu().numpy(),
        perts=np.asarray(data.perturbations["hold"][:scored]),
        genes=np.asarray(data.gene_ids),
        split="hold",
        checkpoint_sha256=str(diagnostics["checkpoint_sha256"]),
    )
