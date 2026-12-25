"""Score frozen FIT outer-fold predictions and donor alignment interventions."""

from __future__ import annotations

import json
import math
from typing import cast

import numpy as np
import torch
from viper.artifact_values import Readable
from viper.config import DiagnosticConfig
from viper.metrics import metric
from viper.stages import StageContext, diagnostic

from rico.domain.mil.fit_folds import validate_fold
from rico.domain.mil.graph_diagnostics import pearson, unit_rows
from rico.domain.mil.inference import predict_split, prepare, program_predict
from rico.domain.mil.inputs import (
    ResponseEnvironment,
    load_response_data,
    read_manifest,
)
from rico.domain.mil.learned_identity import GFeatures, identity_view
from rico.domain.mil.model import restore_selected_model
from rico.domain.mil.response64 import correct
from rico.domain.mil.retrieval import PriorWeightedDonorRetrieval
from rico.domain.mil.serialization import file_sha256, load_tensor_file


@torch.no_grad()
def replay(
    model: PriorWeightedDonorRetrieval,
    env: ResponseEnvironment,
    count: int,
    multiplier: float,
    *,
    region: bool,
) -> dict[str, np.ndarray]:
    """Match the production inference route, retaining retrieval distributions."""
    model.eval()
    saved = model.log_temperature.clone()
    active = model.core.active[10]
    model.core.active[10] = region
    model.log_temperature.add_(math.log(multiplier))
    view = identity_view(model.learned_identity, env)
    outputs: dict[str, list[torch.Tensor]] = {
        k: [] for k in ("prediction", "base", "weights", "adjusted")
    }
    try:
        with model.core.reuse_evidence():
            basis = model.activity.gene_basis()
            for rows in torch.arange(count, device=env.keys.device).split(128):
                identity = view.features["hold"][rows]
                query = model.query(
                    identity,
                    view.graph(prepare(env.episodes, env.episodes.roots["hold"][rows])),
                )
                coef, weights = model.retrieve(
                    query,
                    identity,
                    view.features["fit"],
                    env.keys,
                    env.context["memory"],
                )
                base = (
                    program_predict(
                        model, coef, rows + env.offsets["hold"], basis, query=query
                    )
                    + env.shifts["hold"][rows]
                )
                residual = env.context.get("off_basis")
                if residual is None:
                    raise ValueError("FIT reliability absent")
                adjusted = weights * residual["reliability"]
                adjusted = adjusted / adjusted.sum(1, keepdim=True)
                for k, value in (
                    ("prediction", correct(base, weights, residual, adjusted=True)),
                    ("base", base),
                    ("weights", weights),
                    ("adjusted", adjusted),
                ):
                    outputs[k].append(value.cpu())
    finally:
        model.core.active[10] = active
        model.log_temperature.copy_(saved)
    return {k: torch.cat(values).numpy() for k, values in outputs.items()}


def score_replay(
    values: dict[str, np.ndarray], truth: np.ndarray, fit: np.ndarray
) -> dict[str, list[float]]:
    quality = unit_rows(truth) @ unit_rows(fit).T
    w = values["adjusted"]
    return dict(
        pearson=pearson(values["prediction"], truth).tolist(),
        decoder=pearson(values["base"], truth).tolist(),
        adjusted_quality=(w * quality).sum(1).tolist(),
        adjusted_mixture=pearson(w @ fit, truth).tolist(),
        adjusted_effective=(1 / np.square(w).sum(1)).tolist(),
        raw_quality=(values["weights"] * quality).sum(1).tolist(),
    )


@metric(metric_id="region_outer_fit_pearson_delta")
def outer_pearson(report: Readable) -> float:
    return float(json.loads(report.read_text())["outer_pearson"])


@diagnostic(config=DiagnosticConfig)
def score_region_fold(context: StageContext[DiagnosticConfig]) -> None:
    """Independent outer FIT score after inner-FIT selected checkpoint is frozen."""
    manifest = read_manifest(context.input_file("manifest"))
    data = load_response_data(context.input_file("response_data"), manifest)
    if data.fit_fold is None:
        raise ValueError("Expected an authenticated outer FIT-fold bank")
    count = validate_fold(data.perturbations, data.fit_fold, data.original_fold_fit)
    saved = load_tensor_file(context.input_file("model"), device="cuda")
    if saved["schema_version"] != 3 or saved["input_manifest_sha256"] != file_sha256(
        context.input_file("manifest")
    ):
        raise ValueError("Selected model does not belong to the FIT fold")
    features = cast(
        GFeatures, load_tensor_file(context.input_file("g_features"), device="cuda")
    )
    model, env = restore_selected_model(data, saved, features)
    if model.shared_decoder.activity_gain.count_nonzero():
        raise ValueError("Graph control process contribution is nonzero")
    multiplier = saved["gene_temperature_multiplier"]
    on = replay(model, env, count, multiplier, region=True)
    off = replay(model, env, count, multiplier, region=False)
    expected = predict_split(
        model,
        env,
        "hold",
        torch.arange(count, device=env.keys.device),
        adjust_residual=True,
        gene_temperature_multiplier=multiplier,
    )
    np.testing.assert_allclose(
        on["prediction"], expected.cpu().numpy(), rtol=2e-5, atol=2e-5
    )
    with (
        context.input_file("outer_truth").open() as stream,
        np.load(stream, allow_pickle=False) as t,
    ):
        np.testing.assert_array_equal(t["perts"], data.perturbations["hold"][:count])
        np.testing.assert_array_equal(t["genes"], data.gene_ids)
        target = t["historical"]
        fit = data.fit_truth.cpu().numpy()
        result = {
            mode: score_replay(values, target, fit)
            for mode, values in (("on", on), ("off", off))
        }
    with (
        context.input_file("selection_predictions").open() as stream,
        np.load(stream, allow_pickle=False) as selection,
    ):
        np.testing.assert_array_equal(selection["perts"], data.perturbations["tune"])
        inner = float(pearson(selection["prediction"], selection["target"]).mean())
    report = dict(
        fold=data.fit_fold,
        seed=saved["seed"],
        epoch=saved["epoch"],
        checkpoint_sha256=file_sha256(context.input_file("model")),
        outer_truth_sha256=file_sha256(context.input_file("outer_truth")),
        inner_pearson=inner,
        outer_pearson=float(np.mean(result["on"]["pearson"])),
        perts=data.perturbations["hold"][:count],
        measurements=result,
        original_tune_hold_access=False,
    )
    context.outputs["report"].write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
