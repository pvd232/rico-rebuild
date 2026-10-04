"""Fitted donor geometry, response teacher, and objective calibration."""

import json
import torch
from torch.nn import functional as F
from viper.config import EmbedConfig
from viper.stages import StageContext, build, embed
from rico.stages.hopfield.config import HopfieldInputsConfig, HopfieldCalibrationConfig
from rico.domain.shared_program.serialization import file_sha256, save_tensor_file
from rico.domain.hopfield.selected.key_geometry import build_key_geometry
from rico.domain.hopfield.selected.objectives import donor_reference
from rico.domain.hopfield.selected.teacher import (
    entropy,
    matching_temperature,
    probabilities,
)
from rico.domain.hopfield.selected.training import calibrate_loss


@build(config=HopfieldInputsConfig)
def import_frozen_inputs(context: StageContext[HopfieldInputsConfig]) -> None:
    """Authenticate the adopted dataset and separate FIT responses from validation truth."""
    release = json.loads(context.inputs["release"].read_text())
    expected = release["presets"][context.config.preset]["data"]["sha256"]
    if file_sha256(context.inputs["source"]) != expected:
        raise ValueError("Dataset differs from the selected Hopfield preset")
    data = torch.load(context.inputs["source"], map_location="cpu", weights_only=True)
    if any(k in data for k in ("truth_hold", "matched_hold", "coefficient_hold")):
        raise ValueError("HOLD responses entered Hopfield training data")
    fit_names = (
        "family_fit",
        "coefficient_fit",
        "decoder",
        "matched_fit",
        "truth_fit",
        "values",
        "shift_fit",
        "policies",
    )
    fit = {k: data[k] for k in fit_names}
    query_names = (
        "family_tune",
        "family_hold",
        "shift_tune",
        "shift_hold",
        "ids_fit",
        "ids_tune",
        "ids_hold",
        "gene_ids",
    )
    queries = {k: data[k] for k in query_names}
    for split, count in zip(
        ("fit", "tune", "hold"), release["counts"][context.config.preset], strict=True
    ):
        if (
            len(data["ids_" + split]) != count
            or len(set(data["ids_" + split])) != count
        ):
            raise ValueError("Preset perturbation membership differs")
    if any(
        set(data["ids_" + a]) & set(data["ids_" + b])
        for a, b in (("fit", "tune"), ("fit", "hold"), ("tune", "hold"))
    ):
        raise ValueError("Overlapping perturbation splits")
    save_tensor_file(context.outputs["fit_data"], fit)
    save_tensor_file(context.outputs["queries"], queries)
    save_tensor_file(
        context.outputs["validation"],
        dict(truth=data["truth_tune"], ids=data["ids_tune"]),
    )


@embed(config=EmbedConfig)
def donor_key_geometry(context: StageContext[EmbedConfig]) -> None:
    data = torch.load(context.inputs["fit_data"], map_location="cpu", weights_only=True)
    key, transform = build_key_geometry(
        data["coefficient_fit"].numpy(), data["decoder"].numpy(), "decoded_white"
    )
    save_tensor_file(
        context.outputs["keys"], dict(key=torch.from_numpy(key), transform=transform)
    )


@embed(config=EmbedConfig)
def response_teacher(context: StageContext[EmbedConfig]) -> None:
    data = torch.load(
        context.inputs["fit_data"], map_location="cuda", weights_only=True
    )
    legacy = donor_reference(data["coefficient_fit"], data["coefficient_fit"], True)
    target_entropy = entropy(legacy)
    profile = data["coefficient_fit"] @ data["decoder"].T
    profile = F.normalize(profile - profile.mean(1, keepdim=True), dim=1)
    sim = profile @ profile.T
    temperature = matching_temperature(sim, target_entropy) * 1.4
    reference = probabilities(sim, temperature, True)
    save_tensor_file(
        context.outputs["teacher"],
        dict(
            reference=reference,
            temperature=temperature,
            legacy_entropy=target_entropy,
            fit_only=True,
        ),
    )


@build(config=HopfieldCalibrationConfig)
def loss_calibration(context: StageContext[HopfieldCalibrationConfig]) -> None:
    data = torch.load(
        context.inputs["fit_data"], map_location="cuda", weights_only=True
    )
    key = torch.load(context.inputs["keys"], map_location="cuda", weights_only=True)[
        "key"
    ]
    reference = torch.load(
        context.inputs["teacher"], map_location="cuda", weights_only=True
    )["reference"]
    weights, norms = calibrate_loss(data, key, reference, context.config)
    context.outputs["calibration"].write_text(
        json.dumps(
            dict(
                weights=weights.model_dump(),
                gradient_norms=norms,
                fit_only=True,
                seed=123457,
            ),
            indent=2,
        )
        + "\n"
    )
