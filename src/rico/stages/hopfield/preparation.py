"""Fitted donor geometry, response teacher, and objective calibration."""

from __future__ import annotations

import json

import torch
from torch.nn import functional as F
from viper.stages import StageContext, build, embed

from rico.domain.hopfield.asymmetric.key_geometry import build_key_geometry
from rico.domain.hopfield.asymmetric.teacher import (
    donor_reference,
    entropy,
    matching_temperature,
    probabilities,
)
from rico.domain.hopfield.asymmetric.training import calibrate_loss
from rico.domain.mil.serialization import (
    file_sha256,
    load_tensor_file,
    save_tensor_file,
)
from rico.stages.hopfield.config import (
    HopfieldCalibrationConfig,
    KeyGeometryConfig,
    ResponseTeacherConfig,
)


@embed(config=KeyGeometryConfig)
def donor_key_geometry(context: StageContext[KeyGeometryConfig]) -> None:
    """Save response-derived FIT keys and their fitted geometry."""
    data = load_tensor_file(context.input_file("fit_data"), device="cpu")
    key, transform = build_key_geometry(
        data["coefficient_fit"].numpy(),
        data["decoder"].numpy(),
        context.config.representation,
        dimensions=context.config.dimensions,
        gain=context.config.scale,
    )
    save_tensor_file(
        context.outputs["keys"],
        dict(
            key=torch.from_numpy(key),
            transform=transform,
            settings=context.config.model_dump(),
        ),
    )


@embed(config=ResponseTeacherConfig)
def response_teacher(context: StageContext[ResponseTeacherConfig]) -> None:
    """Save the decoded-response teacher with its FIT entropy calibration."""
    data = load_tensor_file(context.input_file("fit_data"), device="cuda")
    coordinate_teacher = donor_reference(
        data["coefficient_fit"], context.config.reference_temperature
    )
    target_entropy = entropy(coordinate_teacher)
    profile = data["coefficient_fit"] @ data["decoder"].T
    profile = F.normalize(profile - profile.mean(1, keepdim=True), dim=1)
    sim = profile @ profile.T
    temperature = (
        matching_temperature(sim, target_entropy) * context.config.decoded_multiplier
    )
    reference = probabilities(sim, temperature, True)
    save_tensor_file(
        context.outputs["teacher"],
        dict(
            reference=reference,
            settings=context.config.model_dump(),
            temperature=temperature,
            coordinate_entropy=target_entropy,
            fit_only=True,
        ),
    )


@build(config=HopfieldCalibrationConfig)
def loss_calibration(context: StageContext[HopfieldCalibrationConfig]) -> None:
    """Bind the measured FIT gradients to the exact inputs and encoder settings."""
    data = load_tensor_file(context.input_file("fit_data"), device="cuda")
    key = load_tensor_file(context.input_file("keys"), device="cuda")["key"]
    reference = load_tensor_file(context.input_file("teacher"), device="cuda")[
        "reference"
    ]
    weights, norms = calibrate_loss(data, key, reference, context.config)
    context.outputs["calibration"].write_text(
        json.dumps(
            dict(
                weights=weights.model_dump(),
                gradient_norms=norms,
                fit_only=True,
                settings=context.config.model_dump(),
                input_sha256={
                    name: file_sha256(context.input_file(name))
                    for name in ("fit_data", "keys", "teacher")
                },
            ),
            indent=2,
        )
        + "\n"
    )
