"""Fitted donor geometry, response teacher, and objective calibration."""

import json

import torch
from torch.nn import functional as F
from viper.config import EmbedConfig
from viper.stages import StageContext, build, embed

from rico.domain.hopfield.asymmetric.key_geometry import build_key_geometry
from rico.domain.hopfield.asymmetric.objectives import donor_reference
from rico.domain.hopfield.asymmetric.teacher import (
    entropy,
    matching_temperature,
    probabilities,
)
from rico.domain.hopfield.asymmetric.training import calibrate_loss
from rico.domain.mil.serialization import save_tensor_file
from rico.stages.hopfield.config import HopfieldCalibrationConfig


@embed(config=EmbedConfig)
def donor_key_geometry(context: StageContext[EmbedConfig]) -> None:
    """Save response-derived FIT keys and their fitted geometry."""
    data = torch.load(context.inputs["fit_data"], map_location="cpu", weights_only=True)
    key, transform = build_key_geometry(
        data["coefficient_fit"].numpy(), data["decoder"].numpy(), "decoded_white"
    )
    save_tensor_file(
        context.outputs["keys"], dict(key=torch.from_numpy(key), transform=transform)
    )


@embed(config=EmbedConfig)
def response_teacher(context: StageContext[EmbedConfig]) -> None:
    """Save the decoded-response teacher with its FIT entropy calibration."""
    data = torch.load(
        context.inputs["fit_data"], map_location="cuda", weights_only=True
    )
    coordinate_teacher = donor_reference(data["coefficient_fit"])
    target_entropy = entropy(coordinate_teacher)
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
            coordinate_entropy=target_entropy,
            fit_only=True,
        ),
    )


@build(config=HopfieldCalibrationConfig)
def loss_calibration(context: StageContext[HopfieldCalibrationConfig]) -> None:
    """Save the two objective coefficients and their seed-123457 gradient norms."""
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
