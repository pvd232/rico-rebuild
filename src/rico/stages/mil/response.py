"""Apply the frozen response encoder and coordinate frames to FIT responses."""

from __future__ import annotations

import torch
from torch.nn import functional as F
from viper.config import EmbedConfig
from viper.stages import StageContext, embed

from rico.domain.mil.inputs import (
    load_response_data,
    load_tensor_input,
    read_manifest,
)
from rico.domain.mil.serialization import save_tensor_file


@embed(config=EmbedConfig)
def response_coordinates(context: StageContext[EmbedConfig]) -> None:
    """Check the response transform and retain the frozen coordinate values.

    Float32 matrix products can change rounding after tensor serialization.
    Validate the transform at PyTorch's float32 tolerance, then preserve the
    prepared coordinates so certification does not change the training inputs.
    """
    manifest = read_manifest(context.input_file("manifest"))
    data = load_response_data(context.input_file("response_data"), manifest)
    state = load_tensor_input("dependency", context.input_file("dependency"), manifest)
    memory = data.response_deltas @ state["encoder"]
    family = (memory - state["family_frame"]["mean"]) @ state["family_frame"][
        "projection"
    ]
    response = (memory - state["response_frame"]["mean"]) @ state["response_frame"][
        "projection"
    ]
    mean, std = memory.mean(0), memory.std(0, unbiased=False).clamp_min(1e-6)
    standardized = (memory - mean) / std
    anchor = (standardized - state["anchor_frame"]["mean"]) @ state["anchor_frame"][
        "projection"
    ]
    anchor_padding = state["anchors"].shape[1] - anchor.shape[1]
    graph_padding = state["graph_values"].shape[1] - response.shape[1]
    if min(anchor_padding, graph_padding) < 0:
        raise ValueError("Frozen coordinates would truncate a fitted projection")
    components = dict(
        memory=memory,
        memory_mean=mean,
        memory_std=std,
        family_target=family,
        response_target=response,
        anchor_target=anchor,
        anchors=F.normalize(F.pad(anchor, (0, anchor_padding)), dim=1),
        graph_values=F.pad(
            (response - response.mean(0))
            / response.std(0, unbiased=False).clamp_min(1e-6),
            (0, graph_padding),
        ),
    )
    expected = dict(
        memory=state["memory"],
        memory_mean=state["memory_mean"],
        memory_std=state["memory_std"],
        family_target=state["family_target"],
        response_target=state["response_target"],
        anchor_target=state["anchor_target"],
        anchors=state["anchors"],
        graph_values=state["graph_values"],
    )
    for name, value in components.items():
        try:
            torch.testing.assert_close(value, expected[name])
        except AssertionError as error:
            raise ValueError("Frozen response transform differs: " + name) from error
    save_tensor_file(context.outputs["response_components"], expected)
