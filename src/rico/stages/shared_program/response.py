"""Apply the frozen response encoder and coordinate frames to FIT responses."""

import torch
from torch.nn import functional as F
from viper.config import EmbedConfig
from viper.stages import StageContext, embed
from rico.domain.shared_program.inputs import (
    read_manifest,
    load_response_data,
    load_tensor_input,
)
from rico.domain.shared_program.serialization import save_tensor_file


@embed(config=EmbedConfig)
def response_coordinates(context: StageContext[EmbedConfig]) -> None:
    """Materialize donor values, annotation targets, anchors, and graph observations."""
    manifest = read_manifest(context.inputs["manifest"])
    data = load_response_data(context.inputs["response_data"], manifest)
    state = load_tensor_input("dependency", context.inputs["dependency"], manifest)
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
    components = dict(
        memory=memory,
        memory_mean=mean,
        memory_std=std,
        family_target=family,
        response_target=response,
        anchor_target=anchor,
        anchors=F.normalize(F.pad(anchor, (0, 128 - anchor.shape[1])), dim=1),
        graph_values=F.pad(
            (response - response.mean(0))
            / response.std(0, unbiased=False).clamp_min(1e-6),
            (0, 64 - response.shape[1]),
        ),
    )
    for name, value in components.items():
        if not torch.equal(value, state[name]):
            raise ValueError(
                "Frozen response transform no longer exactly reproduces " + name
            )
    save_tensor_file(context.outputs["response_components"], components)
