"""Assemble the declared Hopfield response bank and query inputs."""

from __future__ import annotations

from typing import Any

import torch
from viper.config import BuildConfig
from viper.stages import StageContext, build

from rico.domain.mil.serialization import save_tensor_file


@build(config=BuildConfig)
def assemble_inputs(context: StageContext[BuildConfig]) -> None:
    def load(name: str) -> dict[str, Any]:
        return torch.load(context.inputs[name], map_location="cpu", weights_only=True)

    responses, queries, family = load("responses"), load("queries"), load("family")
    if family["supervised_partition"] != "fit":
        raise ValueError("The selected Hopfield recipe requires FIT supervision")
    if any(k in responses for k in ("truth_hold", "matched_hold", "coefficient_hold")):
        raise ValueError("HOLD responses entered the response bank")
    for split in ("fit", "tune", "hold"):
        if queries["ids_" + split] != family["symbols"][split]:
            raise ValueError(
                "Family64 split order differs from the response/query axis"
            )
    if len(responses["coefficient_fit"]) != len(family["values"]["fit"]):
        raise ValueError("Response-bank rows differ from the supervised partition")
    if "family_fit" in responses or any(
        "family_" + s in queries for s in ("tune", "hold")
    ):
        raise ValueError("Canonical inputs must supply Family64 separately")
    responses["family_fit"] = family["values"]["fit"]
    for split in ("tune", "hold"):
        queries["family_" + split] = family["values"][split]
    save_tensor_file(context.outputs["fit_data"], responses)
    save_tensor_file(context.outputs["queries"], queries)
