"""Assemble the declared Hopfield response bank and query inputs."""

from __future__ import annotations

from viper.config import BuildConfig
from viper.stages import StageContext, build

from rico.domain.mil.serialization import load_tensor_file, save_tensor_file


@build(config=BuildConfig)
def assemble_inputs(context: StageContext[BuildConfig]) -> None:
    """Check split order before attaching the FIT-trained annotation coordinates."""
    responses = load_tensor_file(context.input_file("responses"), device="cpu")
    queries = load_tensor_file(context.input_file("queries"), device="cpu")
    family = load_tensor_file(context.input_file("family"), device="cpu")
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
