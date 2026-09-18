"""Expose the K562 prior inventory as a VIPER diagnostic stage."""

from viper.stages import StageContext, diagnostic

from rico.cell_types.k562.prior_inventory import build_prior_inventory
from rico.config import PriorInventoryConfig
from rico.files import write_bytes_atomic
from rico.serialization import model_json_bytes


@diagnostic(config=PriorInventoryConfig)
def prior_inventory(context: StageContext[PriorInventoryConfig]) -> None:
    """Consolidate retained prior provenance into one validated dependency graph."""
    source_sets = {
        name.removeprefix("source_set__"): path
        for name, path in context.inputs.items()
        if name.startswith("source_set__")
    }
    parity_reports = {
        name.removeprefix("parity_report__"): path
        for name, path in context.inputs.items()
        if name.startswith("parity_report__")
    }
    inventory = build_prior_inventory(
        source_sets=source_sets,
        parity_reports=parity_reports,
        compressed_manifest=context.inputs["compressed_manifest"],
        family64_build_config=context.inputs["family64_build_config"],
        family64_source_paths=context.inputs["family64_source_paths"],
        legacy_source_commit=context.config.legacy_source_commit,
    )
    write_bytes_atomic(context.outputs["prior_inventory"], model_json_bytes(inventory))
