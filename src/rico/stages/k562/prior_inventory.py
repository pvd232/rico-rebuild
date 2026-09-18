"""Expose the K562 prior inventory as a VIPER diagnostic stage."""

from viper.stages import StageContext, diagnostic

from rico.cell_types.k562.prior_inventory import build_prior_inventory
from rico.config import PriorInventoryConfig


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
    destination = context.outputs["prior_inventory"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(inventory.model_dump_json(indent=2) + "\n")
