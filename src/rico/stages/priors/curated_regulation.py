"""Reconstruct MIL regulatory edges from original DoRothEA and CollecTRI bodies."""

from __future__ import annotations

from dataclasses import asdict

from viper.config import BuildConfig
from viper.stages import StageContext, build

from rico.files import write_bytes_atomic
from rico.priors.curated_regulation import (
    parse_collectri,
    parse_dorothea,
    select_curated_regulatory_edges,
)
from rico.serialization import pretty_canonical_json_bytes


@build(config=BuildConfig)
def curated_regulation(context: StageContext[BuildConfig]) -> None:
    """Retain source support and consensus signs without adding perturbation labels."""
    selected = select_curated_regulatory_edges(
        parse_dorothea(context.input_file("dorothea").read_text(encoding="utf-8")),
        parse_collectri(context.input_file("collectri").read_bytes()),
    )
    for name, edges in (
        ("unsigned_edges", selected.unsigned_edges),
        ("signed_edges", selected.signed_edges),
    ):
        write_bytes_atomic(
            context.outputs[name],
            pretty_canonical_json_bytes(
                {"schema_version": 1, "edges": [asdict(edge) for edge in edges]}
            ),
        )
