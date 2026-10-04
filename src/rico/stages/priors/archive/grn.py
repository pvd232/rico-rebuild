"""Expose the retained K562 regulatory-graph selection as a VIPER stage."""

from __future__ import annotations

from dataclasses import asdict

from viper.config import BuildConfig
from viper.stages import StageContext, build

from rico.files import write_bytes_atomic
from rico.priors.grn import (
    parse_collectri,
    parse_dorothea,
    select_fusion_donor_faithful_mixed,
)
from rico.serialization import pretty_canonical_json_bytes


@build(config=BuildConfig)
def fusion_donor_faithful_mixed(context: StageContext[BuildConfig]) -> None:
    """Persist deterministic unsigned and signed edges from both source bodies."""
    selected = select_fusion_donor_faithful_mixed(
        parse_dorothea(context.inputs["dorothea"].read_text(encoding="utf-8")),
        parse_collectri(context.inputs["collectri"].read_bytes()),
    )
    outputs = {
        "unsigned_edges": {
            "schema_version": 1,
            "variant": "fusion_donor_faithful_mixed",
            "edges": [asdict(edge) for edge in selected.unsigned_edges],
        },
        "signed_edges": {
            "schema_version": 1,
            "variant": "fusion_donor_faithful_mixed",
            "edges": [asdict(edge) for edge in selected.signed_edges],
        },
        "summary": {
            "schema_version": 1,
            "variant": "fusion_donor_faithful_mixed",
            "unsigned_edge_count": len(selected.unsigned_edges),
            "signed_edge_count": len(selected.signed_edges),
        },
    }
    for name, payload in outputs.items():
        write_bytes_atomic(
            context.outputs[name],
            pretty_canonical_json_bytes(payload),
        )
