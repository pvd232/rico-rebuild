"""Expose the retained K562 regulatory-graph selection as a VIPER stage."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from viper.config import BuildConfig
from viper.stages import StageContext, build

from rico.priors.grn import (
    parse_collectri,
    parse_dorothea,
    select_fusion_donor_faithful_mixed,
)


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
        _write_atomic(context.outputs[name], payload)


def _write_atomic(destination: Path, payload: object) -> None:
    """Publish one canonical JSON object through an atomic file replacement."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)
