"""Verify the source-to-package-to-array-to-model prior inventory."""

import json
from pathlib import Path
from typing import TypedDict

import pytest

from rico.domain.archive.prior_inventory import (
    COMPRESSED_ARRAY_OWNERS,
    EXPECTED_PRIOR_PACKAGES,
    build_prior_inventory,
)


class InventoryInputs(TypedDict):
    source_sets: dict[str, Path]
    parity_reports: dict[str, Path]
    compressed_manifest: Path
    family64_build_config: Path
    family64_source_paths: Path
    legacy_source_commit: str


def _write_json(path: Path, value: object) -> Path:
    """Write one JSON fixture and return its path."""
    path.write_text(json.dumps(value, sort_keys=True))
    return path


def _inventory_inputs(tmp_path: Path) -> InventoryInputs:
    """Create one complete, compact legacy provenance surface."""
    source_sets: dict[str, Path] = {}
    parity_reports: dict[str, Path] = {}
    for prior_id in EXPECTED_PRIOR_PACKAGES:
        source_id = f"{prior_id}_raw"
        source_sets[prior_id] = _write_json(
            tmp_path / f"{prior_id}-source-set.json",
            {
                "prior_id": prior_id,
                "semantic_purpose": f"{prior_id} test purpose",
                "source_ids": [source_id],
                "status_by_source": {source_id: "resolved_local_bytes"},
                "aggregate_typed_outputs": [
                    {
                        "role": f"{prior_id}_rows",
                        "path": f"typed/{prior_id}.npz",
                        "sha256": "1" * 64,
                        "bytes": 4,
                        "status": "typed_cache_registered",
                    }
                ],
            },
        )
        parity_reports[prior_id] = _write_json(
            tmp_path / f"{prior_id}-parity.json",
            {
                "prior_id": prior_id,
                "status": "source_to_target_exact",
                "producer": f"builders/{prior_id}.py",
            },
        )

    arrays = {
        array_id: {
            "shape": [2057, 3 if array_id == "depmap_essentiality" else 128],
            "dtype": "float32",
            "array_sha256": f"{index + 2:x}" * 64,
        }
        for index, array_id in enumerate(sorted(COMPRESSED_ARRAY_OWNERS))
    }
    arrays["mechanistic256"]["shape"] = [2057, 256]
    arrays["regulatory256"]["shape"] = [2057, 256]
    compressed_manifest = _write_json(
        tmp_path / "compressed-manifest.json",
        {
            "target_outputs": [
                {
                    "path": "experiments/inputs/biological_prior_rows/"
                    "V1597_COMPRESSED_PRIOR_ROWS.npz",
                    "summary": {
                        "path": "experiments/inputs/biological_prior_rows/"
                        "V1597_COMPRESSED_PRIOR_ROWS.npz",
                        "sha256": "f" * 64,
                        "keys": arrays,
                    },
                }
            ]
        },
    )
    family64_build_config = tmp_path / "build-family64.yaml"
    family64_build_config.write_text(
        "source_names:\n"
        "  - corum\n"
        "  - ppi_spectral\n"
        "  - joung_ppr_src\n"
        "  - joung_ppr_snk\n"
        "  - joung_ripple\n"
        "  - regulatory_no_corum\n"
        "  - interaction\n"
    )
    family64_source_paths = tmp_path / "family64-source-paths.yaml"
    family64_source_paths.write_text(
        "regulatory_source_paths:\n"
        "  gene_family: gene-family.npz\n"
        "  protein_domains: protein-domains.npz\n"
        "  subcellular: subcellular.npz\n"
        "  pathway_hallmark: pathway-hallmark.npz\n"
    )
    return {
        "source_sets": source_sets,
        "parity_reports": parity_reports,
        "compressed_manifest": compressed_manifest,
        "family64_build_config": family64_build_config,
        "family64_source_paths": family64_source_paths,
        "legacy_source_commit": "a" * 40,
    }


def test_inventory_accounts_for_every_consumed_prior(tmp_path: Path) -> None:
    """Trace all packages and compressed arrays into shared family64 consumers."""
    inventory = build_prior_inventory(**_inventory_inputs(tmp_path))

    assert tuple(record.prior_id for record in inventory.packages) == (
        EXPECTED_PRIOR_PACKAGES
    )
    assert tuple(record.array_id for record in inventory.compressed_arrays) == tuple(
        sorted(COMPRESSED_ARRAY_OWNERS)
    )
    assert all(
        record.reconstruction_status == "exact"
        for record in inventory.compressed_arrays
    )
    assert all(record.parity_class == "exact" for record in inventory.packages)
    assert inventory.model_inputs[0].input_id == "family64"
    assert inventory.model_inputs[0].consumers == ("hopfield", "mil")
    assert inventory.model_inputs[0].compressed_arrays == ("corum", "ppi_spectral")
    assert len(inventory.evidence) == len(EXPECTED_PRIOR_PACKAGES) * 2 + 3


def test_rejects_unowned_or_unresolved_prior(tmp_path: Path) -> None:
    """Reject an inventory that silently omits a declared prior package."""
    inputs = _inventory_inputs(tmp_path)
    source_sets = dict(inputs["source_sets"])
    del source_sets["ppi_union"]
    inputs["source_sets"] = source_sets

    with pytest.raises(ValueError, match="source-set package mismatch"):
        build_prior_inventory(**inputs)


def test_records_unresolved_source_as_inventory_state(tmp_path: Path) -> None:
    """Keep an unresolved raw source visible for the next reconstruction block."""
    inputs = _inventory_inputs(tmp_path)
    source_sets = dict(inputs["source_sets"])
    depmap_path = source_sets["depmap_essentiality"]
    payload = json.loads(depmap_path.read_text())
    payload["status_by_source"] = {"depmap_essentiality_raw": "unresolved_source_file"}
    _write_json(depmap_path, payload)

    inventory = build_prior_inventory(**inputs)
    depmap = next(
        record
        for record in inventory.packages
        if record.prior_id == "depmap_essentiality"
    )

    assert depmap.first_unresolved_connector == (
        "raw source depmap_essentiality_raw: unresolved_source_file"
    )


def test_rejects_changed_family64_source_order(tmp_path: Path) -> None:
    """Reject a model-input edge that no longer describes the selected baseline."""
    inputs = _inventory_inputs(tmp_path)
    inputs["family64_build_config"].write_text("source_names: [ppi_spectral, corum]\n")

    with pytest.raises(ValueError, match="family64 source order"):
        build_prior_inventory(**inputs)
