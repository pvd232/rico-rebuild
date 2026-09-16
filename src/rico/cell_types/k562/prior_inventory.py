"""Build the K562 prior inventory from retained MANTRA provenance records."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

EXPECTED_PRIOR_PACKAGES = (
    "alphagenome",
    "alphagenome_regulatory_tracks",
    "chromatin_accessibility",
    "depmap_essentiality",
    "dna_motif",
    "esmc",
    "fitness_regime",
    "gencode_annotation",
    "gene_family",
    "go_localized_string",
    "gocam_mechanistic",
    "histone_chromatin",
    "joung_tfatlas",
    "metabolomics",
    "pathway_hallmark",
    "pathways_highres",
    "ppi_union",
    "protein_domains",
    "ptm_uniprot",
    "regulatory_hocomoco_union",
    "rna_biology",
    "subcellular",
    "tf_motif_binding",
    "tissue_expression",
)

COMPRESSED_ARRAY_OWNERS: dict[str, tuple[str, ...]] = {
    "corum": ("ppi_union",),
    "depmap_essentiality": ("depmap_essentiality",),
    "dorothea_grn": ("regulatory_hocomoco_union",),
    "gene_family": ("gene_family",),
    "mechanistic256": (
        "gocam_mechanistic",
        "joung_tfatlas",
        "regulatory_hocomoco_union",
    ),
    "motif": ("dna_motif",),
    "pathway_hallmark": ("pathway_hallmark",),
    "ppi_spectral": ("ppi_union",),
    "ptm": ("ptm_uniprot",),
    "regulatory256": (
        "gene_family",
        "pathway_hallmark",
        "protein_domains",
        "subcellular",
    ),
    "subcellular": ("subcellular",),
}


class InventoryModel(BaseModel):
    """Reject unknown fields in persisted inventory records."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class SourceEvidence(InventoryModel):
    """Identify one retained provenance file consumed by the inventory."""

    path: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class TypedPriorOutput(InventoryModel):
    """Describe one typed output already named by a prior source set."""

    role: str = Field(min_length=1)
    path: str = Field(min_length=1)
    sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    bytes: int | None = Field(default=None, ge=0)
    status: str = Field(min_length=1)


class PriorPackageRecord(InventoryModel):
    """Connect one biological prior package to sources, outputs, and parity."""

    prior_id: str = Field(min_length=1)
    semantic_purpose: str | None = None
    source_ids: tuple[str, ...]
    source_status: dict[str, str]
    typed_outputs: tuple[TypedPriorOutput, ...]
    source_set: SourceEvidence
    parity_report: SourceEvidence | None = None
    parity_status: str | None = None
    parity_class: Literal["exact", "different", "not_replayed"]
    build_owner: str | None = None
    first_unresolved_connector: str | None = None

    @model_validator(mode="after")
    def require_source_statuses(self) -> PriorPackageRecord:
        """Require every declared raw source to have an explicit status."""
        missing = set(self.source_ids).difference(self.source_status)
        if missing:
            raise ValueError(f"sources lack status: {sorted(missing)}")
        return self


class CompressedPriorArray(InventoryModel):
    """Describe one named array in the retained compressed prior bundle."""

    array_id: str = Field(min_length=1)
    source_packages: tuple[str, ...] = Field(min_length=1)
    shape: tuple[int, int]
    dtype: Literal["float32"]
    array_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    historical_bundle_path: str = Field(min_length=1)
    historical_bundle_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    reconstruction_status: Literal["exact", "different", "not_replayed"]
    first_unresolved_connector: str | None = None


class FinalModelPriorInput(InventoryModel):
    """Connect reconstructed prior families to the model input they produce."""

    input_id: Literal["family64"]
    consumers: tuple[Literal["hopfield", "mil"], ...]
    source_packages: tuple[str, ...]
    compressed_arrays: tuple[str, ...]
    builder_path: str = Field(min_length=1)
    config_path: str = Field(min_length=1)
    source_paths_path: str = Field(min_length=1)
    output_path: str = Field(min_length=1)


class PriorInventory(InventoryModel):
    """Retain the complete source-to-package-to-array-to-model prior graph."""

    schema_version: Literal[1] = 1
    legacy_source_commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    packages: tuple[PriorPackageRecord, ...]
    compressed_arrays: tuple[CompressedPriorArray, ...]
    model_inputs: tuple[FinalModelPriorInput, ...]
    evidence: tuple[SourceEvidence, ...]

    @model_validator(mode="after")
    def validate_complete_graph(self) -> PriorInventory:
        """Reject missing packages, arrays, owners, or final model consumers."""
        package_ids = tuple(record.prior_id for record in self.packages)
        if package_ids != EXPECTED_PRIOR_PACKAGES:
            raise ValueError("prior packages do not match the canonical ordered set")
        array_ids = tuple(record.array_id for record in self.compressed_arrays)
        if array_ids != tuple(sorted(COMPRESSED_ARRAY_OWNERS)):
            raise ValueError("compressed arrays do not match the canonical ordered set")
        known_packages = set(package_ids)
        for array in self.compressed_arrays:
            missing = set(array.source_packages).difference(known_packages)
            if missing:
                raise ValueError(
                    f"compressed array {array.array_id} has unknown packages: "
                    f"{sorted(missing)}"
                )
        if len(self.model_inputs) != 1:
            raise ValueError("the selected parity models require one family64 input")
        model_input = self.model_inputs[0]
        if model_input.consumers != ("hopfield", "mil"):
            raise ValueError("family64 must name both parity-model consumers")
        return self


def build_prior_inventory(
    *,
    source_sets: Mapping[str, Path],
    parity_reports: Mapping[str, Path],
    compressed_manifest: Path,
    family64_build_config: Path,
    family64_source_paths: Path,
    legacy_source_commit: str,
) -> PriorInventory:
    """Consolidate retained legacy records into one validated prior graph."""
    missing_packages = set(EXPECTED_PRIOR_PACKAGES).difference(source_sets)
    extra_packages = set(source_sets).difference(EXPECTED_PRIOR_PACKAGES)
    if missing_packages or extra_packages:
        raise ValueError(
            "source-set package mismatch: "
            f"missing={sorted(missing_packages)}, extra={sorted(extra_packages)}"
        )
    unknown_parity = set(parity_reports).difference(EXPECTED_PRIOR_PACKAGES)
    if unknown_parity:
        raise ValueError(
            f"parity reports name unknown packages: {sorted(unknown_parity)}"
        )
    packages = tuple(
        _read_package(
            prior_id,
            source_sets[prior_id],
            parity_reports.get(prior_id),
        )
        for prior_id in EXPECTED_PRIOR_PACKAGES
    )
    arrays = _read_compressed_arrays(compressed_manifest, packages)
    model_input = _read_family64_input(
        family64_build_config,
        family64_source_paths,
    )
    evidence = tuple(
        sorted(
            (
                *(
                    SourceEvidence(
                        path=f"source_set:{prior_id}",
                        sha256=_sha256_file(path),
                    )
                    for prior_id, path in source_sets.items()
                ),
                *(
                    SourceEvidence(
                        path=f"parity_report:{prior_id}",
                        sha256=_sha256_file(path),
                    )
                    for prior_id, path in parity_reports.items()
                ),
                SourceEvidence(
                    path="compressed_manifest",
                    sha256=_sha256_file(compressed_manifest),
                ),
                SourceEvidence(
                    path="family64_build_config",
                    sha256=_sha256_file(family64_build_config),
                ),
                SourceEvidence(
                    path="family64_source_paths",
                    sha256=_sha256_file(family64_source_paths),
                ),
            ),
            key=lambda item: item.path,
        )
    )
    return PriorInventory(
        legacy_source_commit=legacy_source_commit,
        packages=packages,
        compressed_arrays=arrays,
        model_inputs=(model_input,),
        evidence=evidence,
    )


def _read_package(
    prior_id: str,
    source_set_path: Path,
    parity_report_path: Path | None,
) -> PriorPackageRecord:
    """Read one legacy source set without treating its claims as verified bytes."""
    payload = _read_json(source_set_path)
    if payload.get("prior_id") != prior_id:
        raise ValueError(f"source set {source_set_path} names another prior")
    source_ids = tuple(str(value) for value in payload.get("source_ids", ()))
    statuses = {
        str(key): str(value)
        for key, value in dict(payload.get("status_by_source", {})).items()
    }
    for source_id in source_ids:
        statuses.setdefault(source_id, "registered_without_status")
    outputs = _typed_outputs(payload.get("aggregate_typed_outputs", ()))

    parity_evidence: SourceEvidence | None = None
    parity_status: str | None = None
    parity_class: Literal["exact", "different", "not_replayed"] = "not_replayed"
    build_owner: str | None = None
    if parity_report_path is not None:
        parity = _read_json(parity_report_path)
        if parity.get("prior_id") != prior_id:
            raise ValueError(f"parity report {parity_report_path} names another prior")
        parity_evidence = SourceEvidence(
            path=f"parity_report:{prior_id}",
            sha256=_sha256_file(parity_report_path),
        )
        parity_status = str(parity.get("status", "status_not_recorded"))
        parity_class = _parity_class(parity)
        producer = parity.get("producer")
        build_owner = str(producer) if producer else None

    unresolved = next(
        (
            f"raw source {source_id}: {statuses[source_id]}"
            for source_id in source_ids
            if "unresolved" in statuses[source_id]
        ),
        None,
    )
    if unresolved is None and parity_report_path is None:
        unresolved = "no retained source-to-target parity report"

    return PriorPackageRecord(
        prior_id=prior_id,
        semantic_purpose=(
            str(payload["semantic_purpose"])
            if payload.get("semantic_purpose") is not None
            else None
        ),
        source_ids=source_ids,
        source_status=statuses,
        typed_outputs=outputs,
        source_set=SourceEvidence(
            path=f"source_set:{prior_id}",
            sha256=_sha256_file(source_set_path),
        ),
        parity_report=parity_evidence,
        parity_status=parity_status,
        parity_class=parity_class,
        build_owner=build_owner,
        first_unresolved_connector=unresolved,
    )


def _typed_outputs(value: object) -> tuple[TypedPriorOutput, ...]:
    """Normalize the two historical typed-output encodings."""
    if value in (None, (), []):
        items = iter(())
    elif isinstance(value, dict):
        items = (
            {
                "role": role,
                "path": path,
                "status": "registered_typed_output",
            }
            for role, path in value.items()
        )
    elif isinstance(value, list):
        items = (dict(item) for item in value)
    else:
        raise ValueError("aggregate_typed_outputs must be a mapping or list")
    return tuple(
        sorted(
            (
                TypedPriorOutput(
                    role=str(item["role"]),
                    path=str(item["path"]),
                    sha256=(str(item["sha256"]) if item.get("sha256") else None),
                    bytes=(
                        int(item["bytes"]) if item.get("bytes") is not None else None
                    ),
                    status=str(item.get("status", "status_not_recorded")),
                )
                for item in items
            ),
            key=lambda item: (item.role, item.path),
        )
    )


def _read_compressed_arrays(
    path: Path,
    packages: tuple[PriorPackageRecord, ...],
) -> tuple[CompressedPriorArray, ...]:
    """Read all eleven arrays from the retained resolved bundle manifest."""
    payload = _read_json(path)
    targets = tuple(payload.get("target_outputs", ()))
    bundle = next(
        (
            target
            for target in targets
            if str(target.get("path", "")).endswith("V1597_COMPRESSED_PRIOR_ROWS.npz")
        ),
        None,
    )
    if bundle is None:
        raise ValueError("resolved manifest lacks the compressed prior bundle")
    summary = dict(bundle["summary"])
    key_summaries = dict(summary["keys"])
    package_by_id = {record.prior_id: record for record in packages}
    arrays: list[CompressedPriorArray] = []
    for array_id, owners in sorted(COMPRESSED_ARRAY_OWNERS.items()):
        values = dict(key_summaries[array_id])
        raw_shape = tuple(int(value) for value in values["shape"])
        if len(raw_shape) != 2:
            raise ValueError(f"compressed array {array_id} must be two-dimensional")
        shape = (raw_shape[0], raw_shape[1])
        raw_dtype = str(values["dtype"])
        if raw_dtype != "float32":
            raise ValueError(f"compressed array {array_id} must use float32")
        dtype: Literal["float32"] = "float32"
        owner_records = tuple(package_by_id[owner] for owner in owners)
        exact = all(record.parity_class == "exact" for record in owner_records)
        different = any(record.parity_class == "different" for record in owner_records)
        status: Literal["exact", "different", "not_replayed"]
        if exact:
            status = "exact"
        elif different:
            status = "different"
        else:
            status = "not_replayed"
        unresolved = next(
            (
                record.first_unresolved_connector
                for record in owner_records
                if record.first_unresolved_connector is not None
            ),
            None,
        )
        arrays.append(
            CompressedPriorArray(
                array_id=array_id,
                source_packages=owners,
                shape=shape,
                dtype=dtype,
                array_sha256=str(values["array_sha256"]),
                historical_bundle_path=str(summary["path"]),
                historical_bundle_sha256=str(summary["sha256"]),
                reconstruction_status=status,
                first_unresolved_connector=unresolved,
            )
        )
    return tuple(arrays)


def _read_family64_input(
    build_config_path: Path,
    source_paths_path: Path,
) -> FinalModelPriorInput:
    """Trace the selected prior families into the shared model input."""
    build = _read_yaml(build_config_path)
    paths = _read_yaml(source_paths_path)
    if tuple(build.get("source_names", ())) != (
        "corum",
        "ppi_spectral",
        "joung_ppr_src",
        "joung_ppr_snk",
        "joung_ripple",
        "regulatory_no_corum",
        "interaction",
    ):
        raise ValueError("family64 source order differs from the selected parity build")
    regulatory = tuple(dict(paths.get("regulatory_source_paths", {})))
    if regulatory != (
        "gene_family",
        "protein_domains",
        "subcellular",
        "pathway_hallmark",
    ):
        raise ValueError(
            "family64 regulatory package order differs from the selected build"
        )
    return FinalModelPriorInput(
        input_id="family64",
        consumers=("hopfield", "mil"),
        source_packages=(
            "gene_family",
            "joung_tfatlas",
            "pathway_hallmark",
            "ppi_union",
            "protein_domains",
            "subcellular",
        ),
        compressed_arrays=("corum", "ppi_spectral"),
        builder_path="experiments/v1938_sota_clean_repro/src/step00/family64/runner.py",
        config_path="experiments/v1938_sota_clean_repro/specs/step00/build_family64.yaml",
        source_paths_path="experiments/v1938_sota_clean_repro/specs/paths/family64_source_paths.yaml",
        output_path="experiments/v1938_sota_clean_repro/inputs/family64/features.npz",
    )


def _read_json(path: Path) -> dict[str, Any]:
    """Read one JSON object from a retained provenance file."""
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def _parity_class(
    payload: Mapping[str, Any],
) -> Literal["exact", "different", "not_replayed"]:
    """Classify the retained comparison without erasing its exact status text."""
    status = str(payload.get("status", "")).casefold()
    comparison = payload.get("comparison")
    exact_array_match = (
        comparison.get("exact_array_match") if isinstance(comparison, dict) else None
    )
    if exact_array_match is True or status == "passed" or "exact" in status:
        return "exact"
    if any(
        marker in status
        for marker in ("divergent", "different", "mismatch", "unseeded")
    ):
        return "different"
    return "not_replayed"


def _read_yaml(path: Path) -> dict[str, Any]:
    """Read one YAML mapping from a retained build declaration."""
    value = yaml.safe_load(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected a YAML mapping: {path}")
    return value


def _sha256_file(path: Path) -> str:
    """Return the SHA-256 of one retained provenance file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()
