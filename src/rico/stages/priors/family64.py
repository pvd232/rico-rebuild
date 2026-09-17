"""Expose non-interaction prior reconstruction as bounded VIPER stages."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from viper.stages import build

from rico.identifiers import GeneCatalog
from rico.priors.family64 import (
    Family64Config,
    GeneFamilyConfig,
    JoungAtlasConfig,
    PathwayHallmarkConfig,
    PriorBuild,
    SubcellularConfig,
    assemble_family64,
    build_gene_family,
    build_joung_tfatlas,
    build_pathway_hallmark,
    build_subcellular,
    canonical_json_bytes,
    compare_baselines,
    load_prior_build,
)
from rico.priors.protein_domains import load_protein_domain_inputs


@build(config=GeneFamilyConfig)
def gene_family(context) -> None:
    """Build HGNC and UniProt functional-class rows in canonical order."""
    response_paths = {
        name.removeprefix("response_"): path
        for name, path in context.inputs.items()
        if name.startswith("response_chunk_")
    }
    catalog, requests, _, rows = load_protein_domain_inputs(
        context.inputs["gene_catalog"],
        context.inputs["request_manifest"],
        context.inputs["source_index"],
        response_paths,
    )
    result = build_gene_family(
        catalog,
        context.inputs["hgnc_complete_set"].read_bytes(),
        requests,
        rows,
        context.config,
    )
    _publish_result(context, result, catalog=catalog)


@build(config=SubcellularConfig)
def subcellular(context) -> None:
    """Build Jensen localization rows in canonical order."""
    catalog = _load_catalog(context.inputs["gene_catalog"])
    result = build_subcellular(
        catalog,
        context.inputs["jensen_compartments"].read_text(
            encoding="utf-8", errors="replace"
        ),
        context.config,
    )
    _publish_result(context, result, catalog=catalog)


@build(config=JoungAtlasConfig)
def joung_tfatlas(context) -> None:
    """Build signed TF-response rows from the acquired Joung H5AD."""
    catalog = _load_catalog(context.inputs["gene_catalog"])
    result = build_joung_tfatlas(
        catalog,
        context.inputs["joung_h5ad"],
        context.config,
    )
    _publish_result(context, result, catalog=catalog)


@build(config=PathwayHallmarkConfig)
def pathway_hallmark(context) -> None:
    """Build Hallmark pathway membership rows from the pinned GMT."""
    catalog = _load_catalog(context.inputs["gene_catalog"])
    result = build_pathway_hallmark(
        catalog,
        context.inputs["hallmark_gmt"].read_text(encoding="utf-8"),
        context.config,
    )
    _publish_result(context, result, catalog=catalog)


@build(config=Family64Config)
def family64_noninteraction(context) -> None:
    """Reduce seven accepted canonical-row blocks to one deterministic 64D prior."""
    catalog = _load_catalog(context.inputs["gene_catalog"])
    blocks = {
        name: load_prior_build(context.inputs[name], catalog=catalog)
        for name in context.config.source_names
    }
    result = assemble_family64(catalog, blocks, context.config)
    _publish_result(context, result, catalog=catalog)


def _publish_result(
    context, result: PriorBuild, *, catalog: GeneCatalog | None = None
) -> None:
    """Publish arrays, metadata, and the ordered baseline classification."""
    historical = _optional_build(context, "historical", catalog=catalog)
    repeated_modern = _optional_build(context, "repeated_modern", catalog=catalog)
    comparison = compare_baselines(
        result,
        historical=historical,
        repeated_modern=repeated_modern,
    )
    if (
        context.config.require_repeat_after_historical_mismatch
        and comparison.classification == "historical_mismatch_requires_repeat"
    ):
        raise ValueError(
            "historical mismatch requires an identical independent modern repeat"
        )
    if comparison.classification == "repeat_mismatch":
        raise ValueError("independent modern repeat differs from the candidate build")
    _write_npz_atomic(context.outputs["prior"], result)
    _write_atomic(context.outputs["metadata"], canonical_json_bytes(result.metadata))
    _write_atomic(context.outputs["comparison"], canonical_json_bytes(comparison))


def _optional_build(
    context, name: str, *, catalog: GeneCatalog | None = None
) -> PriorBuild | None:
    """Load an optional comparison artifact when the plan supplied one."""
    path = context.inputs.get(name)
    return None if path is None else load_prior_build(path, catalog=catalog)


def _load_catalog(path: Path) -> GeneCatalog:
    """Load one canonical gene catalog from its retained JSON bytes."""
    return GeneCatalog.model_validate_json(path.read_bytes())


def _write_npz_atomic(destination: Path, result: PriorBuild) -> None:
    """Write one prior archive through atomic replacement."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(
            stream,
            E=result.matrix,
            mask=result.mask,
            hgnc_ids=np.asarray(result.hgnc_ids),
        )
    temporary.replace(destination)


def _write_atomic(destination: Path, payload: bytes) -> None:
    """Write one complete JSON record through atomic replacement."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_bytes(payload)
    temporary.replace(destination)
