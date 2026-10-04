"""Expose non-interaction prior reconstruction as bounded VIPER stages."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from viper.stages import StageContext, build

from rico.files import write_bytes_atomic, write_npz_compressed_atomic
from rico.identifiers import GeneCatalog, load_gene_catalog
from rico.priors.family64 import (
    Family64Build,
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
    compare_baselines,
    compare_family64_baselines,
    load_prior_build,
)
from rico.priors.family64_mlp import Family64MLPConfig, assemble_family64_mlp
from rico.priors.protein_domains import load_protein_domain_inputs
from rico.serialization import canonical_model_json_bytes

_PriorBuildStageContext = (
    StageContext[GeneFamilyConfig]
    | StageContext[JoungAtlasConfig]
    | StageContext[PathwayHallmarkConfig]
    | StageContext[SubcellularConfig]
)


@build(config=GeneFamilyConfig)
def gene_family(context: StageContext[GeneFamilyConfig]) -> None:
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
def subcellular(context: StageContext[SubcellularConfig]) -> None:
    """Build Jensen localization rows in canonical order."""
    catalog = load_gene_catalog(context.inputs["gene_catalog"])
    result = build_subcellular(
        catalog,
        context.inputs["jensen_compartments"].read_text(
            encoding="utf-8", errors="replace"
        ),
        context.config,
    )
    _publish_result(context, result, catalog=catalog)


@build(config=JoungAtlasConfig)
def joung_tfatlas(context: StageContext[JoungAtlasConfig]) -> None:
    """Build signed TF-response rows from the acquired Joung H5AD."""
    catalog = load_gene_catalog(context.inputs["gene_catalog"])
    result = build_joung_tfatlas(
        catalog,
        context.inputs["joung_h5ad"],
        context.config,
    )
    _publish_result(context, result, catalog=catalog)


@build(config=PathwayHallmarkConfig)
def pathway_hallmark(context: StageContext[PathwayHallmarkConfig]) -> None:
    """Build Hallmark pathway membership rows from the pinned GMT."""
    catalog = load_gene_catalog(context.inputs["gene_catalog"])
    result = build_pathway_hallmark(
        catalog,
        context.inputs["hallmark_gmt"].read_text(encoding="utf-8"),
        context.config,
    )
    _publish_result(context, result, catalog=catalog)


@build(config=Family64Config)
def family64_noninteraction(context: StageContext[Family64Config]) -> None:
    """Fit the response-informed family64 mapping without loading hold truth."""
    catalog = load_gene_catalog(context.inputs["gene_catalog"])
    blocks = {
        name: load_prior_build(context.inputs[name], catalog=catalog)
        for name in context.config.source_names
    }
    result = assemble_family64(
        catalog,
        blocks,
        context.inputs["split_identity"],
        context.inputs["coefficient_targets"],
        context.config,
    )
    _publish_family64(context, result)


@build(config=Family64MLPConfig)
def family64_mlp(context: StageContext[Family64MLPConfig]) -> None:
    """Fit the non-linear MLP response-informed family64 mapping on fit targets."""
    catalog = load_gene_catalog(context.inputs["gene_catalog"])
    blocks = {
        name: load_prior_build(context.inputs[name], catalog=catalog)
        for name in context.config.source_names
    }
    result = assemble_family64_mlp(
        catalog,
        blocks,
        context.inputs["split_identity"],
        context.inputs["coefficient_targets"],
        context.config,
    )
    _write_family64_build(context.outputs["prior"], result)
    write_bytes_atomic(
        context.outputs["metadata"], canonical_model_json_bytes(result.metadata)
    )


def _publish_family64(
    context: StageContext[Family64Config], result: Family64Build
) -> None:
    """Publish the split artifact and reject an unexplained baseline mismatch."""
    historical_path = context.inputs.get("historical")
    repeated_path = context.inputs.get("repeated_modern")
    comparison = compare_family64_baselines(
        result,
        historical_path=historical_path,
        repeated_modern_path=repeated_path,
    )
    if comparison.classification == "repeat_mismatch":
        raise ValueError("independent family64 repeat differs from the candidate")
    _write_family64_build(context.outputs["prior"], result)
    write_bytes_atomic(
        context.outputs["metadata"], canonical_model_json_bytes(result.metadata)
    )
    write_bytes_atomic(
        context.outputs["comparison"], canonical_model_json_bytes(comparison)
    )


def _publish_result(
    context: _PriorBuildStageContext,
    result: PriorBuild,
    *,
    catalog: GeneCatalog | None = None,
) -> None:
    """Publish arrays, metadata, and the ordered baseline classification."""
    historical = _optional_build(context, "historical", catalog=catalog)
    repeated_modern = _optional_build(context, "repeated_modern", catalog=catalog)
    comparison = compare_baselines(
        result,
        historical=historical,
        repeated_modern=repeated_modern,
    )
    if comparison.classification == "repeat_mismatch":
        raise ValueError("independent modern repeat differs from the candidate build")
    _write_prior_build(context.outputs["prior"], result)
    write_bytes_atomic(
        context.outputs["metadata"], canonical_model_json_bytes(result.metadata)
    )
    write_bytes_atomic(
        context.outputs["comparison"], canonical_model_json_bytes(comparison)
    )


def _optional_build(
    context: _PriorBuildStageContext,
    name: str,
    *,
    catalog: GeneCatalog | None = None,
) -> PriorBuild | None:
    """Load an optional comparison artifact when the plan supplied one."""
    path = context.inputs.get(name)
    return None if path is None else load_prior_build(path, catalog=catalog)


def _write_prior_build(destination: Path, result: PriorBuild) -> None:
    """Map one reconstructed prior into its persisted archive schema."""
    write_npz_compressed_atomic(
        destination,
        {
            "E": result.matrix,
            "mask": result.mask,
            "hgnc_ids": np.asarray(result.hgnc_ids),
        },
    )


def _write_family64_build(destination: Path, result: Family64Build) -> None:
    """Map the three frozen family64 splits into their persisted archive schema."""
    write_npz_compressed_atomic(
        destination,
        {
            "family64_fit": result.features["fit"],
            "family64_tune": result.features["tune"],
            "family64_hold_proxy": result.features["hold_proxy"],
            "perts_fit": np.asarray(result.labels["fit"]),
            "perts_tune": np.asarray(result.labels["tune"]),
            "perts_hold_proxy": np.asarray(result.labels["hold_proxy"]),
            "hgnc_ids_fit": np.asarray(result.hgnc_ids["fit"]),
            "hgnc_ids_tune": np.asarray(result.hgnc_ids["tune"]),
            "hgnc_ids_hold_proxy": np.asarray(result.hgnc_ids["hold_proxy"]),
        },
    )
