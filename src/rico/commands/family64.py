"""Execute the source-derived prior graph through family64."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from viper import execution
from viper.artifacts import StageArtifactRef
from viper.authoring import ExperimentDraft, plan, run_artifact
from viper.benchmark import RunArtifactDraft
from viper.execution import resolve_run_reference
from viper.execution.results import RunResult
from viper.references import GitFileRef, GitSource, ResolvedRunRef
from viper.repository import read_source
from viper.runtime import (
    CPUComputeSpec,
    CUDAComputeSpec,
    LocalEnvSpec,
    observe_python_env,
)

from rico.plans.identifiers import declare_gene_catalog_build_experiment
from rico.plans.priors.family64 import (
    Family64SourceArtifacts,
    declare_noninteraction_family64_experiment,
)
from rico.plans.priors.interactions import (
    InteractionBuildConfigs,
    InteractionSourceArtifacts,
    declare_interaction_family_experiment,
)
from rico.plans.priors.multiplex_diffusion import (
    MultiplexSourceArtifacts,
    declare_multiplex_diffusion_experiment,
)
from rico.plans.priors.protein_domains import declare_protein_domain_experiment
from rico.priors.family64 import Family64Config
from rico.priors.interactions import (
    CompressionConfig,
    CorumConfig,
    PpiUnionConfig,
    SourceIdentity,
)
from rico.priors.sources import load_prior_source_catalog
from rico.priors.uniprot import load_uniprot_response_pins

DEFAULT_RUNS = {
    "slim_atlas": (
        "viper://machina/rico@"
        "5a362115e9f32fcfb49114486100f9af5672bc1b1c1c8eeeb5b77fc81984c395/"
        "experiments/k562_atlas_slim_materialization/runs/canonical/"
        "01M2V09AYNNNSA244ENZHKSMP8/resolved.yaml"
    ),
    "hgnc": (
        "experiments/prior_source_hgnc/runs/canonical/"
        "01M2QJC3072HRE6DD5SJ114D1G/resolved.yaml"
    ),
    "uniprot": (
        "experiments/prior_source_uniprot_features/runs/canonical/"
        "01M2QYQG16DQ46JCC53ZXA5KK4/resolved.yaml"
    ),
    "jensen_compartments": (
        "experiments/prior_source_jensen_compartments/runs/canonical/"
        "01M2QJCG1GNVV5DN2BWBY6TT0R/resolved.yaml"
    ),
    "joung_tfatlas": (
        "experiments/prior_source_joung_tfatlas/runs/canonical/"
        "01M2QHTB9K0E9JGBWYH96MKX9A/resolved.yaml"
    ),
    "msigdb_hallmark": (
        "experiments/prior_source_msigdb_hallmark/runs/canonical/"
        "01M2QJDGF5JA5X9582W8PP1H0Y/resolved.yaml"
    ),
    "apid": (
        "experiments/prior_source_apid/runs/canonical/"
        "01M2QM27K1F4BE0E1MY75PNTCH/resolved.yaml"
    ),
    "biogrid": (
        "experiments/prior_source_biogrid/runs/canonical/"
        "01M2QJGGRB0P301H2Z1NJPD2B8/resolved.yaml"
    ),
    "complex_portal": (
        "experiments/prior_source_complex_portal/runs/canonical/"
        "01M2QJDR31A03W6867RZQ51H6C/resolved.yaml"
    ),
    "comppi_interactions": (
        "experiments/prior_source_comppi_interactions/runs/canonical/"
        "01M2QM45AMH156XV9AREW5N5G4/resolved.yaml"
    ),
    "comppi_localizations": (
        "experiments/prior_source_comppi_localizations/runs/canonical/"
        "01M2QM5CZC5AV7W89FDKT45QK2/resolved.yaml"
    ),
    "huri": (
        "experiments/prior_source_huri/runs/canonical/"
        "01M2QJH8MDJWMGTY9EQQBCK6WW/resolved.yaml"
    ),
    "intact": (
        "experiments/prior_source_intact/runs/canonical/"
        "01M2QJJ1V801GAXAAG4BXYXXJN/resolved.yaml"
    ),
    "corum": (
        "experiments/prior_source_corum/runs/canonical/"
        "01M2QFXWGFTCMYEV7S55B4B08M/resolved.yaml"
    ),
}


def _run_reference(root: Path, value: str) -> ResolvedRunRef:
    source = value if value.startswith("viper://") else root / value
    return resolve_run_reference(root, source)


def _artifact(
    root: Path,
    run: str | ResolvedRunRef,
    stage_id: str,
    artifact_name: str,
    path: str,
) -> RunArtifactDraft:
    reference = _run_reference(root, run) if isinstance(run, str) else run
    return run_artifact(
        reference,
        StageArtifactRef(stage_id=stage_id, artifact_name=artifact_name),
        path=path,
        data_role="training",
    )


def slim_atlas_artifact(
    root: Path,
    run: str | ResolvedRunRef = DEFAULT_RUNS["slim_atlas"],
) -> RunArtifactDraft:
    """Build a RunArtifactDraft for the slim atlas from any resolved run reference."""
    return _artifact(
        root,
        run,
        "build_slim_atlas",
        "slim_atlas",
        "inputs/atlas/slim.h5ad",
    )


def _environment(root: Path, device: str) -> tuple[GitSource, LocalEnvSpec]:
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA execution requested but torch cannot see CUDA")
    source = read_source(root)
    compute = (
        CUDAComputeSpec(model=torch.cuda.get_device_name(0), count=1)
        if device == "cuda"
        else CPUComputeSpec()
    )
    return source, LocalEnvSpec(
        compute=compute,
        lockfile=GitFileRef(
            repository=source.repository,
            commit=source.commit,
            path="pyproject.toml",
        ),
        python_env=observe_python_env(),
    )


def _execute(
    root: Path,
    experiment: ExperimentDraft,
    source: GitSource,
    environment: LocalEnvSpec,
) -> RunResult:
    return execution.run(
        plan(experiment=experiment, source=source, env=environment),
        repository_root=root,
    )


def _source_identity(root: Path, source_id: str) -> SourceIdentity:
    catalog = load_prior_source_catalog(root / "evidence/priors/source_catalog.json")
    matches = [source for source in catalog.sources if source.source_id == source_id]
    if len(matches) != 1 or len(matches[0].files) != 1:
        raise ValueError(f"source catalog must define one file for {source_id}")
    source_file = matches[0].files[0]
    return SourceIdentity(
        input_name=source_id,
        source_id=source_id,
        bytes=source_file.bytes,
        sha256=source_file.sha256,
    )


def execute_family64_foundation(
    root: Path,
    slim: RunArtifactDraft,
    *,
    response_run: str | ResolvedRunRef,
    response_stage: str,
    response_artifact: str,
    coefficient_run: str | ResolvedRunRef,
    coefficient_stage: str,
    coefficient_artifact: str,
    device: str = "cpu",
    gene_catalog_run: str | ResolvedRunRef | None = None,
    protein_domains_run: str | ResolvedRunRef | None = None,
    interaction_family_run: str | ResolvedRunRef | None = None,
) -> dict[str, ResolvedRunRef]:
    source, environment = _environment(root, device)
    hgnc = _artifact(
        root,
        DEFAULT_RUNS["hgnc"],
        "download_hgnc_complete_set",
        "source",
        "inputs/sources/hgnc_complete_set.json",
    )
    if gene_catalog_run is not None:
        gene_catalog_reference = (
            _run_reference(root, gene_catalog_run)
            if isinstance(gene_catalog_run, str)
            else gene_catalog_run
        )
    else:
        gene_catalog_result = _execute(
            root,
            declare_gene_catalog_build_experiment(
                slim_atlas=slim,
                hgnc_complete_set=hgnc,
            ),
            source,
            environment,
        )
        gene_catalog_reference = gene_catalog_result.reference
    catalog = _artifact(
        root,
        gene_catalog_reference,
        "build_k562_gene_catalog",
        "gene_catalog",
        "inputs/identifiers/gene_catalog.json",
    )
    requests = _artifact(
        root,
        gene_catalog_reference,
        "build_k562_gene_catalog",
        "uniprot_request_manifest",
        "inputs/identifiers/uniprot_feature_requests.json",
    )
    uniprot_run = _run_reference(root, DEFAULT_RUNS["uniprot"])
    source_index = _artifact(
        root,
        uniprot_run,
        "index_uniprot_sources",
        "source_index",
        "inputs/uniprot/source_index.json",
    )
    pins = load_uniprot_response_pins(
        root / "evidence/priors/uniprot_feature_sources.json"
    )
    response_chunks = {
        pin.request_id: _artifact(
            root,
            uniprot_run,
            f"download_uniprot_{pin.request_id}",
            "source",
            f"inputs/uniprot/{pin.request_id}.tsv",
        )
        for pin in pins.chunks
    }
    if protein_domains_run is not None:
        protein_reference = (
            _run_reference(root, protein_domains_run)
            if isinstance(protein_domains_run, str)
            else protein_domains_run
        )
    else:
        protein_result = _execute(
            root,
            declare_protein_domain_experiment(
                gene_catalog=catalog,
                request_manifest=requests,
                source_index=source_index,
                response_chunks=response_chunks,
            ),
            source,
            environment,
        )
        protein_reference = protein_result.reference

    if interaction_family_run is not None:
        interaction_reference = (
            _run_reference(root, interaction_family_run)
            if isinstance(interaction_family_run, str)
            else interaction_family_run
        )
    else:
        interaction_ids = (
            "biogrid",
            "intact",
            "huri",
            "apid",
            "complex_portal",
            "comppi_interactions",
            "comppi_localizations",
        )
        catalog_model = load_prior_source_catalog(
            root / "evidence/priors/source_catalog.json"
        )
        source_by_id = {item.source_id: item for item in catalog_model.sources}
        interaction_sources = {
            source_id: _artifact(
                root,
                DEFAULT_RUNS[source_id],
                f"download_{source_id}_{source_by_id[source_id].files[0].file_id}",
                "source",
                f"inputs/interactions/{source_by_id[source_id].files[0].filename}",
            )
            for source_id in interaction_ids
        }
        identities = tuple(
            _source_identity(root, source_id) for source_id in interaction_ids
        )
        corum_identity = _source_identity(root, "corum")
        corum_source = _artifact(
            root,
            DEFAULT_RUNS["corum"],
            f"download_corum_{source_by_id['corum'].files[0].file_id}",
            "source",
            f"inputs/interactions/{source_by_id['corum'].files[0].filename}",
        )
        interaction_result = _execute(
            root,
            declare_interaction_family_experiment(
                InteractionSourceArtifacts(
                    gene_catalog=catalog,
                    request_manifest=requests,
                    interaction_sources=interaction_sources,
                    corum_source=corum_source,
                ),
                InteractionBuildConfigs(
                    union=PpiUnionConfig(sources=identities),
                    spectral=CompressionConfig(),
                    corum=CorumConfig(source=corum_identity),
                ),
            ),
            source,
            environment,
        )
        interaction_reference = interaction_result.reference

    split_identity = _artifact(
        root,
        response_run,
        response_stage,
        response_artifact,
        "inputs/responses/response_target_base_for_split_identity.npz",
    )
    coefficient_targets = _artifact(
        root,
        coefficient_run,
        coefficient_stage,
        coefficient_artifact,
        "inputs/responses/coefficient_targets.npz",
    )
    family_result = _execute(
        root,
        declare_noninteraction_family64_experiment(
            Family64SourceArtifacts(
                gene_catalog=catalog,
                hgnc_complete_set=hgnc,
                request_manifest=requests,
                source_index=source_index,
                response_chunks=response_chunks,
                jensen_compartments=_artifact(
                    root,
                    DEFAULT_RUNS["jensen_compartments"],
                    "download_jensen_compartments_integrated_compartments",
                    "source",
                    "inputs/sources/jensen_compartments.tsv",
                ),
                joung_h5ad=_artifact(
                    root,
                    DEFAULT_RUNS["joung_tfatlas"],
                    "decompress_joung_tfatlas",
                    "decompressed_source",
                    "inputs/sources/joung_tfatlas.h5ad",
                ),
                hallmark_gmt=_artifact(
                    root,
                    DEFAULT_RUNS["msigdb_hallmark"],
                    "download_msigdb_hallmark_hallmark_gene_sets",
                    "source",
                    "inputs/sources/hallmark.gmt",
                ),
                protein_domains=_artifact(
                    root,
                    protein_reference,
                    "build_protein_domains",
                    "protein_domains",
                    "inputs/priors/protein_domains.npz",
                ),
                corum=_artifact(
                    root,
                    interaction_reference,
                    "compress_corum",
                    "corum",
                    "inputs/priors/corum.npz",
                ),
                ppi_spectral=_artifact(
                    root,
                    interaction_reference,
                    "compress_ppi_spectral",
                    "ppi_spectral",
                    "inputs/priors/ppi_spectral.npz",
                ),
                split_identity=split_identity,
                coefficient_targets=coefficient_targets,
            )
        ),
        source,
        environment,
    )
    return {
        "gene_catalog": gene_catalog_reference,
        "protein_domains": protein_reference,
        "interaction_family": interaction_reference,
        "family64": family_result.reference,
    }


def execute_stored_multiplex_family64(
    root: Path,
    *,
    response_run: str | ResolvedRunRef,
    response_stage: str,
    response_artifact: str,
    coefficient_run: str | ResolvedRunRef,
    coefficient_stage: str,
    coefficient_artifact: str,
    device: str = "cpu",
    gene_catalog_run: str | ResolvedRunRef | None = None,
    protein_domains_run: str | ResolvedRunRef | None = None,
    interaction_family_run: str | ResolvedRunRef | None = None,
) -> dict[str, ResolvedRunRef]:
    """Build multiplex family64 from stored source-derived prior artifacts."""
    source, environment = _environment(root, device)
    foundation = execute_family64_foundation(
        root,
        slim_atlas_artifact(root),
        response_run=response_run,
        response_stage=response_stage,
        response_artifact=response_artifact,
        coefficient_run=coefficient_run,
        coefficient_stage=coefficient_stage,
        coefficient_artifact=coefficient_artifact,
        device=device,
        gene_catalog_run=gene_catalog_run,
        protein_domains_run=protein_domains_run,
        interaction_family_run=interaction_family_run,
    )
    gene_catalog = _artifact(
        root,
        foundation["gene_catalog"],
        "build_k562_gene_catalog",
        "gene_catalog",
        "inputs/identifiers/gene_catalog.json",
    )
    family = foundation["family64"]
    interaction = foundation["interaction_family"]
    protein = foundation["protein_domains"]
    multiplex = _execute(
        root,
        declare_multiplex_diffusion_experiment(
            MultiplexSourceArtifacts(
                gene_catalog=gene_catalog,
                gene_family=_artifact(
                    root,
                    family,
                    "build_gene_family",
                    "prior",
                    "inputs/priors/gene_family.npz",
                ),
                protein_domains=_artifact(
                    root,
                    protein,
                    "build_protein_domains",
                    "protein_domains",
                    "inputs/priors/protein_domains.npz",
                ),
                subcellular=_artifact(
                    root,
                    family,
                    "build_subcellular",
                    "prior",
                    "inputs/priors/subcellular.npz",
                ),
                corum=_artifact(
                    root,
                    interaction,
                    "compress_corum",
                    "corum",
                    "inputs/priors/corum.npz",
                ),
                pathway_hallmark=_artifact(
                    root,
                    family,
                    "build_pathway_hallmark",
                    "prior",
                    "inputs/priors/pathway_hallmark.npz",
                ),
                ppi_spectral=_artifact(
                    root,
                    interaction,
                    "compress_ppi_spectral",
                    "ppi_spectral",
                    "inputs/priors/ppi_spectral.npz",
                ),
                joung_tfatlas=_artifact(
                    root,
                    family,
                    "build_joung_tfatlas",
                    "prior",
                    "inputs/priors/joung_tfatlas.npz",
                ),
                split_identity=_artifact(
                    root,
                    response_run,
                    response_stage,
                    response_artifact,
                    "inputs/responses/response_target_base_for_split_identity.npz",
                ),
                coefficient_targets=_artifact(
                    root,
                    coefficient_run,
                    coefficient_stage,
                    coefficient_artifact,
                    "inputs/responses/coefficient_targets.npz",
                ),
            ),
            family_config=Family64Config(
                target_mode="direct_whiten_svd64",
                dimensions=64,
                source_names=(
                    "gene_family",
                    "protein_domains",
                    "subcellular",
                    "corum",
                    "pathway_hallmark",
                    "ppi_spectral",
                    "grn_ppr_src",
                    "grn_ppr_snk",
                    "grn_ripple",
                ),
                penalties={
                    "gene_family": 1.0,
                    "protein_domains": 1.0,
                    "subcellular": 1.0,
                    "corum": 1.0,
                    "pathway_hallmark": 1.0,
                    "ppi_spectral": 0.25,
                    "grn_ppr_src": 1.0,
                    "grn_ppr_snk": 1.0,
                    "grn_ripple": 1.0,
                },
                ridge_scale=100_000.0,
            ),
            experiment_id=(
                "k562_multiplex_graph_diffusion_and_family64_stored_source_derived"
            ),
        ),
        source,
        environment,
    )
    return {**foundation, "stored_multiplex_family64": multiplex.reference}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--response-run", required=True)
    parser.add_argument("--response-stage", default="build_response_target_base")
    parser.add_argument("--response-artifact", default="response_target_base")
    parser.add_argument("--coefficient-run", required=True)
    parser.add_argument("--coefficient-stage", default="extract_coefficient_targets")
    parser.add_argument("--coefficient-artifact", default="coefficient_targets")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--gene-catalog-run")
    parser.add_argument("--protein-domains-run")
    parser.add_argument("--interaction-family-run")
    parser.add_argument(
        "--multiplex",
        action="store_true",
        help="Also build the stored-artifact multiplex family64 run.",
    )
    return parser


def main() -> None:
    arguments = _parser().parse_args()
    root = arguments.root.resolve()
    if arguments.multiplex:
        results = execute_stored_multiplex_family64(
            root,
            response_run=arguments.response_run,
            response_stage=arguments.response_stage,
            response_artifact=arguments.response_artifact,
            coefficient_run=arguments.coefficient_run,
            coefficient_stage=arguments.coefficient_stage,
            coefficient_artifact=arguments.coefficient_artifact,
            device=arguments.device,
            gene_catalog_run=arguments.gene_catalog_run,
            protein_domains_run=arguments.protein_domains_run,
            interaction_family_run=arguments.interaction_family_run,
        )
    else:
        results = execute_family64_foundation(
            root,
            slim_atlas_artifact(root),
            response_run=arguments.response_run,
            response_stage=arguments.response_stage,
            response_artifact=arguments.response_artifact,
            coefficient_run=arguments.coefficient_run,
            coefficient_stage=arguments.coefficient_stage,
            coefficient_artifact=arguments.coefficient_artifact,
            device=arguments.device,
            gene_catalog_run=arguments.gene_catalog_run,
            protein_domains_run=arguments.protein_domains_run,
            interaction_family_run=arguments.interaction_family_run,
        )
    print(
        json.dumps(
            {
                name: reference.model_dump(mode="json")
                for name, reference in results.items()
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
