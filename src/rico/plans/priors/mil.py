"""Declare the FIT-fitted interaction, text, process and regulatory inputs for MIL."""

import json
from collections.abc import Mapping
from pathlib import Path

from viper.authoring import StageDraft, StageInputDraft, download, stage
from viper.http import HttpRequestSpec, HttpRetrievalPolicy

from rico.plans.mil import artifact
from rico.plans.priors.sources import declare_catalog_source_experiment
from rico.stages.priors.curated_regulation import curated_regulation
from rico.stages.priors.depmap import depmap_relation
from rico.stages.priors.genept import genept_identity
from rico.stages.priors.mil_identity import interaction_identity
from rico.stages.priors.process_exposures import process_exposures
from rico.stages.priors.regulatory_evidence import regulatory_evidence
from rico.stages.priors.string import string_interactions


def download_source(
    stage_id: str,
    request: HttpRequestSpec,
    path: str,
    *,
    redirects: int = 0,
    redirect_hosts: tuple[str, ...] = (),
) -> StageDraft:
    """Limit each provider to its pinned file size and declared redirect hosts."""
    if not request.url.host:
        raise ValueError("Source URL has no host")
    if request.expected_body_bytes is None or request.expected_body_sha256 is None:
        raise ValueError("MIL provider files require a pinned size and SHA-256")
    return download(
        stage_id=stage_id,
        inputs={"source": request},
        outputs={"source": artifact(path)},
        policy=HttpRetrievalPolicy(
            allowed_schemes=frozenset({"https"}),
            allowed_ports=frozenset({443}),
            allowed_hosts=frozenset({request.url.host, *redirect_hosts}),
            max_redirects=redirects,
            max_body_bytes=request.expected_body_bytes,
            timeout_seconds=1800,
        ),
    )


def interaction_stages(
    root: Path, inputs: Mapping[str, StageInputDraft]
) -> tuple[StageDraft, ...]:
    """Fit 112 principal components using the STRING profiles of FIT genes."""
    acquisition = declare_catalog_source_experiment(
        root / "configs/priors/source_catalog.json", "string"
    )
    downloads = acquisition.variants["canonical"].stages
    graph = stage(
        string_interactions,
        stage_id="build_string_interactions",
        inputs={
            **inputs,
            "aliases": downloads["download_string_aliases"].outputs["source"],
            "links": downloads["download_string_links"].outputs["source"],
        },
        outputs={
            "graph": artifact("priors/string.npz"),
            "metadata": artifact("priors/string.json"),
        },
        input_roots="download",
        reuse="verified",
    )
    projection = stage(
        interaction_identity,
        stage_id="fit_mil_interaction_identity",
        inputs={**inputs, "interactions": graph.outputs["graph"]},
        outputs={"identity": artifact("priors/interaction_features.pt")},
        input_roots="download",
        reuse="verified",
    )
    return (*downloads.values(), graph, projection)


def genept_stages(
    root: Path, inputs: Mapping[str, StageInputDraft]
) -> tuple[StageDraft, ...]:
    """Persist the publisher's archive and the FIT-fitted projection separately."""
    request = HttpRequestSpec.model_validate_json(
        (root / "configs/inputs/genept_source.json").read_bytes()
    )
    acquisition = download_source(
        "download_genept_embeddings", request, "source/data_embedding.zip", redirects=5
    )
    projection = stage(
        genept_identity,
        stage_id="fit_mil_genept_identity",
        inputs={**inputs, "source": acquisition.outputs["source"]},
        outputs={"identity": artifact("priors/genept.pt")},
        input_roots="download",
        reuse="verified",
    )
    return (acquisition, projection)


def depmap_stages(
    root: Path, inputs: Mapping[str, StageInputDraft]
) -> tuple[StageDraft, ...]:
    """Persist the publisher's CSV and the reconstructed relation separately."""
    request = HttpRequestSpec.model_validate_json(
        (root / "configs/inputs/depmap_source.json").read_bytes()
    )
    acquisition = download_source(
        "download_depmap_gene_effects",
        request,
        "source/CRISPRGeneEffect.csv",
        redirects=5,
        redirect_hosts=("s3-eu-west-1.amazonaws.com",),
    )
    projection = stage(
        depmap_relation,
        stage_id="build_mil_depmap_relation",
        inputs={**inputs, "source": acquisition.outputs["source"]},
        outputs={
            "relation": artifact("priors/depmap_relation.npz"),
            "metadata": artifact("priors/depmap_metadata.json"),
        },
        input_roots="download",
        reuse="verified",
    )
    return (acquisition, projection)


def process_stages(
    root: Path, inputs: Mapping[str, StageInputDraft]
) -> tuple[StageDraft, ...]:
    """Map perturbations to reactions, protein complexes and mitochondrial processes."""
    inputs = dict(inputs)
    sources = json.loads((root / "configs/inputs/process_sources.json").read_bytes())
    if set(sources) != {"reactome", "mitocarta", "transcripts"}:
        raise ValueError("MIL process source names differ")
    acquisitions = []
    for name, value in sources.items():
        request = HttpRequestSpec.model_validate(value)
        acquisition = download_source(
            f"download_process_{name}", request, f"sources/{name}"
        )
        acquisitions.append(acquisition)
        inputs[name] = acquisition.outputs["source"]
    compilation = stage(
        process_exposures,
        stage_id="build_mil_process_exposures",
        inputs=inputs,
        outputs={
            "graph": artifact("priors/process_exposures.npz"),
            "metadata": artifact("priors/process_exposures.json"),
        },
        input_roots="download",
        reuse="verified",
    )
    return (*acquisitions, compilation)


def regulation_stages(inputs: Mapping[str, StageInputDraft]) -> tuple[StageDraft, ...]:
    """Reuse original download records and retain both regulatory edge sets."""
    compilation = stage(
        curated_regulation,
        stage_id="build_mil_curated_regulation",
        inputs=inputs,
        outputs={
            "unsigned_edges": artifact("priors/unsigned_edges.json"),
            "signed_edges": artifact("priors/signed_edges.json"),
        },
        input_roots="download",
        reuse="verified",
    )
    return (compilation,)


FILENAMES = {
    "abc": "abc.bed.gz",
    "ccre": "ccre.bed.gz",
    "gene_cache": "gene_coordinates.npz",
    "region_profiles": "region_profiles.npz",
    "region_metadata": "K562_metadata.json",
    "binding_mapping": "K562_binding_mapping.json",
}


def regulatory_evidence_stages(
    root: Path, inputs: Mapping[str, StageInputDraft]
) -> tuple[StageDraft, ...]:
    """Retain raw measurements and fit feature statistics only on FIT-linked regions."""
    inputs = dict(inputs)
    sources = json.loads(
        (root / "configs/inputs/regulatory_evidence_sources.json").read_bytes()
    )
    if set(sources) != set(FILENAMES):
        raise ValueError("Regulatory evidence source names differ")
    acquisitions = []
    for name, value in sources.items():
        request = HttpRequestSpec.model_validate(value)
        acquisition = download_source(
            f"download_regulatory_{name}",
            request,
            f"sources/{FILENAMES[name]}",
            redirects=2,
            redirect_hosts=("encode-public.s3.amazonaws.com",)
            if request.url.host == "www.encodeproject.org"
            else (),
        )
        acquisitions.append(acquisition)
        inputs[name] = acquisition.outputs["source"]
    compilation = stage(
        regulatory_evidence,
        stage_id="build_mil_regulatory_evidence",
        inputs=inputs,
        outputs={
            "features": artifact("priors/regulatory_features.npz"),
            "metadata": artifact("priors/regulatory_evidence.json"),
        },
        input_roots="download",
        reuse="verified",
    )
    return (*acquisitions, compilation)


def mil_priors(
    root: Path,
    *,
    catalog: StageInputDraft,
    partitions: StageInputDraft,
    hgnc: StageInputDraft,
    corum: StageInputDraft,
    regulation: Mapping[str, StageInputDraft],
) -> tuple[tuple[StageDraft, ...], dict[str, StageInputDraft]]:
    """Fit MIL priors in the same gene order as the shared response inputs."""
    identity = {"catalog": catalog, "partitions": partitions}
    interactions = interaction_stages(root, identity)
    genept = genept_stages(root, identity)
    depmap = depmap_stages(root, {"catalog": catalog})
    process = process_stages(root, {**identity, "hgnc": hgnc, "corum": corum})
    curated = regulation_stages(regulation)
    regulatory = regulatory_evidence_stages(root, {**identity, "hgnc": hgnc})
    stages = (*interactions, *genept, *depmap, *process, *curated, *regulatory)
    return stages, {
        "interaction_features": interactions[-1].outputs["identity"],
        "genept": genept[-1].outputs["identity"],
        "depmap": depmap[-1].outputs["relation"],
        "process": process[-1].outputs["graph"],
        "regulatory": regulatory[-1].outputs["features"],
        "signed_edges": curated[-1].outputs["signed_edges"],
        "unsigned_edges": curated[-1].outputs["unsigned_edges"],
    }
