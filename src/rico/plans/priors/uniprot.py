"""Declare pinned UniProt feature downloads and their coverage validation."""

from __future__ import annotations

from pathlib import Path

from viper.authoring import (
    ExperimentDraft,
    StageDraft,
    StageInputDraft,
    download,
    experiment,
    replicate,
    stage,
    variant,
)
from viper.http import (
    CustomHttpDraft,
    EnvSecretRef,
    HttpOrigin,
    HttpRequestSpec,
    HttpRetrievalPolicy,
)
from viper.outputs import output
from viper.roles import DataRole

from rico.config import Aria2Config
from rico.http import ARIA2_EXECUTABLE, transfer_with_aria2
from rico.priors.uniprot import UniProtResponsePinManifest, load_uniprot_response_pins
from rico.stages.priors.uniprot import UniProtSourceConfig, index_uniprot_sources

ARCHIVE = HttpOrigin(scheme="https", host="storage.googleapis.com", port=443)
ARCHIVE_TOKEN = EnvSecretRef(
    variable="RICO_DATA_TOKEN",
    header="authorization",
    prefix="Bearer ",
    authorized_origins=frozenset({ARCHIVE}),
)


def declare_uniprot_source_pipeline(
    *,
    request_manifest: StageInputDraft,
    pins: UniProtResponsePinManifest,
) -> dict[str, StageDraft]:
    """Declare one download per request chunk and one complete coverage check."""
    downloads = {}
    for pin in pins.chunks:
        response = output(
            relative_path=f"uniprot/{pin.request_id}.tsv",
            data_role=DataRole.TRAIN,
        )
        # The accession manifest records the query. The archive preserves
        # its answer even after UniProt revises the entries.
        archived = pin.archive_url is not None
        source_download = download(
            stage_id=f"download_uniprot_{pin.request_id}",
            inputs={
                "source": HttpRequestSpec(
                    url=pin.archive_url or pin.url,
                    credentials=ARCHIVE_TOKEN if archived else None,
                    version=f"uniprot-rest-{pin.request_id}",
                    expected_body_sha256=pin.sha256,
                    expected_body_bytes=pin.bytes,
                )
            },
            outputs={"source": response},
            policy=HttpRetrievalPolicy(
                allowed_schemes=frozenset({"https"}),
                allowed_hosts=frozenset(
                    {ARCHIVE.host if archived else "rest.uniprot.org"}
                ),
                allowed_ports=frozenset({443}),
                max_redirects=0 if archived else 1,
                max_body_bytes=pin.bytes,
                timeout_seconds=3_600,
            ),
            http=None
            if archived
            else CustomHttpDraft(
                implementation=transfer_with_aria2,
                config=Aria2Config(connections=2),
                executables=(ARIA2_EXECUTABLE,),
            ),
        )
        downloads[pin.request_id] = source_download

    inputs: dict[str, StageInputDraft] = {
        "request_manifest": request_manifest,
        **{
            f"response_{request_id}": source_download.outputs["source"]
            for request_id, source_download in downloads.items()
        },
    }
    stages = {
        f"download_uniprot_{request_id}": source_download
        for request_id, source_download in downloads.items()
    }
    stages["index_uniprot_sources"] = declare_uniprot_index(inputs, pins)
    return stages


def declare_uniprot_index(
    inputs: dict[str, StageInputDraft], pins: UniProtResponsePinManifest | None
) -> StageDraft:
    """Bind each TSV file to the accessions assigned to its request."""
    return stage(
        index_uniprot_sources,
        stage_id="index_uniprot_sources",
        config=UniProtSourceConfig(response_pins=pins),
        inputs=inputs,
        outputs={
            "source_index": output(
                relative_path="uniprot/source_index.json",
                data_role=DataRole.TRAIN,
            )
        },
        input_roots="download",
    )


def declare_uniprot_source_experiment(
    *,
    request_manifest: StageInputDraft,
    response_pin_path: Path,
) -> ExperimentDraft:
    """Retrieve each provider chunk and validate complete catalog coverage."""
    stages = declare_uniprot_source_pipeline(
        request_manifest=request_manifest,
        pins=load_uniprot_response_pins(response_pin_path),
    )
    source_index = stages["index_uniprot_sources"]
    return experiment(
        experiment_id="prior_source_uniprot_features",
        variants=(
            variant(
                "canonical",
                stages=stages,
                estimator=source_index.outputs["source_index"],
            ),
        ),
        replicates=(replicate(seed=0),),
    )
