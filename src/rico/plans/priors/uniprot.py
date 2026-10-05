"""Declare pinned UniProt feature downloads and their coverage validation."""

from __future__ import annotations

from pathlib import Path

from viper.authoring import (
    ExperimentDraft,
    download,
    experiment,
    input,
    replicate,
    stage,
    variant,
)
from viper.benchmark import RunArtifactDraft
from viper.config import BuildConfig
from viper.http import CustomHttpDraft, HttpRequestSpec, HttpRetrievalPolicy
from viper.outputs import StageOutputs, output

from rico.artifact_loaders.path_file import load as load_path
from rico.config import Aria2Config
from rico.http import ARIA2_EXECUTABLE, transfer_with_aria2
from rico.priors.uniprot import load_uniprot_response_pins
from rico.stages.priors.uniprot import index_uniprot_sources


def declare_uniprot_source_experiment(
    *,
    request_manifest: RunArtifactDraft,
    response_pin_path: Path,
) -> ExperimentDraft:
    """Declare one download per request chunk and one complete coverage check."""
    pins = load_uniprot_response_pins(response_pin_path)
    downloads = {}
    for pin in pins.chunks:
        response = output(
            path=f"uniprot/{pin.request_id}.tsv",
            loader=load_path,
            data_role="training",
        )
        source_download = download(
            stage_id=f"download_uniprot_{pin.request_id}",
            inputs={
                "source": HttpRequestSpec(
                    url=pin.url,
                    version=f"uniprot-rest-{pin.request_id}",
                    expected_body_sha256=pin.sha256,
                    expected_body_bytes=pin.bytes,
                )
            },
            outputs=StageOutputs.model_validate({"source": response}),
            policy=HttpRetrievalPolicy(
                allowed_schemes=frozenset({"https"}),
                allowed_hosts=frozenset({"rest.uniprot.org"}),
                allowed_ports=frozenset({443}),
                max_redirects=1,
                max_body_bytes=pin.bytes,
                timeout_seconds=3_600,
            ),
            http=CustomHttpDraft(
                implementation=transfer_with_aria2,
                config=Aria2Config(connections=2),
                executables=(ARIA2_EXECUTABLE,),
            ),
        )
        downloads[pin.request_id] = source_download

    inputs = {
        "request_manifest": request_manifest,
        "response_pins": input(
            "response_pins",
            path=response_pin_path.as_posix(),
            data_role="training",
        ),
        **{
            f"response_{request_id}": source_download.outputs["source"]
            for request_id, source_download in downloads.items()
        },
    }
    source_index = stage(
        index_uniprot_sources,
        stage_id="index_uniprot_sources",
        config=BuildConfig(),
        inputs=inputs,
        outputs=StageOutputs.model_validate(
            {
                "source_index": output(
                    path="uniprot/source_index.json",
                    loader=load_path,
                    data_role="training",
                )
            }
        ),
    )
    stages = {
        f"download_uniprot_{request_id}": source_download
        for request_id, source_download in downloads.items()
    }
    stages["index_uniprot_sources"] = source_index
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
