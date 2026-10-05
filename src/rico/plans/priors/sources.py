"""Declare one reusable VIPER acquisition stage per primitive source file."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from urllib.parse import urlsplit

from viper.authoring import (
    ExperimentDraft,
    StageDraft,
    download,
    experiment,
    replicate,
    stage,
    variant,
)
from viper.benchmark import RunArtifactDraft
from viper.http import CustomHttpDraft, HttpRequestSpec, HttpRetrievalPolicy
from viper.outputs import StageOutputs, output

from rico.artifact_loaders.path_file import load as load_path
from rico.config import Aria2Config, FormPostConfig, PriorSourceRestoreConfig
from rico.http import ARIA2_EXECUTABLE, transfer_form_post, transfer_with_aria2
from rico.priors.sources import (
    PrimitiveSource,
    PrimitiveSourceFile,
    load_prior_source_catalog,
)
from rico.stages.priors.sources import restore_prior_source


def declare_http_source_file(
    source: PrimitiveSource,
    source_file: PrimitiveSourceFile,
) -> StageDraft:
    """Declare a native VIPER download for one complete provider file."""
    if source_file.request.method != "GET" or source_file.request.url is None:
        raise ValueError(
            f"{source.source_id}/{source_file.file_id} is not a GET source"
        )
    url = str(source_file.request.url)
    parsed = urlsplit(url)
    if parsed.hostname is None or parsed.scheme not in {"http", "https"}:
        raise ValueError(f"source URL lacks an HTTP origin: {url}")
    scheme = "https" if parsed.scheme == "https" else "http"
    request = HttpRequestSpec(
        url=source_file.request.url,
        headers=source_file.request.headers,
        version=source.version,
        expected_body_sha256=source_file.sha256,
        expected_body_bytes=source_file.bytes,
        credentials=source_file.request.credentials,
    )
    source_output = output(
        path=f"{source.source_id}/{source_file.filename}",
        loader=load_path,
        data_role="training",
    )
    return download(
        stage_id=f"download_{source.source_id}_{source_file.file_id}",
        inputs={"source": request},
        outputs=StageOutputs.model_validate({"source": source_output}),
        policy=HttpRetrievalPolicy(
            allowed_schemes=frozenset({scheme}),
            allowed_hosts=frozenset(
                {parsed.hostname, *source_file.request.redirect_hosts}
            ),
            allowed_ports=frozenset(
                {parsed.port or (443 if parsed.scheme == "https" else 80)}
            ),
            max_redirects=5,
            max_body_bytes=source_file.bytes,
            timeout_seconds=21_600,
        ),
        http=(
            CustomHttpDraft(
                implementation=transfer_with_aria2,
                config=Aria2Config(),
                executables=(ARIA2_EXECUTABLE,),
            )
            if source_file.request.credentials is None
            else None
        ),
    )


def declare_restored_source_file(
    source: PrimitiveSource,
    source_file: PrimitiveSourceFile,
    retained_source: RunArtifactDraft,
) -> StageDraft:
    """Declare digest-checked restoration for one provider file retained elsewhere."""
    if source_file.request.method != "restore":
        raise ValueError(
            f"{source.source_id}/{source_file.file_id} is not a restore source"
        )
    return stage(
        restore_prior_source,
        stage_id=f"restore_{source.source_id}_{source_file.file_id}",
        config=PriorSourceRestoreConfig(
            source_id=source.source_id,
            source_version=source.version,
            expected_sha256=source_file.sha256,
            expected_bytes=source_file.bytes,
        ),
        inputs={"retained_source": retained_source},
        outputs=StageOutputs.model_validate(
            {
                "source": output(
                    path=f"{source.source_id}/{source_file.filename}",
                    loader=load_path,
                    data_role="training",
                )
            }
        ),
    )


def declare_form_post_source_file(
    source: PrimitiveSource,
    source_file: PrimitiveSourceFile,
) -> StageDraft:
    """Declare a byte-pinned provider form POST as one VIPER download."""
    if source_file.request.method != "POST" or source_file.request.url is None:
        raise ValueError(
            f"{source.source_id}/{source_file.file_id} is not a POST source"
        )
    url = str(source_file.request.url)
    parsed = urlsplit(url)
    if parsed.hostname is None or parsed.scheme not in {"http", "https"}:
        raise ValueError(f"source URL lacks an HTTP origin: {url}")
    scheme = "https" if parsed.scheme == "https" else "http"
    return download(
        stage_id=f"download_{source.source_id}_{source_file.file_id}",
        inputs={
            "source": HttpRequestSpec(
                url=source_file.request.url,
                headers=source_file.request.headers,
                version=source.version,
                expected_body_sha256=source_file.sha256,
                expected_body_bytes=source_file.bytes,
            )
        },
        outputs=StageOutputs.model_validate(
            {
                "source": output(
                    path=f"{source.source_id}/{source_file.filename}",
                    loader=load_path,
                    data_role="training",
                )
            }
        ),
        policy=HttpRetrievalPolicy(
            allowed_schemes=frozenset({scheme}),
            allowed_hosts=frozenset(
                {parsed.hostname, *source_file.request.redirect_hosts}
            ),
            allowed_ports=frozenset(
                {parsed.port or (443 if parsed.scheme == "https" else 80)}
            ),
            max_redirects=5,
            max_body_bytes=source_file.bytes,
            timeout_seconds=21_600,
        ),
        http=CustomHttpDraft(
            implementation=transfer_form_post,
            config=FormPostConfig(form=source_file.request.form),
        ),
    )


def declare_source_acquisition_experiment(
    source: PrimitiveSource,
    *,
    restored_inputs: Mapping[str, RunArtifactDraft] | None = None,
) -> ExperimentDraft:
    """Declare all raw files for one primitive source as independent stages."""
    restored_inputs = restored_inputs or {}
    stages: list[StageDraft] = []
    for source_file in source.files:
        if source_file.request.method == "GET":
            stages.append(declare_http_source_file(source, source_file))
        elif source_file.request.method == "restore":
            retained = restored_inputs.get(source_file.file_id)
            if retained is None:
                raise ValueError(
                    f"restore input missing for {source.source_id}/{source_file.file_id}"
                )
            stages.append(declare_restored_source_file(source, source_file, retained))
        elif source_file.request.method == "POST":
            stages.append(declare_form_post_source_file(source, source_file))
        else:
            raise ValueError(
                f"collection source requires a provider adapter: "
                f"{source.source_id}/{source_file.file_id}"
            )
    terminal = stages[-1]
    return experiment(
        experiment_id=f"prior_source_{source.source_id}",
        variants=(
            variant(
                "canonical",
                stages=tuple(stages),
                estimator=terminal.outputs["source"],
            ),
        ),
        replicates=(replicate(seed=0),),
    )


def declare_catalog_source_experiment(
    catalog_path: Path,
    source_id: str,
    *,
    restored_inputs: Mapping[str, RunArtifactDraft] | None = None,
) -> ExperimentDraft:
    """Load one reviewed source by identity and declare its acquisition run."""
    catalog = load_prior_source_catalog(catalog_path)
    matches = tuple(
        source for source in catalog.sources if source.source_id == source_id
    )
    if len(matches) != 1:
        raise ValueError(f"source catalog does not contain exactly one {source_id!r}")
    return declare_source_acquisition_experiment(
        matches[0],
        restored_inputs=restored_inputs,
    )
