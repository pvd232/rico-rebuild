"""Look up the genes that encode the human transcripts named by Reactome."""

import json
from zipfile import ZipFile

import httpx
from pydantic import Field, HttpUrl
from viper.artifact_values import Artifact
from viper.authoring import (
    ExperimentDraft,
    download,
    experiment,
    replicate,
    stage,
    variant,
)
from viper.config import BuildConfig, HttpConfig
from viper.http import (
    CustomHttpDraft,
    HttpContext,
    HttpRequestSpec,
    HttpResult,
    ObservedHttpResponse,
    http,
)
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, build

from rico.files import write_json_atomic
from tools.build_process_activity_graph import parse_biopax


class TranscriptLookup(HttpConfig):
    """Ensembl accepts up to 1,000 stable identifiers per lookup request."""

    ids: tuple[str, ...] = Field(min_length=1, max_length=1000)


def transcript_ids(reactome: Artifact) -> tuple[str, ...]:
    """Read transcript cross-references from human BioPAX records, excluding proteins."""
    with (
        reactome.open() as stream,
        ZipFile(stream) as archive,
        archive.open("Homo_sapiens.owl") as human,
    ):
        records = parse_biopax(human)
    ids = set()
    for record in records.values():
        if record["type"] not in {"UnificationXref", "RelationshipXref"}:
            continue
        values = record["values"]
        if any(db.upper() == "ENSEMBL" for db in values.get("db", ())):
            ids.update(key for key in values.get("id", ()) if key.startswith("ENST"))
    return tuple(sorted(ids))


@http(id="ensembl_lookup", config=TranscriptLookup)
def lookup(context: HttpContext[TranscriptLookup]) -> HttpResult:
    """Keep the raw JSON response, including null records for retired identifiers."""
    response = httpx.post(
        str(context.request.url),
        json={"ids": context.config.ids},
        headers={"Accept": "application/json"},
        timeout=60,
    )
    response.raise_for_status()
    if set(response.json()) != set(context.config.ids):
        raise ValueError("Ensembl did not return the requested transcript keys")
    context.destination.parent.mkdir(parents=True, exist_ok=True)
    context.destination.write_bytes(response.content)
    return HttpResult(
        body=context.destination,
        response=ObservedHttpResponse(
            response_url=context.request.url,
            status=response.status_code,
            response_headers={"content-type": response.headers["content-type"]},
        ),
    )


class TranscriptSource(BuildConfig):
    """Keep the versioned identifiers as they appeared in the Reactome release."""

    original_ids: tuple[str, ...]


@build(config=TranscriptSource)
def transcript_parents(context: StageContext[TranscriptSource]) -> None:
    """Retain returned versions and gene parents for the MIL process features."""
    records = json.loads(context.input_file("lookup").read_bytes())
    if set(records) != {key.split(".", 1)[0] for key in context.config.original_ids}:
        raise ValueError("Transcript keys differ from the Reactome request")
    write_json_atomic(
        context.outputs["transcripts"],
        {
            "records": records,
            "source_transcript_ids": context.config.original_ids,
            "release_info": json.loads(context.input_file("release").read_bytes()),
        },
    )


def ensembl_study(reactome: Artifact) -> ExperimentDraft:
    """Link the request to the exact Reactome release and both Ensembl responses."""
    original = transcript_ids(reactome)
    stable = tuple(sorted({key.split(".", 1)[0] for key in original}))
    responses = download(
        stage_id="download_ensembl_parents",
        inputs={
            "lookup": HttpRequestSpec(
                url=HttpUrl("https://rest.ensembl.org/lookup/id"), version="current"
            )
        },
        outputs={
            "lookup": output(relative_path="lookup.json", data_role=DataRole.TRAIN)
        },
        http=CustomHttpDraft(
            implementation=lookup, config=TranscriptLookup(ids=stable)
        ),
    )
    release = download(
        stage_id="download_ensembl_release",
        inputs={
            "release": HttpRequestSpec(
                url=HttpUrl(
                    "https://rest.ensembl.org/info/data?content-type=application/json"
                ),
                version="current",
            )
        },
        outputs={
            "release": output(relative_path="release.json", data_role=DataRole.TRAIN)
        },
    )
    table = stage(
        transcript_parents,
        stage_id="build_transcript_parents",
        config=TranscriptSource(original_ids=original),
        inputs={
            "reactome": reactome,
            "lookup": responses.outputs["lookup"],
            "release": release.outputs["release"],
        },
        outputs={
            "transcripts": output(
                relative_path="ensembl_transcript_parents.json",
                data_role=DataRole.TRAIN,
            )
        },
        input_roots="download",
    )
    return experiment(
        experiment_id="reactome_transcripts",
        variants=(
            variant(
                "canonical",
                stages=(responses, release, table),
                estimator=table.outputs["transcripts"],
            ),
        ),
        replicates=(replicate(seed=0),),
    )
