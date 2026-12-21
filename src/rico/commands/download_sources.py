"""Fetch K562 and the model priors from their publishers through VIPER.

Release files keep their published checksums. Database queries and moving
releases get a new VIPER receipt for the bytes returned on this run. These
receipts do not change the inputs pinned for the historical experiments.

Reactome provides the transcript IDs for a subsequent Ensembl query. The
four AlphaGenome outputs require a separate prediction run.
"""

import argparse
import json
from pathlib import Path

from pydantic import HttpUrl
from viper import artifact, execution
from viper.artifact_values import Artifact
from viper.authoring import StageDraft, download, plan
from viper.http import CustomHttpDraft, HttpRequestSpec, HttpRetrievalPolicy
from viper.outputs import output
from viper.roles import DataRole
from viper.storage import workflow

from rico.commands.compute import execute_plan
from rico.config import FormPostConfig
from rico.http import transfer_form_post
from rico.plans.atlas_foundation import declare_atlas_download
from rico.plans.gene_panels import declare_gears_download
from rico.plans.priors.ensembl import ensembl_study
from rico.priors.sources import load_prior_source_catalog
from rico.priors.uniprot import load_uniprot_response_pins


def txpert_download() -> StageDraft:
    """Retrieve only K562_single_cell_line/splits/train_test_split.pkl.

    The central directory of this Zenodo release locates the ZIP local header
    at 678051103. Skip its 111 header, name and extra bytes to fetch the raw
    DEFLATE stream. Require a partial response and authenticate its contents.
    """
    return download(
        stage_id="download_txpert_split",
        inputs={
            "txpert_deflate": HttpRequestSpec(
                url=HttpUrl(
                    "https://zenodo.org/api/records/15420279/files/K562_single_cell_line.zip/content"
                ),
                version="zenodo:15420279:K562_single_cell_line/splits/train_test_split.pkl",
                headers={
                    "range": "bytes=678051214-678055770",
                    "accept-encoding": "identity",
                },
                expected_body_bytes=4557,
                expected_body_sha256="eb6cb0b8bde64d7abd39321967e45a460bf206782b5c5a5656afc90315f23e65",
            )
        },
        outputs={
            "txpert_deflate": output(
                relative_path="train_test_split.deflate", data_role=DataRole.TRAIN
            )
        },
        http="httpx",
        policy=HttpRetrievalPolicy(
            allowed_schemes=frozenset({"https"}),
            allowed_hosts=frozenset({"zenodo.org"}),
            allowed_ports=frozenset({443}),
            accepted_statuses=frozenset({206}),
            max_redirects=0,
            max_body_bytes=4557,
            timeout_seconds=90,
        ),
    )


def publisher_stages(root: Path) -> dict[str, StageDraft]:
    """Map each publisher file to one independently retryable VIPER stage."""
    priors = root / "configs/priors"
    inputs = root / "configs/inputs"
    stages = {
        "atlas": declare_atlas_download(),
        "gears": declare_gears_download(),
        "txpert": txpert_download(),
    }
    catalog = load_prior_source_catalog(priors / "source_catalog.json")
    for source in catalog.sources:
        for file in source.files:
            name = source.source_id
            if len(source.files) > 1:
                name += "_" + file.file_id
            request = file.request
            url = file.origin_url or request.url
            if url is None or request.method not in {"GET", "POST"}:
                raise ValueError(f"No publisher request for {name}")
            if request.credentials and not file.origin_url:
                raise ValueError(f"Missing public origin for {name}")
            # EBI publishes the same tab-separated records in a much smaller ZIP.
            if name == "intact":
                url = HttpUrl(str(url).removesuffix(".txt") + ".zip")
            # These releases have stable file identities. Other providers
            # revise the same URL as they curate interactions and gene names.
            pinned = source.source_id in {"biogrid", "corum", "string"}
            spec = HttpRequestSpec(
                url=url,
                headers=request.headers,
                version=source.version if pinned else "publisher-current",
                expected_body_bytes=file.bytes if pinned else None,
                expected_body_sha256=file.sha256 if pinned else None,
            )
            stages[name] = download(
                stage_id="download_" + name,
                inputs={"source": spec},
                outputs={
                    "source": output(
                        relative_path="intact-micluster.zip"
                        if name == "intact"
                        else file.filename,
                        data_role=DataRole.TRAIN,
                    )
                },
                http=CustomHttpDraft(
                    implementation=transfer_form_post,
                    config=FormPostConfig(form=request.form),
                )
                if request.method == "POST"
                else "aria2"
                if name in {"intact", "complex_portal"}
                else None,
            )

    # Use the original accession queries. A separate file for each chunk
    # preserves the association between the IDs requested and the rows returned.
    pins = load_uniprot_response_pins(priors / "uniprot_feature_sources.json")
    stages["uniprot"] = download(
        stage_id="download_uniprot",
        inputs={
            p.request_id: HttpRequestSpec(url=p.url, version="uniprot-current")
            for p in pins.chunks
        },
        outputs={
            p.request_id: output(
                relative_path=p.request_id + ".tsv", data_role=DataRole.TRAIN
            )
            for p in pins.chunks
        },
    )
    for name in ("depmap", "genept"):
        request_file = inputs / f"{name}_source.json"
        stages[name] = release(
            name, HttpRequestSpec.model_validate_json(request_file.read_bytes())
        )
    for manifest, names in (
        ("process_sources", ("reactome", "mitocarta")),
        ("regulatory_evidence_sources", ("abc", "ccre")),
    ):
        records = json.loads((inputs / f"{manifest}.json").read_bytes())
        for name in names:
            stages[name] = release(name, HttpRequestSpec.model_validate(records[name]))
    return stages


def release(name: str, request: HttpRequestSpec) -> StageDraft:
    """Require the exact release bytes for the six independently published MIL files."""
    if (
        request.credentials
        or not request.expected_body_sha256
        or not request.expected_body_bytes
    ):
        raise ValueError(f"Expected a public, pinned release for {name}")
    return download(
        stage_id="download_" + name,
        inputs={"source": request},
        outputs={"source": output(relative_path=name, data_role=DataRole.TRAIN)},
    )


def lookup_transcripts(root: Path, reactome: Artifact) -> Path:
    """Use only the human transcript IDs in this specific BioPAX release."""
    study = ensembl_study(reactome)
    return execute_plan(root, plan(experiment=study, framework="numpy")).path


def main() -> None:
    """Fetch all public inputs or retry the named sources without rerunning their peers."""
    root = Path.cwd()
    stages = publisher_stages(root)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="*", help=", ".join(stages))
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument(
        "--reactome-run",
        help="Look up transcript parents from an existing VIPER Reactome run.",
    )
    args = parser.parse_args()
    if args.reactome_run:
        if args.sources:
            parser.error("--reactome-run takes no source names")
        with workflow(root):
            print(lookup_transcripts(root, artifact(args.reactome_run, "source")))
        return
    names = list(dict.fromkeys(args.sources or stages))
    unknown = set(names) - stages.keys()
    if unknown:
        parser.error(f"Unknown sources {sorted(unknown)}")
    with workflow(root):
        plans = [
            plan(
                stage=stages[name],
                output=next(iter(stages[name].outputs)),
                framework="numpy",
            )
            for name in names
        ]
        batch = execution.run_many(
            plans, root=root, max_concurrency=args.jobs, stop_on_failure=False
        )
    for name, run in zip(names, batch.runs, strict=True):
        print(
            name, run.status, run.run_id, run.result.path if run.result else run.failure
        )
        if name == "reactome" and run.result is not None:
            with workflow(root):
                print(lookup_transcripts(root, run.result.outputs["source"]))
    if any(run.result is None for run in batch.runs):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
