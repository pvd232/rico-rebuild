"""Download original process sources and reconstruct MIL's direct process exposures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.parse import urlsplit

from viper import execution
from viper.artifacts import StageArtifactRef
from viper.authoring import (
    StageInputDraft,
    download,
    experiment,
    plan,
    replicate,
    run_artifact,
    stage,
    variant,
)
from viper.benchmark import RunArtifactDraft
from viper.http import HttpRequestSpec, HttpRetrievalPolicy
from viper.outputs import StageOutputs

from rico.commands.prior_source import build_environment
from rico.plans.mil import artifact
from rico.repository import git_source_environment
from rico.stages.priors.process_exposures import process_exposures


def execute(root: Path, source_inputs: Path) -> Path:
    """Keep each raw download and the resulting process exposures under its producing stage."""
    root = root.resolve()
    payload = json.loads((root / source_inputs).read_bytes())
    if set(payload) != {"catalog", "partitions", "hgnc", "corum"}:
        raise ValueError(
            "MIL process reconstruction requires catalog, partitions, HGNC and CORUM"
        )
    inputs: dict[str, StageInputDraft] = {
        name: RunArtifactDraft.model_validate(value) for name, value in payload.items()
    }
    sources = json.loads((root / "configs/inputs/process_sources.json").read_bytes())
    if set(sources) != {"reactome", "mitocarta", "transcripts"}:
        raise ValueError("MIL process source names differ")
    acquisitions = []
    for name, value in sources.items():
        request = HttpRequestSpec.model_validate(value)
        hostname = urlsplit(str(request.url)).hostname
        if hostname is None:
            raise ValueError("Process source URL has no host")
        acquisition = download(
            stage_id=f"download_process_{name}",
            inputs={"source": request},
            outputs=StageOutputs(source=artifact(f"sources/{name}", "training")),
            policy=HttpRetrievalPolicy(
                allowed_schemes=frozenset({"https"}),
                allowed_hosts=frozenset({hostname}),
                allowed_ports=frozenset({443}),
                max_redirects=0,
                max_body_bytes=request.expected_body_bytes,
                timeout_seconds=1800,
            ),
        )
        acquisitions.append(acquisition)
        inputs[name] = acquisition.outputs["source"]
    compilation = stage(
        process_exposures,
        stage_id="build_mil_process_exposures",
        inputs=inputs,
        outputs=StageOutputs(
            graph=artifact("priors/process_exposures.npz", "training"),
            metadata=artifact("priors/process_exposures.json", "training"),
        ),
        input_roots="download",
        reuse="verified",
    )
    study = experiment(
        experiment_id="model_mil_process_source_rebuild",
        variants=(
            variant(
                "canonical",
                stages=(*acquisitions, compilation),
                estimator=compilation.outputs["graph"],
            ),
        ),
        replicates=(replicate(seed=0),),
    )
    source, environment = build_environment(root)
    with git_source_environment(source):
        result = execution.run(
            plan(experiment=study, source=source, env=environment), repository_root=root
        )
    if result.status != "succeeded":
        failure = result.latest_attempt.failure
        detail = failure.message if failure is not None else result.status
        raise RuntimeError(
            f"MIL process reconstruction failed: {detail}; {result.path}"
        )
    reference = run_artifact(
        result.reference,
        StageArtifactRef(stage_id="build_mil_process_exposures", artifact_name="graph"),
        path="inputs/mil/process_exposures.npz",
        data_role="training",
    )
    destination = result.path.parent / "source_inputs.json"
    destination.write_text(
        json.dumps({"process_exposures": reference.model_dump(mode="json")}, indent=2)
        + "\n"
    )
    return destination


def main() -> None:
    """Read native source references and print the completed process artifact reference."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--source-inputs", type=Path, required=True)
    args = parser.parse_args()
    print(execute(args.root, args.source_inputs))


if __name__ == "__main__":
    main()
