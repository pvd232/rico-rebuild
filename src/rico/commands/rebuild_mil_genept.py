"""Download the original GenePT embeddings and reconstruct the MIL text prior."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from viper import execution
from viper.artifacts import StageArtifactRef
from viper.authoring import (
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
from viper.runtime import CUDAComputeSpec

from rico.commands.prior_source import build_environment
from rico.plans.mil import artifact
from rico.repository import git_source_environment
from rico.stages.priors.genept import genept_identity


def execute(root: Path, source_inputs: Path) -> Path:
    """Persist the publisher's archive and the FIT-fitted projection separately."""
    root = root.resolve()
    payload = json.loads((root / source_inputs).read_bytes())
    if set(payload) != {"catalog", "partitions"}:
        raise ValueError("GenePT reconstruction requires catalog and partitions")
    inputs = {
        name: RunArtifactDraft.model_validate(value) for name, value in payload.items()
    }
    request = HttpRequestSpec.model_validate_json(
        (root / "configs/inputs/genept_source.json").read_bytes()
    )
    acquisition = download(
        stage_id="download_genept_embeddings",
        inputs={"source": request},
        outputs=StageOutputs(source=artifact("source/data_embedding.zip", "training")),
        policy=HttpRetrievalPolicy(
            allowed_schemes=frozenset({"https"}),
            allowed_hosts=frozenset({"zenodo.org"}),
            allowed_ports=frozenset({443}),
            max_redirects=5,
            max_body_bytes=request.expected_body_bytes,
            timeout_seconds=1800,
        ),
    )
    projection = stage(
        genept_identity,
        stage_id="fit_mil_genept_identity",
        inputs={**inputs, "source": acquisition.outputs["source"]},
        outputs=StageOutputs(identity=artifact("priors/genept64.pt", "training")),
        input_roots="download",
        reuse="verified",
    )
    study = experiment(
        experiment_id="model_mil_genept_source_rebuild",
        variants=(
            variant(
                "canonical",
                stages=(acquisition, projection),
                estimator=projection.outputs["identity"],
            ),
        ),
        replicates=(replicate(seed=123561),),
    )
    source, environment = build_environment(root)
    environment = environment.model_copy(
        update={"compute": CUDAComputeSpec(model="NVIDIA L4", count=1)}
    )
    with git_source_environment(source):
        result = execution.run(
            plan(experiment=study, source=source, env=environment), repository_root=root
        )
    if result.status != "succeeded":
        raise RuntimeError(f"GenePT reconstruction failed: {result.path}")
    reference = run_artifact(
        result.reference,
        StageArtifactRef(stage_id="fit_mil_genept_identity", artifact_name="identity"),
        path="inputs/mil/genept64.pt",
        data_role="training",
    )
    destination = result.path.parent / "source_inputs.json"
    destination.write_text(
        json.dumps({"genept64": reference.model_dump(mode="json")}, indent=2) + "\n"
    )
    return destination


def main() -> None:
    """Read source references and print the completed GenePT input reference."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--source-inputs", type=Path, required=True)
    args = parser.parse_args()
    print(execute(args.root, args.source_inputs))


if __name__ == "__main__":
    main()
