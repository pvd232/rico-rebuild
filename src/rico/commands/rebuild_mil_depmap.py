"""Download the original DepMap gene effects and reconstruct the MIL coessentiality prior."""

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

from rico.commands.prior_source import build_environment
from rico.plans.mil import artifact
from rico.repository import git_source_environment
from rico.stages.priors.depmap import depmap_relation


def execute(root: Path, source_inputs: Path) -> Path:
    """Persist the publisher's CSV and the reconstructed relation separately."""
    root = root.resolve()
    payload = json.loads((root / source_inputs).read_bytes())
    if set(payload) != {"catalog"}:
        raise ValueError("DepMap reconstruction requires the gene catalog")
    inputs = {
        name: RunArtifactDraft.model_validate(value) for name, value in payload.items()
    }
    request = HttpRequestSpec.model_validate_json(
        (root / "configs/inputs/depmap_source.json").read_bytes()
    )
    acquisition = download(
        stage_id="download_depmap_gene_effects",
        inputs={"source": request},
        outputs=StageOutputs(
            source=artifact("source/CRISPRGeneEffect.csv", "training")
        ),
        policy=HttpRetrievalPolicy(
            allowed_schemes=frozenset({"https"}),
            allowed_hosts=frozenset(
                {"ndownloader.figshare.com", "s3-eu-west-1.amazonaws.com"}
            ),
            allowed_ports=frozenset({443}),
            max_redirects=5,
            max_body_bytes=request.expected_body_bytes,
            timeout_seconds=1800,
        ),
    )
    projection = stage(
        depmap_relation,
        stage_id="build_mil_depmap_relation",
        inputs={**inputs, "source": acquisition.outputs["source"]},
        outputs=StageOutputs(
            relation=artifact("priors/depmap_relation.npz", "training"),
            metadata=artifact("priors/depmap_metadata.json", "training"),
        ),
        input_roots="download",
        reuse="verified",
    )
    study = experiment(
        experiment_id="model_mil_depmap_source_rebuild",
        variants=(
            variant(
                "canonical",
                stages=(acquisition, projection),
                estimator=projection.outputs["relation"],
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
        raise RuntimeError(f"DepMap reconstruction failed: {result.path}")
    reference = run_artifact(
        result.reference,
        StageArtifactRef(
            stage_id="build_mil_depmap_relation", artifact_name="relation"
        ),
        path="inputs/mil/depmap_relation.npz",
        data_role="training",
    )
    destination = result.path.parent / "source_inputs.json"
    destination.write_text(
        json.dumps({"depmap": reference.model_dump(mode="json")}, indent=2) + "\n"
    )
    return destination


def main() -> None:
    """Read source references and print the completed DepMap input reference."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--source-inputs", type=Path, required=True)
    args = parser.parse_args()
    print(execute(args.root, args.source_inputs))


if __name__ == "__main__":
    main()
