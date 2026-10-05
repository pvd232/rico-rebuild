"""Reconstruct MIL's curated regulatory graph from original downloaded sources."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from viper import execution
from viper.artifacts import StageArtifactRef
from viper.authoring import experiment, plan, replicate, run_artifact, stage, variant
from viper.benchmark import RunArtifactDraft
from viper.outputs import StageOutputs

from rico.commands.prior_source import build_environment
from rico.plans.mil import artifact
from rico.repository import git_source_environment
from rico.stages.priors.curated_regulation import curated_regulation


def execute(root: Path, source_inputs: Path) -> Path:
    """Reuse original download records and retain both regulatory edge sets."""
    root = root.resolve()
    payload = json.loads((root / source_inputs).read_bytes())
    if set(payload) != {"dorothea", "collectri"}:
        raise ValueError("MIL regulation requires original DoRothEA and CollecTRI")
    inputs = {
        name: RunArtifactDraft.model_validate(value) for name, value in payload.items()
    }
    compilation = stage(
        curated_regulation,
        stage_id="build_mil_curated_regulation",
        inputs=inputs,
        outputs=StageOutputs(
            unsigned_edges=artifact("priors/unsigned_edges.json", "training"),
            signed_edges=artifact("priors/signed_edges.json", "training"),
        ),
        input_roots="download",
        reuse="verified",
    )
    study = experiment(
        experiment_id="model_mil_regulation_source_rebuild",
        variants=(
            variant(
                "canonical",
                stages=(compilation,),
                estimator=compilation.outputs["signed_edges"],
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
        raise RuntimeError(f"MIL regulatory reconstruction failed: {result.path}")
    references = {
        name: run_artifact(
            result.reference,
            StageArtifactRef(
                stage_id="build_mil_curated_regulation", artifact_name=name
            ),
            path=f"inputs/mil/{name}.json",
            data_role="training",
        ).model_dump(mode="json")
        for name in ("unsigned_edges", "signed_edges")
    }
    destination = result.path.parent / "source_inputs.json"
    destination.write_text(json.dumps(references, indent=2) + "\n")
    return destination


def main() -> None:
    """Read download references and print the completed regulatory source references."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--source-inputs",
        type=Path,
        default=Path("configs/inputs/mil_regulation_source_artifacts.json"),
    )
    args = parser.parse_args()
    print(execute(args.root, args.source_inputs))


if __name__ == "__main__":
    main()
