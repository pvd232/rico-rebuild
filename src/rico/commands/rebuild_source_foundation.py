"""Rebuild the shared model axes from original biological source downloads."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from viper import execution
from viper.artifacts import StageArtifactRef
from viper.authoring import plan, run_artifact
from viper.benchmark import RunArtifactDraft

from rico.commands.prior_source import build_environment
from rico.plans.source_foundation import declare_source_foundation_experiment
from rico.repository import git_source_environment


def execute(
    root: Path,
    experiment_id: str,
    *,
    source_catalog: Path,
    uniprot_pins: Path,
    raw_atlas: Path | None = None,
) -> Path:
    """Execute source preparation and publish references to its completed outputs."""
    root = root.resolve()
    source, environment = build_environment(root)
    study = declare_source_foundation_experiment(
        experiment_id,
        source_catalog=root / source_catalog,
        uniprot_pins=root / uniprot_pins,
        raw_atlas=(
            RunArtifactDraft.model_validate_json((root / raw_atlas).read_bytes())
            if raw_atlas is not None
            else None
        ),
    )
    with git_source_environment(source):
        result = execution.run(
            plan(experiment=study, source=source, env=environment),
            repository_root=root,
        )
    if result.status != "succeeded":
        failure = result.latest_attempt.failure
        detail = failure.message if failure is not None else result.status
        raise RuntimeError(
            f"Original-source foundation failed: {detail}; {result.path}"
        )
    outputs = {}
    for stage_id, stage in study.variants["canonical"].stages.items():
        for name, specification in stage.spec.outputs.items():
            outputs[f"{stage_id}/{name}"] = run_artifact(
                result.reference,
                StageArtifactRef(stage_id=stage_id, artifact_name=name),
                path=f"inputs/source_foundation/{stage_id}/{specification.path}",
                data_role=specification.data_role,
            ).model_dump(mode="json")
    destination = result.path.parent / "source_inputs.json"
    destination.write_text(json.dumps(outputs, indent=2) + "\n")
    return destination


def main() -> None:
    """Build the shared biological foundation independently of model training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--experiment-id", default="model_source_foundation")
    parser.add_argument(
        "--raw-atlas",
        type=Path,
        help="Native artifact reference to an existing original atlas download.",
    )
    parser.add_argument(
        "--source-catalog",
        type=Path,
        default=Path("configs/priors/source_catalog.json"),
    )
    parser.add_argument(
        "--uniprot-pins",
        type=Path,
        default=Path("configs/priors/uniprot_feature_sources.json"),
    )
    args = parser.parse_args()
    print(
        execute(
            args.root,
            args.experiment_id,
            source_catalog=args.source_catalog,
            uniprot_pins=args.uniprot_pins,
            raw_atlas=args.raw_atlas,
        )
    )


if __name__ == "__main__":
    main()
