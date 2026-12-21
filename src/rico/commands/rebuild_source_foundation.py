"""Rebuild the shared model axes from original biological source downloads."""

from __future__ import annotations

import argparse
from pathlib import Path

from viper import execution
from viper.artifact_values import ArtifactPointer, StageArtifactRef
from viper.artifacts import artifact, artifact_reference
from viper.authoring import plan
from viper.roles import DataRole

from rico.plans.atlas_foundation import K562_GWPS_REQUEST
from rico.plans.model_inputs import write_references
from rico.plans.source_foundation import declare_source_foundation_experiment
from rico.repository import git_source_environment, read_git_source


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
    source = read_git_source(root)
    pointer = None
    atlas = None
    if raw_atlas is not None:
        pointer = ArtifactPointer.model_validate_json((root / raw_atlas).read_bytes())
        atlas = artifact(pointer, root=root)
        if atlas.data_role != DataRole.TRAIN or atlas.name != "raw_atlas":
            raise ValueError("Expected the raw K562 training atlas")
        # Verification of the producing run establishes which file it wrote.
        # Check that this specific file is the K562 release used by the panel.
        saved = artifact_reference(
            pointer.run,
            pointer.artifact,
            root=root,
            benchmark_result=pointer.benchmark_result,
        )
        if (saved.sha256, saved.bytes) != (
            K562_GWPS_REQUEST.expected_body_sha256,
            K562_GWPS_REQUEST.expected_body_bytes,
        ):
            raise ValueError("Saved atlas differs from K562 Figshare file 35773219")
    study = declare_source_foundation_experiment(
        experiment_id,
        source_catalog=root / source_catalog,
        uniprot_pins=root / uniprot_pins,
        raw_atlas=atlas,
    )
    with git_source_environment(source):
        result = execution.run(
            plan(experiment=study, source=source, compute="cpu"), root=root
        )
    if result.status != "succeeded":
        raise RuntimeError(f"K562 source preparation failed: {result.path}")
    outputs = {
        f"{stage_id}/{name}": ArtifactPointer(
            run=result.reference,
            artifact=StageArtifactRef(stage_id=stage_id, artifact_name=name),
        )
        for stage_id, producer in study.variants["canonical"].stages.items()
        for name in producer.spec.outputs
    }
    # A reused atlas still belongs to the original run. Downstream stages
    # need that pointer alongside the new QC record and gene panels.
    if pointer is not None:
        outputs["download_k562_gwps/raw_atlas"] = pointer
    destination = result.path.parent / "source_inputs.json"
    write_references(destination, outputs)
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
