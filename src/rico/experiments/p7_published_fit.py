"""Run the current learned-G grouped model on exact published FIT membership."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

from viper import api, execution
from viper.artifact_values import Artifact
from viper.artifacts import artifact_reference
from viper.authoring import input, plan, stage
from viper.outputs import output
from viper.roles import DataRole

from rico.commands.compute import GPU
from rico.commands.p7_process import preflight, run_arm
from rico.experiments.p7_process_ablation import arm_config
from rico.stages.mil.published_fit import (
    ATLAS_SHA,
    CELL_RESIDUAL_SHA,
    PARENT_BANK,
    PARENT_MANIFEST,
    PARTITION_SHA,
    POPULATION_SHA,
    PublishedFitConfig,
    prepare_published_fit,
    read_partition,
)

PARTITIONS = Path("configs/inputs/txpert_partition.json")
INTENT = Path("experiments/p7_process_ablation/intent/grouped.json")
SOURCES = {
    "population_responses": ("population_responses.npz", POPULATION_SHA),
    "cell_residuals": ("mil_cells.npy", CELL_RESIDUAL_SHA),
    "residual_atlas": ("residual_atlas.h5ad", ATLAS_SHA),
}
PREPARED = ("response_data", "dependency", "cell_pool", "tune_truth", "manifest")


def check_restricted_manifest(manifest: Mapping[str, Any]) -> None:
    """A full augmented bank is never accepted as the published experiment."""
    scope = manifest["scope"]
    source = manifest["source_sha256"]
    if (
        (
            scope.get("fit"),
            scope.get("tune"),
            scope.get("scored_hold"),
            scope.get("context_only"),
            scope.get("hold"),
        )
        != (733, 82, 272, 970, 1242)
        or scope.get("published_fit_membership_sha256") != PARTITION_SHA
        or scope["hold_outcomes_in_training_inputs"] is not False
        or source.get("partitions") != PARTITION_SHA
        or source.get("parent_manifest") != PARENT_MANIFEST
        or source.get("parent_response_data") != PARENT_BANK
        or source.get("population_responses") != POPULATION_SHA
        or source.get("residual_atlas") != ATLAS_SHA
        or source.get("cell_residuals") != CELL_RESIDUAL_SHA
        or manifest["files"]["response_data"]["sha256"] == PARENT_BANK
    ):
        raise ValueError("Prepared bank does not satisfy the published FIT intent")


def source_preflight(root: Path, model_inputs: Path) -> dict[str, Artifact]:
    """Use the reviewed unchanged grouped configuration and parent input identities."""
    read_partition((root / PARTITIONS).read_bytes())
    bindings, config = preflight(root, "grouped", model_inputs, INTENT)
    if config != arm_config("grouped"):
        raise ValueError("Grouped configuration differs")
    return bindings


def run_published(root: Path, model_inputs: Path, source_dir: Path) -> Path:
    bindings = source_preflight(root, model_inputs)
    if source_dir.is_absolute():
        raise ValueError("Use repository-relative hydrated input paths")
    declared = stage(
        prepare_published_fit,
        stage_id="prepare_published_fit",
        config=PublishedFitConfig(cell_residual_sha256=CELL_RESIDUAL_SHA),
        inputs={
            **{k: bindings[k] for k in ("response_data", "manifest", "tune_truth")},
            **{
                k: input(
                    k, path=(source_dir / name).as_posix(), data_role=DataRole.TUNE
                )
                for k, (name, _) in SOURCES.items()
            },
            "partitions": input(
                "partitions", path=PARTITIONS.as_posix(), data_role=DataRole.TRAIN
            ),
        },
        outputs={
            k: output(
                relative_path=k
                + (
                    ".json"
                    if k == "manifest"
                    else ".npz"
                    if k == "tune_truth"
                    else ".pt"
                ),
                data_role=DataRole.TUNE,
            )
            for k in PREPARED
        },
        file_access="declared",
        reuse="never",
    )
    result = execution.run(
        plan(
            stage=declared,
            output="response_data",
            framework="torch",
            compute=GPU,
            seed=123465,
        ),
        root=root,
    )
    if result.status != "succeeded" or api.verify_run(run=result.path).status != "ok":
        raise RuntimeError("Published FIT preparation did not verify")
    print("PUBLISHED_FIT_BANK", result.path, flush=True)
    inputs = {k: result.outputs[k] for k in PREPARED}
    manifest = json.loads(inputs["manifest"].read_bytes())
    check_restricted_manifest(manifest)
    for name in PREPARED[:-1]:
        p = inputs[name].pointer
        if (
            artifact_reference(p.run, p.artifact, root=root).sha256
            != manifest["files"][name]["sha256"]
        ):
            raise ValueError(
                "Prepared output differs from restricted manifest: " + name
            )
    inputs.update({k: bindings[k] for k in ("annotations", "string_availability")})
    return run_arm(
        root,
        "grouped",
        inputs,
        arm_config("grouped"),
        experiment_id="p7_learned_g_published_fit",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--model-inputs", type=Path, required=True)
    parser.add_argument(
        "--source-dir", type=Path, default=Path("inputs/recovered/p7_published_source")
    )
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.preflight:
        source_preflight(root, args.model_inputs)
        print(
            "Published FIT source plan verified: 733/82/272, 970 prior-only context",
            flush=True,
        )
    else:
        print(run_published(root, args.model_inputs, args.source_dir), flush=True)


if __name__ == "__main__":
    main()
