"""Fit one Family64 model and supply its predictions to both RICO models."""

import argparse
from pathlib import Path
from typing import Literal

from viper import execution
from viper.authoring import experiment, plan, replicate, variant
from viper.roles import DataRole
from viper.runtime import CUDAComputeSpec

from rico.domain.mil.serialization import file_sha256
from rico.plans.hopfield_sources import HOPFIELD_SOURCES
from rico.plans.mil_sources import SOURCE_FILES
from rico.plans.model_inputs import resolve_inputs, write_references
from rico.plans.priors.family import (
    FAMILY_INPUTS,
    declare_annotation_family,
    declare_family_fit,
)
from rico.priors.supervised_family import BASE_RIDGE
from rico.repository import git_source_environment, read_git_source


def execute(root: Path, source_inputs: Path, *, penalty: float = BASE_RIDGE) -> Path:
    """Fit Family64 when the atlas pipeline already supplied the annotation matrix.

    The atlas pipeline needs the fitted file before it can assemble the
    control and response datasets. Return a single family pointer for it.
    """
    root = root.resolve()
    inputs = resolve_inputs(root / source_inputs, root=root, expected=FAMILY_INPUTS)
    family = declare_family_fit(inputs, device="cuda", penalty=penalty)
    source = read_git_source(root)
    with git_source_environment(source):
        result = execution.run(
            plan(
                stage=family,
                source=source,
                compute=CUDAComputeSpec(model="NVIDIA L4", count=1),
            ),
            root=root,
        )
    if result.status != "succeeded":
        raise RuntimeError(f"Family64 fit failed at {result.path}")
    path = result.path.parent / "source_inputs.json"
    write_references(path, {"family": result.outputs["family"].pointer})
    return path


def refit_shared_family(
    root: Path,
    annotations: Path,
    source_inputs: Path,
    *,
    device: Literal["cpu", "cuda"],
    penalty: float = BASE_RIDGE,
) -> Path:
    """Replace only the shared Family64 reference in two new source lists.

    The recovered MIL inputs include the six files used by Hopfield. Both
    lists retain the original response dictionary and control predictions.
    The independent benchmark references stay outside these files.
    """
    root = root.resolve()
    sources = resolve_inputs(
        root / source_inputs, root=root, expected=set(SOURCE_FILES)
    )
    priors = resolve_inputs(root / annotations, root=root)
    if any(a.data_role != DataRole.TRAIN for a in priors.values()):
        raise ValueError("The annotation inputs must all be training sources")
    if file_sha256(priors["catalog"]) != file_sha256(sources["catalog"]):
        raise ValueError("The annotation and model gene catalogs differ")
    matrix, family = declare_annotation_family(
        priors, sources, device=device, penalty=penalty
    )
    study = experiment(
        # CPU and CUDA fit configurations need distinct immutable declarations.
        experiment_id=f"shared_family64_full_annotations_{device}"
        + (
            ""
            if penalty == BASE_RIDGE
            else "_ridge_"
            + str(float(penalty)).replace(".", "_").replace("+", "p").replace("-", "m")
        ),
        variants=(
            variant(
                "canonical", stages=(matrix, family), estimator=family.outputs["family"]
            ),
        ),
        replicates=(replicate(seed=0),),
    )
    source = read_git_source(root)
    with git_source_environment(source):
        result = execution.run(
            plan(
                experiment=study,
                source=source,
                compute="cpu"
                if device == "cpu"
                else CUDAComputeSpec(model="NVIDIA L4", count=1),
            ),
            root=root,
        )
    if result.status != "succeeded":
        raise RuntimeError(f"Family64 fit failed at {result.path}")
    sources["family"] = result.outputs["family"]
    directory = result.path.parent
    for model, names in (("hopfield", HOPFIELD_SOURCES), ("mil", sorted(SOURCE_FILES))):
        write_references(
            directory / f"{model}_sources.json",
            {name: sources[name].pointer for name in names},
        )
    return directory


def main() -> None:
    """Print the directory containing hopfield_sources.json and mil_sources.json."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--annotations",
        type=Path,
        required=True,
        help="Pointers from recover_model_sources annotations",
    )
    parser.add_argument(
        "--source-inputs",
        type=Path,
        required=True,
        help="Pointers from recover_model_sources mil",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--penalty", type=float, default=BASE_RIDGE)
    args = parser.parse_args()
    print(
        refit_shared_family(
            Path.cwd(),
            args.annotations,
            args.source_inputs,
            device=args.device,
            penalty=args.penalty,
        )
    )


if __name__ == "__main__":
    main()
