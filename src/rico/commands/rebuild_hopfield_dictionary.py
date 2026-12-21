"""Fit and retain the Hopfield dictionary before assembling model inputs."""

from __future__ import annotations

import argparse
from pathlib import Path

from viper import execution
from viper.authoring import plan, stage
from viper.runtime import CUDAComputeSpec

from rico.config import ResponseProgramBankConfig
from rico.plans.mil import artifact
from rico.plans.model_inputs import resolve_inputs, write_references
from rico.repository import git_source_environment, read_git_source
from rico.stages.hopfield.sources import response_dictionary


def execute(
    root: Path,
    source_inputs: Path,
    *,
    config: ResponseProgramBankConfig = ResponseProgramBankConfig(
        refit_scope="fit_only"
    ),
) -> Path:
    """Fit signed programs on FIT perturbation means and record their dictionary."""
    root = root.resolve()
    inputs = resolve_inputs(
        root / source_inputs, root=root, expected={"population_responses", "partitions"}
    )
    dictionary = stage(
        response_dictionary,
        stage_id="fit_hopfield_dictionary",
        config=config,
        inputs=inputs,
        outputs={"dictionary": artifact("responses/dictionary.pt", "validation")},
        input_roots="download",
        reuse="verified",
    )
    source = read_git_source(root)
    with git_source_environment(source):
        result = execution.run(
            plan(
                stage=dictionary,
                source=source,
                compute=CUDAComputeSpec(model="NVIDIA L4", count=1),
            ),
            root=root,
        )
    if result.status != "succeeded":
        raise RuntimeError(f"Dictionary reconstruction failed at {result.path}")
    destination = result.path.parent / "source_inputs.json"
    write_references(destination, {"dictionary": result.outputs["dictionary"].pointer})
    return destination


def main() -> None:
    """Read source references and print the independently retained dictionary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--source-inputs", type=Path, required=True)
    args = parser.parse_args()
    print(execute(args.root, args.source_inputs))


if __name__ == "__main__":
    main()
