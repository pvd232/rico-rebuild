"""Run the paired Direct MIL retrieval-loss reconstruction through VIPER.

The command binds exact v1952/v1953 files copied under
inputs/direct_mil_legacy, declares both training-loss variants, and executes
them on the selected device.

Example:
PYTHONPATH=src python -m rico.commands.run_direct_mil_unified --root /home/machina/rico-direct-mil-unified --device cuda
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Literal

from viper import execution
from viper.authoring import input as viper_input
from viper.authoring import plan
from viper.references import GitFileRef
from viper.repository import read_source
from viper.runtime import (
    CPUComputeSpec,
    CUDAComputeSpec,
    LocalEnvSpec,
    observe_python_env,
)

from rico.experiments.direct_mil import (
    DirectMILSourceArtifacts,
    declare_direct_mil_experiment,
)

INPUT_ROOT = Path("inputs/direct_mil_legacy")


def execute(root: Path, *, device: Literal["cpu", "cuda"]) -> None:
    """Execute the paired Direct MIL experiment through VIPER."""
    source = read_source(root)
    compute = (
        CUDAComputeSpec(model="NVIDIA L4", count=1)
        if device == "cuda"
        else CPUComputeSpec()
    )
    environment = LocalEnvSpec(
        compute=compute,
        lockfile=GitFileRef(
            repository=source.repository,
            commit=source.commit,
            path="pyproject.toml",
        ),
        python_env=observe_python_env(),
    )
    sources = DirectMILSourceArtifacts(
        proto_identity=viper_input(
            "proto_identity",
            path=str(INPUT_ROOT / "mil_proto_identity_vectors.npz"),
            data_role="training",
        ),
        student_features=viper_input(
            "student_features",
            path=str(INPUT_ROOT / "student_features.npz"),
            data_role="training",
        ),
        family64=viper_input(
            "family64",
            path=str(INPUT_ROOT / "family64.npz"),
            data_role="training",
        ),
        coefficient_targets=viper_input(
            "coefficient_targets",
            path=str(INPUT_ROOT / "coefficient_targets.npz"),
            data_role="training",
        ),
        hold_gene_shift=viper_input(
            "hold_gene_shift",
            path=str(INPUT_ROOT / "hold_gene_shift.npz"),
            data_role="training",
        ),
        fit_tune_gene_deltas=viper_input(
            "fit_tune_gene_deltas",
            path=str(INPUT_ROOT / "fit_tune_gene_deltas.npz"),
            data_role="benchmark",
        ),
        hold_gene_deltas=viper_input(
            "hold_gene_deltas",
            path=str(INPUT_ROOT / "hold_gene_deltas.npz"),
            data_role="benchmark",
        ),
    )
    result = execution.run(
        plan(
            experiment=declare_direct_mil_experiment(sources, device=device),
            source=source,
            env=environment,
        ),
        repository_root=root,
    )
    print(
        json.dumps(
            {
                "status": result.status,
                "result_path": str(result.path),
                "reference": result.reference.model_dump(mode="json"),
            },
            indent=2,
            sort_keys=True,
        )
    )
    if result.status != "succeeded":
        raise RuntimeError(f"Direct MIL experiment failed: {result.status}")


def parse_args() -> argparse.Namespace:
    """Parse repository root and compute device."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    return parser.parse_args()


def main() -> None:
    """Run the Direct MIL reconstruction."""
    args = parse_args()
    execute(args.root.resolve(), device=args.device)


if __name__ == "__main__":
    main()
