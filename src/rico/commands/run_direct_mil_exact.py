"""Run the faithful current-stack Direct MIL replay through Viper."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from viper import execution
from viper.authoring import input as viper_input
from viper.authoring import plan
from viper.benchmark import at_least, benchmark
from viper.references import GitFileRef
from viper.repository import read_source
from viper.runtime import CUDAComputeSpec, LocalEnvSpec, observe_python_env

from rico.commands.run_cluster64_hopfield import _publish_scoring_truth
from rico.experiments.direct_mil_exact import (
    HOLD_PEARSON_DELTA,
    DirectMILExactSources,
    declare_direct_mil_exact_experiment,
)


def execute(root: Path) -> None:
    """Execute one exact current-stack replay on the L4."""
    source = read_source(root)
    environment = LocalEnvSpec(
        compute=CUDAComputeSpec(model="NVIDIA L4", count=1),
        lockfile=GitFileRef(
            repository=source.repository,
            commit=source.commit,
            path="pyproject.toml",
        ),
        python_env=observe_python_env(),
    )
    benchmark_test, scoring_truth = _publish_scoring_truth(
        root,
        source,
        environment,
    )

    sources = DirectMILExactSources(
        core83=viper_input(
            "core83",
            path="inputs/regenerated/core83.npz",
            data_role="training",
        ),
        response40=viper_input(
            "response40",
            path="inputs/regenerated/response40.npz",
            data_role="training",
        ),
        family64=viper_input(
            "family64",
            path="inputs/regenerated/family64_noninteraction.npz",
            data_role="training",
        ),
        coefficient_targets=viper_input(
            "coefficient_targets",
            path="inputs/regenerated/coefficient_targets.npz",
            data_role="training",
        ),
        response_coordinates=viper_input(
            "response_coordinates",
            path="inputs/direct_mil_exact/response_coordinates.npz",
            data_role="training",
        ),
        control_state=viper_input(
            "control_state",
            path="inputs/direct_mil_exact/control_state.npz",
            data_role="training",
        ),
        hold_gene_shift=viper_input(
            "hold_gene_shift",
            path="inputs/direct_mil_exact/hold_gene_shift.npz",
            data_role="training",
        ),
        global_control_scoring_truth=scoring_truth,
        benchmark_test=benchmark_test,
    )
    experiment = declare_direct_mil_exact_experiment(sources)
    selected_benchmark = benchmark(
        benchmark_id="direct_mil_exact_live_replay_v1",
        eval_id="direct_mil_exact_live_replay",
        test=benchmark_test,
        splits={"global_control_scoring_truth": scoring_truth},
        metrics=(HOLD_PEARSON_DELTA,),
        criteria=(at_least(HOLD_PEARSON_DELTA, -1.0),),
    )
    result = execution.run(
        plan(
            experiment=experiment,
            variant="exact_live_replay",
            benchmark=selected_benchmark,
            source=source,
            env=environment,
        ),
        repository_root=root,
    )
    payload = {
        "status": result.status,
        "result_path": str(result.path),
        "reference": result.reference.model_dump(mode="json"),
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    if result.status != "succeeded":
        raise RuntimeError(f"exact Direct MIL replay failed: {result.status}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    execute(args.root.resolve())


if __name__ == "__main__":
    main()
