"""Inspect a design offline, authenticate its inputs, or execute selected VIPER runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from viper.authoring import (
    ComputationDraft,
    ExperimentDraft,
    StageDraftOutputRef,
    input,
)
from viper.metrics import metric_definition
from viper.runtime import CUDAComputeSpec

from rico.commands import p7_process
from rico.commands.compute import GPU, run_experiment
from rico.experiments.p7_process_ablation import design as p7

# Pair scientific declarations with their input resolver and scorer handoff.
# The runner itself only accepts a VIPER ExperimentDraft.
EXPERIMENTS = {p7.STUDY: (p7, p7_process)}


def describe(study: ExperimentDraft) -> dict[str, object]:
    """Expose the stage graph, measurements and selection rules without a run plan."""
    variants: dict[str, object] = {}
    for name, arm in study.variants.items():
        stages: dict[str, object] = {}
        for stage_id, stage in arm.stages.items():
            spec = stage.spec
            description: dict[str, object] = {
                "kind": spec.kind,
                "inputs": sorted(spec.inputs),
                "outputs": {
                    key: value.data_role for key, value in spec.outputs.items()
                },
            }
            if isinstance(spec, ComputationDraft):
                description["sources"] = {
                    key: (
                        {"stage": value.producer.stage_id, "output": value.output_name}
                        if isinstance(value, StageDraftOutputRef)
                        else {"role": value.data_role}
                    )
                    for key, value in spec.inputs.items()
                }
                description["config"] = spec.config.model_dump(mode="json")
                description["metrics"] = [
                    metric_definition(m.implementation).metric_id for m in spec.metrics
                ]
                if spec.objective is not None:
                    objective = spec.objective
                    description["objective"] = {
                        "direction": objective.direction,
                        "metric": metric_definition(
                            objective.metric.implementation
                        ).metric_id,
                    }
            stages[stage_id] = description
        variants[name] = {
            "levels": arm.levels,
            "stages": stages,
            "estimator": [arm.estimator.producer.stage_id, arm.estimator.output_name],
        }
    return {
        "experiment_id": study.experiment_id,
        "factors": {key: list(value.levels) for key, value in study.factors.items()},
        "variants": variants,
        "replicates": study.replicates,
    }


def inspect_design(name: str) -> dict[str, object]:
    """Use symbolic input roles solely for inspection, never for run expansion."""
    design, _ = EXPERIMENTS[name]
    symbols = {
        key: input(key, path=f"inputs/preview/{key}", data_role=role)
        for key, role in design.INPUT_ROLES.items()
    }
    return describe(design.declare(symbols))


def main(argv: list[str] | None = None) -> None:
    """Keep input resolution and execution behind distinct explicit actions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=tuple(EXPERIMENTS))
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("inspect", help="Print the declaration without resolving inputs")
    preflight = actions.add_parser(
        "preflight", help="Verify inputs and build the full declaration"
    )
    run = actions.add_parser("run", help="Execute selected variants and replicates")
    for command in (preflight, run):
        command.add_argument("--root", type=Path, default=Path.cwd())
        command.add_argument("--model-inputs", type=Path, required=True)
    run.add_argument(
        "--variant", action="append", help="Repeat to select several variants"
    )
    run.add_argument(
        "--replicate", action="append", help="VIPER replicate ID, e.g. seed_123465"
    )
    run.add_argument("--gpu-model", default=GPU.model)
    args = parser.parse_args(argv)
    if args.action == "inspect":
        print(json.dumps(inspect_design(args.experiment), indent=2))
        return

    design, adapter = EXPERIMENTS[args.experiment]
    root = args.root.resolve()
    inputs = adapter.resolve_inputs(root, args.model_inputs)
    study = design.declare(inputs)
    if args.action == "preflight":
        print(json.dumps(describe(study), indent=2))
        return

    for result in run_experiment(
        root,
        study,
        compute=CUDAComputeSpec(model=args.gpu_model, count=1),
        variants=tuple(args.variant) if args.variant else None,
        replicates=tuple(args.replicate) if args.replicate else None,
    ):
        selected = adapter.export_selection(root, inputs, result)
        print(
            json.dumps({"run_id": result.run_id, "selection": str(selected)}),
            flush=True,
        )


if __name__ == "__main__":
    main()
