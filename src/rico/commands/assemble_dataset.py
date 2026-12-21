"""Assemble either predictor's dataset from saved VIPER measurements."""

import argparse
from pathlib import Path

from viper.artifact_values import Artifact
from viper.authoring import experiment, replicate, variant
from viper.roles import DataRole

from rico.commands.compute import GPU, run_study
from rico.commands.rebuild_models import dataset_references
from rico.plans.hopfield_sources import declare_hopfield_source_pipeline
from rico.plans.mil_sources import declare_mil_source_pipeline
from rico.plans.model_inputs import ModelName, resolve_inputs, write_references

BENCHMARK = {"benchmark_split", "benchmark_truth"}


def assemble(
    root: Path,
    source_inputs: Path,
    *,
    model: ModelName,
    benchmark_inputs: dict[str, Artifact] | None = None,
) -> Path:
    """Keep HOLD truth separate from the measured responses used for training.

    Hopfield can reconstruct HOLD from the two atlases. MIL always requires
    saved scoring references. Both models accept the same benchmark file.
    """
    root = root.resolve()
    inputs = resolve_inputs(root / source_inputs, root=root)
    if BENCHMARK.intersection(inputs):
        if benchmark_inputs is not None or not BENCHMARK.issubset(inputs):
            raise ValueError("Supply one complete benchmark split and truth pair")
        benchmark_inputs = {k: inputs.pop(k) for k in BENCHMARK}
    benchmark = None
    if benchmark_inputs is not None:
        if set(benchmark_inputs) != BENCHMARK or any(
            a.data_role != DataRole.BENCHMARK for a in benchmark_inputs.values()
        ):
            raise ValueError("Saved benchmark inputs require split and truth artifacts")
        benchmark = {k: v.pointer for k, v in benchmark_inputs.items()}
    if model == "mil":
        if benchmark is None:
            raise ValueError("MIL assembly requires saved benchmark split and truth")
        stages = (declare_mil_source_pipeline(inputs),)
        output = "response_data"
    else:
        stages = declare_hopfield_source_pipeline(
            inputs, rebuild_truth=benchmark is None
        )
        output = "responses"
    study = experiment(
        experiment_id=f"model_{model}_source_rebuild",
        variants=(
            variant("canonical", stages=stages, estimator=stages[0].outputs[output]),
        ),
        replicates=(replicate(seed=0),),
    )
    result = run_study(root, study, compute=GPU)
    path = result.path.parent / "model_inputs.json"
    write_references(
        path, dataset_references(result.reference, model, benchmark=benchmark)
    )
    return path


def main() -> None:
    """Print the path to the model's input pointers."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("mil", "hopfield"), required=True)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--source-inputs", type=Path, required=True)
    parser.add_argument("--benchmark-inputs", type=Path)
    args = parser.parse_args()
    benchmark = None
    if args.benchmark_inputs:
        benchmark = resolve_inputs(
            args.root / args.benchmark_inputs, root=args.root, expected=BENCHMARK
        )
    print(
        assemble(
            args.root, args.source_inputs, model=args.model, benchmark_inputs=benchmark
        )
    )


if __name__ == "__main__":
    main()
