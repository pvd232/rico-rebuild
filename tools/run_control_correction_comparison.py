"""Train both models with three saved control corrections and unchanged OT inputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rico.commands.publish_hopfield_benchmark import execute as train_hopfield
from rico.commands.publish_mil_benchmark import execute as train_mil
from rico.commands.rebuild_hopfield_inputs import execute as assemble_hopfield
from rico.commands.rebuild_mil_inputs import execute as assemble_mil
from rico.files import write_bytes_atomic
from rico.stages.mil.config import MILTrainConfig


def shared_benchmark(
    benchmark_inputs: Path, source_sets: dict[str, dict[str, object]]
) -> dict[str, object]:
    """Both models must use the same HOLD perturbations and measured responses."""
    benchmark = json.loads(benchmark_inputs.read_bytes())
    if set(benchmark) != {"benchmark_split", "benchmark_truth"}:
        raise ValueError("Expected the shared HOLD split and truth pointers")
    if any(benchmark.keys() & sources.keys() for sources in source_sets.values()):
        raise ValueError("Supply HOLD pointers only through --benchmark-inputs")
    return benchmark


def run(
    root: Path,
    controls: Path,
    mil_sources: Path,
    hopfield_sources: Path,
    benchmark_inputs: Path,
) -> None:
    """Save each assembly and candidate before advancing to the next model arm."""
    root = root.resolve()
    output = root / "experiments/control_correction_comparison_20261005"
    output.mkdir(parents=True, exist_ok=True)
    progress = output / "progress.json"
    records = json.loads(progress.read_bytes()) if progress.exists() else {}
    control_refs = json.loads(controls.read_bytes())
    source_sets = {
        "mil": json.loads(mil_sources.read_bytes()),
        "hopfield": json.loads(hopfield_sources.read_bytes()),
    }
    if set(control_refs) != {"control_components", "direct_ridge", "zero"}:
        raise ValueError(
            "Comparison requires distribution, direct ridge and zero artifacts"
        )
    config = MILTrainConfig.model_validate_json(
        (root / "configs/shared_program_modern_baseline.json").read_bytes()
    )
    benchmark = shared_benchmark(benchmark_inputs, source_sets)
    for arm, name in (
        ("distribution", "control_components"),
        ("direct_ridge", "direct_ridge"),
        ("zero", "zero"),
    ):
        for model in ("hopfield", "mil"):
            key = model + "/" + arm
            if key in records:
                continue
            sources = {
                **source_sets[model],
                "control_components": control_refs[name],
                **benchmark,
            }
            source_path = output / f"{model}_{arm}.sources.json"
            write_bytes_atomic(
                source_path, (json.dumps(sources, indent=2) + "\n").encode()
            )
            inputs = (
                assemble_mil(root, source_path)
                if model == "mil"
                else assemble_hopfield(root, source_path)
            )
            experiment = f"{model}_control_no_joung_{arm}_20261005"
            if model == "mil":
                result = train_mil(
                    root,
                    experiment,
                    confirm=False,
                    train_config=config,
                    model_inputs=inputs,
                )
            else:
                result = train_hopfield(
                    root,
                    experiment,
                    seed=123457,
                    confirm=False,
                    model_inputs=inputs,
                )
            records[key] = {"model_inputs": str(inputs), "result": result}
            write_bytes_atomic(
                progress, (json.dumps(records, indent=2) + "\n").encode()
            )
            print("CANDIDATE_SAVED", key, flush=True)
    for arm in ("distribution", "direct_ridge", "zero"):
        saved_inputs = records["hopfield/" + arm]["model_inputs"]
        if not isinstance(saved_inputs, str):
            raise ValueError("Saved Hopfield input path must be a string")
        inputs = Path(saved_inputs)
        for seed in (123458, 123459):
            key = f"hopfield/{arm}/{seed}"
            if key in records:
                continue
            result = train_hopfield(
                root,
                f"hopfield_control_no_joung_{arm}_20261005_s{seed}",
                seed=seed,
                confirm=False,
                model_inputs=inputs,
            )
            records[key] = {"model_inputs": str(inputs), "result": result}
            write_bytes_atomic(
                progress, (json.dumps(records, indent=2) + "\n").encode()
            )
            print("CANDIDATE_SAVED", key, flush=True)


def main() -> None:
    """Read three control artifacts and the previously verified source references."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--mil-sources", type=Path, required=True)
    parser.add_argument("--hopfield-sources", type=Path, required=True)
    parser.add_argument(
        "--benchmark-inputs",
        type=Path,
        required=True,
        help="VIPER pointers for the shared HOLD split and truth",
    )
    args = parser.parse_args()
    run(
        args.root,
        args.controls,
        args.mil_sources,
        args.hopfield_sources,
        args.benchmark_inputs,
    )


if __name__ == "__main__":
    main()
