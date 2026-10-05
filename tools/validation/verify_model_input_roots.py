"""Exercise Viper's cross-run source checks using retained dataset artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import get_args

from viper import execution
from viper.authoring import experiment, input, plan, replicate, stage, variant
from viper.outputs import StageOutputs
from viper.references import GitFileRef
from viper.runtime import CPUComputeSpec, LocalEnvSpec, observe_python_env
from viper.serialization import parse_yaml_bytes
from viper.stages import ResolvedBuildSpec

from rico.commands.acquire_model_inputs import load_model_inputs
from rico.plans.mil import artifact
from rico.plans.model_inputs import ModelName
from rico.repository import read_git_source
from rico.stages.mil.data import publish_evaluation_data


def main() -> None:
    """Retain accepted artifact ancestry and rejected local-file ancestry runs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=get_args(ModelName), required=True)
    parser.add_argument("--model-inputs", type=Path, required=True)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path.cwd()
    model: ModelName = args.model
    acquired = load_model_inputs(args.model_inputs, model)
    source = read_git_source(root)
    environment = LocalEnvSpec(
        compute=CPUComputeSpec(),
        lockfile=GitFileRef(
            repository=source.repository, commit=source.commit, path="pyproject.toml"
        ),
        python_env=observe_python_env(),
    )
    reports = {}
    for label in ("accepted", "rejected"):
        inputs = (
            {**acquired, "source": acquired["benchmark_truth"]}
            if label == "accepted"
            else {
                "source": input(
                    "source", path=f"configs/inputs/{model}.json", data_role="benchmark"
                )
            }
        )
        check = stage(
            publish_evaluation_data,
            stage_id="check_input_roots",
            inputs=inputs,
            outputs=StageOutputs(
                truth=artifact("truth.npz", "benchmark"),
                split=artifact("split.npz", "benchmark"),
            ),
            file_access="declared",
            input_roots="download",
        )
        result = execution.run(
            plan(
                experiment=experiment(
                    experiment_id=args.experiment_id + "_" + label,
                    variants=(
                        variant(
                            "canonical",
                            stages=(check,),
                            estimator=check.outputs["truth"],
                        ),
                    ),
                    replicates=(replicate(seed=123464 if model == "mil" else 123457),),
                ),
                source=source,
                env=environment,
            ),
            repository_root=root,
        )
        failure = result.latest_attempt.failure
        reports[label] = {
            "status": result.status,
            "run": str(result.path.relative_to(root)),
            "inputs": sorted(inputs),
            "failure": failure.model_dump(mode="json") if failure is not None else None,
        }
        if label == "accepted" and result.status == "succeeded":
            receipt = result.latest_attempt.resolved_stages[0].resolved_spec
            resolved = ResolvedBuildSpec.model_validate(
                parse_yaml_bytes((root / receipt.path).read_bytes())
            )
            closure = resolved.download_source_closure
            if closure is None or set(closure.roots) != set(inputs):
                raise RuntimeError("Viper omitted source ancestry for an input")
            reports[label]["download_roots"] = closure.model_dump(mode="json")
        if label == "rejected" and (
            failure is None
            or "originates from an external local file" not in failure.message
        ):
            raise RuntimeError(
                "Local-file rejection did not observe the download ancestry rule"
            )
        print(label, json.dumps(reports[label]), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(reports, indent=2) + "\n")
    if (
        reports["accepted"]["status"] != "succeeded"
        or reports["rejected"]["status"] != "failed"
    ):
        raise RuntimeError(
            f"Input ancestry checks differ from expectations: {args.output}"
        )


if __name__ == "__main__":
    main()
