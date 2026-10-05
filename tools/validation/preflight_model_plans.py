"""Freeze both benchmark graphs using completed download-acquisition artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from viper.authoring import freeze_run_plan, plan
from viper.preflight import preflight_plan
from viper.references import GitFileRef
from viper.runtime import CUDAComputeSpec, LocalEnvSpec, observe_python_env

from rico.commands.acquire_model_inputs import load_model_inputs
from rico.plans.asymmetric_hopfield import declare_hopfield
from rico.plans.mil import declare_mil
from rico.plans.model_inputs import ModelName
from rico.repository import read_git_source
from rico.stages.hopfield.config import HopfieldTrainConfig
from rico.stages.mil import MILTrainConfig


def main() -> None:
    """Retain plan checks without repeating model training or prediction."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mil-inputs", type=Path, required=True)
    parser.add_argument("--hopfield-inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path.cwd()
    source = read_git_source(root)
    environment = LocalEnvSpec(
        compute=CUDAComputeSpec(model="NVIDIA L4", count=1),
        lockfile=GitFileRef(
            repository=source.repository, commit=source.commit, path="pyproject.toml"
        ),
        python_env=observe_python_env(),
    )
    receipts = {}
    selected: tuple[tuple[ModelName, Path], ...] = (
        ("mil", args.mil_inputs),
        ("hopfield", args.hopfield_inputs),
    )
    for model, path in selected:
        inputs = load_model_inputs(path, model)
        benchmark_inputs = {
            k: inputs.pop(k) for k in ("benchmark_split", "benchmark_truth")
        }
        experiment_id = model + "_download_plan_" + source.commit[:8]
        if model == "mil":
            annotations = {k: inputs.pop(k) for k in ("catalog", "memberships")}
            config = MILTrainConfig(
                **json.loads(
                    Path("configs/shared_program_modern_baseline.json").read_text()
                )
            )
            study, benchmark = declare_mil(
                experiment_id,
                inputs,
                benchmark_inputs["benchmark_split"],
                benchmark_inputs["benchmark_truth"],
                config,
                annotation_inputs=annotations,
            )
        else:
            study, benchmark = declare_hopfield(
                experiment_id,
                inputs,
                benchmark_inputs["benchmark_split"],
                benchmark_inputs["benchmark_truth"],
                config=HopfieldTrainConfig(training_temperature=0.075),
            )
        frozen = freeze_run_plan(
            root,
            plan(experiment=study, source=source, env=environment, benchmark=benchmark),
        )
        spec = next(
            p
            for p in frozen.files
            if p.name == "spec.yaml" and p.parent.name == str(frozen.run.run_id)
        )
        report = preflight_plan(root, spec, plan=frozen.reference)
        receipts[model] = {
            "ready": report.ready,
            "checks": len(report.checks),
            "failures": [
                c.model_dump(mode="json")
                for c in report.checks
                if c.status == "failure"
            ],
            "plan": str(spec.relative_to(root)),
            "source": source.commit,
            "stages": [s.stage_id for s in frozen.run.stages],
        }
        print(model, json.dumps(receipts[model]), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipts, indent=2) + "\n")
    if not all(v["ready"] for v in receipts.values()):
        raise RuntimeError(f"Model plan preflight failed; see {args.output}")


if __name__ == "__main__":
    main()
