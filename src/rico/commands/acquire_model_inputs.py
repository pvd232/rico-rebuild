"""Download released dataset files and publish their benchmark truth artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import get_args

from pydantic import TypeAdapter
from viper import execution
from viper.artifacts import StageArtifactRef
from viper.authoring import experiment, plan, replicate, run_artifact, variant
from viper.benchmark import RunArtifactDraft
from viper.references import GitFileRef
from viper.runtime import CPUComputeSpec, LocalEnvSpec, observe_python_env

from rico.plans.mil import declare_evaluation_data
from rico.plans.model_inputs import (
    DATASET_FILES,
    ModelName,
    declare_model_downloads,
    load_model_sources,
)
from rico.repository import git_source_environment, read_git_source


def acquire_model_inputs(
    root: Path,
    model: ModelName,
    experiment_id: str,
    sources: Path,
    *,
    seed: int,
) -> dict[str, RunArtifactDraft]:
    """Return completed-run artifact inputs after authenticating every download."""
    root = root.resolve()
    source = read_git_source(root)
    env = LocalEnvSpec(
        compute=CPUComputeSpec(),
        lockfile=GitFileRef(
            repository=source.repository, commit=source.commit, path="pyproject.toml"
        ),
        python_env=observe_python_env(),
    )
    downloads = declare_model_downloads(
        model, load_model_sources(root / sources, model)
    )
    by_name = dict(zip(DATASET_FILES[model], downloads, strict=True))
    truth = declare_evaluation_data(by_name["hold_truth"].outputs["source"])
    with git_source_environment(source):
        result = execution.run(
            plan(
                experiment=experiment(
                    experiment_id=experiment_id,
                    variants=(
                        variant(
                            "canonical",
                            stages=(*downloads, truth),
                            estimator=truth.outputs["truth"],
                        ),
                    ),
                    replicates=(replicate(seed=seed),),
                ),
                source=source,
                env=env,
            ),
            repository_root=root,
        )
    if result.status != "succeeded":
        raise RuntimeError(f"{model} dataset acquisition failed: {result.path}")
    inputs = {
        name: run_artifact(
            result.reference,
            StageArtifactRef(
                stage_id=f"download_{model}_{name}", artifact_name="source"
            ),
            path=f"inputs/{model}/{filename}",
            data_role=role,
        )
        for name, (filename, role) in DATASET_FILES[model].items()
        if name != "hold_truth"
    }
    for name in ("split", "truth"):
        inputs[f"benchmark_{name}"] = run_artifact(
            result.reference,
            StageArtifactRef(stage_id="publish_evaluation_data", artifact_name=name),
            path=f"inputs/{model}/benchmark_{name}.npz",
            data_role="benchmark",
        )
    receipt = result.path.parent / "model_inputs.json"
    receipt.write_text(
        json.dumps({k: v.model_dump(mode="json") for k, v in inputs.items()}, indent=2)
        + "\n"
    )
    return inputs


def load_model_inputs(path: Path, model: ModelName) -> dict[str, RunArtifactDraft]:
    """Read artifact references for reuse from a completed acquisition."""
    inputs = TypeAdapter(dict[str, RunArtifactDraft]).validate_json(path.read_bytes())
    expected = set(DATASET_FILES[model]) - {"hold_truth"} | {
        "benchmark_split",
        "benchmark_truth",
    }
    if set(inputs) != expected:
        raise ValueError(
            f"{model} artifact names differ from its required dataset files"
        )
    for name, value in inputs.items():
        role = (
            "benchmark"
            if name.startswith("benchmark_")
            else DATASET_FILES[model][name][1]
        )
        allowed_roles = {"training", "validation"} if role == "training" else {role}
        if value.data_role not in allowed_roles:
            raise ValueError(f"{model} artifact role differs: {name}")
    return inputs


def main() -> None:
    """Acquire a dataset independently on CPU."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--model", choices=get_args(ModelName), required=True)
    parser.add_argument("--sources", type=Path)
    parser.add_argument("--experiment-id", required=True)
    args = parser.parse_args()
    model: ModelName = args.model
    inputs = acquire_model_inputs(
        args.root,
        model,
        args.experiment_id,
        args.sources or Path(f"configs/inputs/{model}.json"),
        seed=123464 if model == "mil" else 123457,
    )
    print(
        json.dumps({k: v.model_dump(mode="json") for k, v in inputs.items()}, indent=2)
    )


if __name__ == "__main__":
    main()
