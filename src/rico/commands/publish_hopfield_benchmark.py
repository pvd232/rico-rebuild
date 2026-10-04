"""Execute the selected Hopfield component plan and its independent benchmark."""

import argparse
import json
from pathlib import Path
from viper import execution
from viper.artifacts import StageArtifactRef
from viper.authoring import input, plan, experiment, variant, replicate, run_artifact
from viper.references import GitFileRef
from viper.repository import read_source
from viper.runtime import CUDAComputeSpec, LocalEnvSpec, observe_python_env
from rico.plans.shared_program import declare_evaluation_data
from rico.plans.asymmetric_hopfield import declare_hopfield, family_prior_inputs
from rico.stages.hopfield.config import HopfieldTrainConfig


def execute(
    root,
    input_dir,
    experiment_id,
    *,
    preset="expanded",
    seed=123457,
    confirm=True,
    family_prior_dir="inputs/hopfield/family_priors",
    family_config=None,
):
    root = Path(root).resolve()
    source = read_source(root)
    env = LocalEnvSpec(
        compute=CUDAComputeSpec(model="NVIDIA L4", count=1),
        lockfile=GitFileRef(
            repository=source.repository, commit=source.commit, path="pyproject.toml"
        ),
        python_env=observe_python_env(),
    )
    truth_stage = declare_evaluation_data(
        input("source", path=f"{input_dir}/hold_truth.npz", data_role="benchmark")
    )
    publication = execution.run(
        plan(
            experiment=experiment(
                experiment_id=experiment_id + "_truth",
                variants=(
                    variant(
                        "canonical",
                        stages=(truth_stage,),
                        estimator=truth_stage.outputs["truth"],
                    ),
                ),
                replicates=(replicate(seed=seed),),
            ),
            source=source,
            env=env,
        ),
        repository_root=root,
    )
    if publication.status != "succeeded":
        raise RuntimeError("Benchmark data publication failed")

    def published(name):
        return run_artifact(
            publication.reference,
            StageArtifactRef(stage_id="publish_evaluation_data", artifact_name=name),
            path=f"{input_dir}/benchmark_{name}.npz",
            data_role="benchmark",
        )

    study, specification = declare_hopfield(
        experiment_id,
        input("source", path=f"{input_dir}/data.pt", data_role="validation"),
        input(
            "release",
            path="configs/frozen_asymmetric_hopfield_split_presets_2026-09-27.json",
            data_role="training",
        ),
        published("split"),
        published("truth"),
        preset=preset,
        config=HopfieldTrainConfig(seed=seed),
        family_sources=family_prior_inputs(family_prior_dir),
        family_config=family_config,
    )
    candidate = execution.run(
        plan(experiment=study, source=source, env=env, benchmark=specification),
        repository_root=root,
    )
    if candidate.status != "succeeded":
        raise RuntimeError("Hopfield candidate failed")
    confirmation = (
        execution.benchmark(
            root, candidate.path, root / "benchmarks" / f"{experiment_id}.spec.yaml"
        )
        if confirm
        else None
    )
    result = dict(
        candidate=str(candidate.path),
        confirmation=str(confirmation.path) if confirmation else None,
        status=confirmation.status if confirmation else candidate.status,
        independently_verified=bool(confirmation and confirmation.status == "verified"),
    )
    (root / f"{experiment_id}_result.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result), flush=True)
    if confirmation and confirmation.status != "verified":
        raise RuntimeError("Hopfield benchmark parity failed")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument(
        "--preset", choices=("expanded", "original"), default="expanded"
    )
    parser.add_argument("--seed", type=int, default=123457)
    parser.add_argument("--candidate-only", action="store_true")
    parser.add_argument("--family-prior-dir", default="inputs/hopfield/family_priors")
    args = parser.parse_args()
    execute(
        args.root,
        args.input_dir,
        args.experiment_id,
        preset=args.preset,
        seed=args.seed,
        confirm=not args.candidate_only,
        family_prior_dir=args.family_prior_dir,
    )


if __name__ == "__main__":
    main()
