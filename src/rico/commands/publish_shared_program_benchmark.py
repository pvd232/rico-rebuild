"""Publish fresh 128/32 training and VIPER's independent same-seed confirmation.

Prepared inputs are external in this first pass. The training and evaluation
stages use only declared data paths; no historical predictor is a training input.
"""

import argparse
import json
from pathlib import Path
from viper import execution
from viper.artifacts import StageArtifactRef
from viper.authoring import experiment, input, plan, replicate, run_artifact, variant
from viper.references import GitFileRef
from viper.repository import read_source
from viper.runtime import CUDAComputeSpec, LocalEnvSpec, observe_python_env
from rico.stages.shared_program import (
    SharedProgramTrainConfig,
)


def execute(
    root: Path,
    input_dir: str,
    experiment_id: str,
    *,
    propagation_depth=0,
    confirm=True,
    train_config=None,
    annotation_input_dir=None,
):
    if propagation_depth not in (0, 12):
        raise ValueError("Supported process propagation depths are 0 and 12")
    train_config = train_config or SharedProgramTrainConfig(
        propagation_depth=propagation_depth
    )
    propagation_depth = train_config.propagation_depth
    root = root.resolve()
    source = read_source(root)
    environment = LocalEnvSpec(
        compute=CUDAComputeSpec(model="NVIDIA L4", count=1),
        lockfile=GitFileRef(
            repository=source.repository, commit=source.commit, path="pyproject.toml"
        ),
        python_env=observe_python_env(),
    )
    from rico.plans.shared_program import (
        declare_evaluation_data,
        declare_shared_program,
    )

    publish = declare_evaluation_data(
        input("source", path=f"{input_dir}/hold_truth.npz", data_role="benchmark")
    )
    published = execution.run(
        plan(
            experiment=experiment(
                experiment_id=experiment_id + "_truth",
                variants=(
                    variant(
                        "canonical",
                        stages=(publish,),
                        estimator=publish.outputs["truth"],
                    ),
                ),
                replicates=(replicate(seed=train_config.seed),),
            ),
            source=source,
            env=environment,
        ),
        repository_root=root,
    )
    assert published.status == "succeeded", published.status
    truth_ref = StageArtifactRef(
        stage_id="publish_evaluation_data", artifact_name="truth"
    )
    test = run_artifact(
        published.reference,
        StageArtifactRef(stage_id="publish_evaluation_data", artifact_name="split"),
        path=f"{input_dir}/benchmark_test.npz",
        data_role="benchmark",
    )
    truth = run_artifact(
        published.reference,
        truth_ref,
        path=f"{input_dir}/benchmark_truth.npz",
        data_role="benchmark",
    )
    inputs = {
        name: input(name, path=f"{input_dir}/{filename}", data_role=role)
        for name, filename, role in (
            ("response_data", "response_data.pt", "training"),
            ("dependency", "dependency.pt", "validation"),
            ("cell_pool", "cell_pool.pt", "training"),
            ("manifest", "manifest.json", "training"),
            ("tune_truth", "tune_truth.npz", "validation"),
        )
    }
    if train_config.identity_encoder != "prepared_family64":
        inputs["biological_inputs"] = input(
            "biological_inputs",
            path=f"{input_dir}/biological_inputs.pt",
            data_role="training",
        )
    annotation_inputs = None
    if annotation_input_dir is not None:
        annotation_inputs = {
            name: input(
                name, path=f"{annotation_input_dir}/{filename}", data_role="training"
            )
            for name, filename in (
                ("catalog", "gene_catalog.json"),
                ("memberships", "memberships.npz"),
            )
        }
    study, specification = declare_shared_program(
        experiment_id,
        inputs,
        test,
        truth,
        train_config,
        annotation_inputs=annotation_inputs,
    )
    candidate = execution.run(
        plan(experiment=study, source=source, env=environment, benchmark=specification),
        repository_root=root,
    )
    assert candidate.status == "succeeded", candidate.status
    confirmation = (
        execution.benchmark(
            root, candidate.path, root / "benchmarks" / f"{experiment_id}.spec.yaml"
        )
        if confirm
        else None
    )
    result = dict(
        candidate=str(candidate.path.relative_to(root)),
        confirmation=str(confirmation.path.relative_to(root))
        if confirmation is not None
        else None,
        status=confirmation.status if confirmation is not None else candidate.status,
        independently_verified=confirmation is not None
        and confirmation.status == "verified",
        scope="Component Viper pipeline with explicit preparation and alternating training.",
        propagation_depth=propagation_depth,
        seed=train_config.seed,
        historical_five_seed_HOLD_mean=0.6208171248624657,
    )
    (root / f"{experiment_id}_result.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result, indent=2), flush=True)
    if confirmation is not None and confirmation.status != "verified":
        raise RuntimeError(
            "VIPER benchmark parity failed; retain evidence for diagnosis"
        )
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--input-dir", default="inputs/shared_program_external")
    p.add_argument("--experiment-id", default="rico_shared_program_external_v1")
    p.add_argument("--propagation-depth", type=int, choices=(0, 12), default=0)
    p.add_argument(
        "--config",
        type=Path,
        help="JSON SharedProgramTrainConfig for one declared ablation",
    )
    p.add_argument(
        "--annotation-input-dir",
        help="Frozen gene_catalog.json and complete memberships.npz for native Family64 refitting",
    )
    p.add_argument(
        "--candidate-only",
        action="store_true",
        help="Run one VIPER candidate without independent confirmation",
    )
    a = p.parse_args()
    execute(
        a.root,
        a.input_dir,
        a.experiment_id,
        propagation_depth=a.propagation_depth,
        confirm=not a.candidate_only,
        annotation_input_dir=a.annotation_input_dir,
        train_config=SharedProgramTrainConfig(**json.loads(a.config.read_text()))
        if a.config
        else None,
    )


if __name__ == "__main__":
    main()
