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
    family_mode="mil",
    training_config=None,
    publish_cloud=False,
):
    root = Path(root).resolve()
    source = read_source(root)
    if family_mode not in ("mil", "three-source"):
        raise ValueError("Unknown family construction")
    if family_mode == "mil" and preset != "expanded":
        raise ValueError("The published MIL transfer is fitted for the expanded preset")
    training_config = training_config or HopfieldTrainConfig(
        seed=seed, training_temperature=0.075 if family_mode == "mil" else 0.065
    )
    if training_config.seed != seed:
        raise ValueError("Training seed differs from experiment seed")
    mil_sources = (
        {
            "catalog": input(
                "catalog",
                path="inputs/modern_annotation_sources/gene_catalog.json",
                data_role="training",
            ),
            "manifest": input(
                "manifest",
                path="inputs/mil_current/manifest.json",
                data_role="training",
            ),
            "dependency": input(
                "dependency",
                path="inputs/mil_current/dependency.pt",
                data_role="validation",
            ),
            "annotations": input(
                "annotations",
                path="reports/viper_components/mil_gate/annotations.pt",
                data_role="training",
            ),
        }
        if family_mode == "mil"
        else None
    )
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
        config=training_config,
        family_sources=family_prior_inputs(family_prior_dir)
        if family_mode == "three-source"
        else None,
        mil_sources=mil_sources,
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
    if publish_cloud:
        import numpy as np
        from rico.eval.metrics import pearson_delta_torch
        from rico.domain.shared_program.serialization import file_sha256

        expected = json.loads(
            (root / "configs/hopfield_mil_family64_benchmark.json").read_text()
        )
        run = candidate.path.parent
        scores = {}
        for split, relative in (
            ("tune", "artifacts/train_hopfield/predictions/tune_predictions.npz"),
            ("hold", "artifacts/evaluate_hopfield/predictions/predictions.npz"),
        ):
            with np.load(run / relative) as z:
                scores[split] = float(
                    pearson_delta_torch(z["prediction"], z["target"], device="cpu")
                )
        digest = file_sha256(run / "artifacts/train_hopfield/model/model.pt")
        if (
            scores != expected["expected_scores"]
            or digest != expected["expected_checkpoint_file_sha256"]
        ):
            raise RuntimeError(
                "Native benchmark differs from the adopted checkpoint or scores"
            )
        result["scores"] = scores
        result["checkpoint_file_sha256"] = digest
        result["adopted_checkpoint_exact"] = True
        if not result["independently_verified"]:
            raise RuntimeError(
                "Cloud benchmark publication requires independent verification"
            )
        from viper.storage import ViperCloudDestination

        promoted = execution.promote_run_to_cloud(
            root,
            candidate.path,
            ViperCloudDestination(owner="pvd232", workspace="rico_rebuild"),
        )
        result["cloud_run"] = promoted.model_dump(mode="json")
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
    parser.add_argument("--family-mode", choices=("mil", "three-source"), default="mil")
    parser.add_argument("--publish-cloud", action="store_true")
    args = parser.parse_args()
    execute(
        args.root,
        args.input_dir,
        args.experiment_id,
        preset=args.preset,
        seed=args.seed,
        confirm=not args.candidate_only,
        family_prior_dir=args.family_prior_dir,
        family_mode=args.family_mode,
        publish_cloud=args.publish_cloud,
    )


if __name__ == "__main__":
    main()
