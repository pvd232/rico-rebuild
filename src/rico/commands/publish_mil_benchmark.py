"""Train and independently benchmark MIL from download-rooted dataset artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from viper import execution
from viper.authoring import plan
from viper.references import GitFileRef
from viper.runtime import CUDAComputeSpec, LocalEnvSpec, observe_python_env

from rico.commands.acquire_model_inputs import acquire_model_inputs, load_model_inputs
from rico.plans.mil import declare_mil
from rico.repository import git_source_environment, read_git_source
from rico.stages.mil import (
    MILTrainConfig,
)


def execute(
    root: Path,
    sources: Path,
    experiment_id: str,
    *,
    propagation_depth: int = 0,
    confirm: bool = True,
    train_config: MILTrainConfig | None = None,
    model_inputs: Path | None = None,
) -> dict[str, object]:
    if propagation_depth != 0:
        raise ValueError("MIL uses direct process activities with propagation depth 0")
    train_config = train_config or MILTrainConfig(propagation_depth=propagation_depth)
    propagation_depth = train_config.propagation_depth
    root = root.resolve()
    source = read_git_source(root)
    environment = LocalEnvSpec(
        compute=CUDAComputeSpec(model="NVIDIA L4", count=1),
        lockfile=GitFileRef(
            repository=source.repository, commit=source.commit, path="pyproject.toml"
        ),
        python_env=observe_python_env(),
    )

    acquired = (
        load_model_inputs(root / model_inputs, "mil")
        if model_inputs is not None
        else acquire_model_inputs(
            root, "mil", experiment_id + "_inputs", sources, seed=train_config.seed
        )
    )
    inputs = {
        name: acquired[name]
        for name in (
            "response_data",
            "dependency",
            "cell_pool",
            "manifest",
            "tune_truth",
        )
    }
    annotation_inputs = (
        {name: acquired[name] for name in ("catalog", "memberships")}
        if model_inputs is None
        else None
    )
    study, specification = declare_mil(
        experiment_id,
        inputs,
        acquired["benchmark_split"],
        acquired["benchmark_truth"],
        train_config,
        annotation_inputs=annotation_inputs,
    )
    with git_source_environment(source):
        candidate = execution.run(
            plan(
                experiment=study,
                source=source,
                env=environment,
                benchmark=specification,
            ),
            repository_root=root,
        )
    assert candidate.status == "succeeded", candidate.status
    with git_source_environment(source):
        confirmation = (
            execution.benchmark(
                root, candidate.path, root / "benchmarks" / f"{experiment_id}.spec.yaml"
            )
            if confirm
            else None
        )
    result: dict[str, object] = dict(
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
    (candidate.path.parent / "publication.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result, indent=2), flush=True)
    if confirmation is not None and confirmation.status != "verified":
        raise RuntimeError(
            "VIPER benchmark parity failed; retain evidence for diagnosis"
        )
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--sources", type=Path, default=Path("configs/inputs/mil.json"))
    p.add_argument(
        "--model-inputs",
        type=Path,
        help="Reuse model_inputs.json from completed acquisition",
    )
    p.add_argument("--experiment-id", default="mil_components")
    p.add_argument("--propagation-depth", type=int, choices=(0,), default=0)
    p.add_argument(
        "--config",
        type=Path,
        default=Path("configs/shared_program_modern_baseline.json"),
        help="JSON MILTrainConfig for one declared ablation",
    )
    p.add_argument(
        "--candidate-only",
        action="store_true",
        help="Run one VIPER candidate without independent confirmation",
    )
    a = p.parse_args()
    execute(
        a.root,
        a.sources,
        a.experiment_id,
        propagation_depth=a.propagation_depth,
        confirm=not a.candidate_only,
        model_inputs=a.model_inputs,
        train_config=MILTrainConfig(**json.loads(a.config.read_text()))
        if a.config
        else None,
    )


if __name__ == "__main__":
    main()
