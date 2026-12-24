"""Run source reconstruction, optional training, checkpoint prediction and CPU scoring."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator
from viper import execution
from viper.artifacts import artifact

from rico.commands import (
    publish_hopfield_benchmark,
    publish_mil_benchmark,
    registered_mil,
)
from rico.commands.model_prediction import evaluate, predict, smoke
from rico.commands.rebuild_models import ReconstructionConfig, build_inputs
from rico.files import write_json_atomic
from rico.plans.model_inputs import ModelName, read_references
from rico.stages.hopfield.config import HopfieldTrainConfig
from rico.stages.mil.config import MILTrainConfig


def inference_index(
    root: Path, model: ModelName, candidate: Path, inputs: Path
) -> dict[str, Any]:
    """Confirm the selected checkpoint and retain its exact VIPER output reference.

    Hopfield prepares its FIT values, keys and queries in the checkpoint run.
    MIL reads the same response data and manifest used to fit its predictor.
    """
    confirmation = execution.benchmark(candidate, root=root)
    if confirmation.status not in ("verified", "passed"):
        raise RuntimeError(f"Independent benchmark failed for {candidate}")
    checkpoint = artifact(
        confirmation.record.run, root=root, benchmark_result=confirmation.reference
    )
    records = {"checkpoint": checkpoint.pointer}
    if model == "mil":
        sources = read_references(inputs)
        records.update({key: sources[key] for key in ("response_data", "manifest")})
    return {
        "model": model,
        "artifacts": {
            name: ref.model_dump(mode="json") for name, ref in records.items()
        },
        "status": confirmation.status,
    }


class TrainingStudy(BaseModel):
    """Seeds and changes to the training settings named by each model file."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    reconstruction: ReconstructionConfig = Field(
        default_factory=ReconstructionConfig,
        description="Control subtraction, response projections and gene priors shared by both models.",
    )
    mil_seeds: tuple[int, ...] = Field(
        default=(123464,),
        min_length=1,
        description="Independent teacher and predictor fits.",
    )
    hopfield_seeds: tuple[int, ...] = Field(
        default=(123457, 123458, 123459),
        min_length=1,
        description="Independent shared encoder fits.",
    )
    mil: dict[str, JsonValue] = Field(
        default_factory=dict,
        description="MIL settings that replace values in the referenced recipe.",
    )
    hopfield: dict[str, JsonValue] = Field(
        default_factory=dict,
        description="Hopfield settings that replace values in the referenced recipe.",
    )

    @model_validator(mode="after")
    def check_seeds(self) -> Self:
        """Each seed owns one result file within its model."""
        for seeds in (self.mil_seeds, self.hopfield_seeds):
            if min(seeds) < 0 or len(set(seeds)) != len(seeds):
                raise ValueError("Choose unique nonnegative seeds for each model")
        if "seed" in self.mil or "seed" in self.hopfield:
            raise ValueError("Set mil_seeds or hopfield_seeds to select replicates")
        return self


PAPER_ABLATIONS = (
    "global",
    "unwhitened",
    "epsilon_half",
    "kl_only",
    "equal_gradient",
    "mse_only",
    "restricted_retrieval",
    "all_cells",
)


def paper_ablation(root: Path, name: str, model: str) -> TrainingStudy:
    """Change one choice in the paper recipe, keeping the same seeds and evaluation.

    The loss comparisons replace both the objective and its fixed coefficient.
    Disabling whitening applies only to transport, leaving clustering unchanged.
    """
    study = json.loads((root / "configs/studies/paper.json").read_bytes())
    reconstruction = study["reconstruction"]
    if name == "global":
        reconstruction["subtraction"] = "global"
    elif name == "unwhitened":
        reconstruction["transport"]["whiten"] = False
    elif name == "epsilon_half":
        reconstruction["transport"]["epsilon"] = 0.5
    elif name == "all_cells" and model == "mil":
        study["mil"] = {"teacher": {"sampling": "all"}}
    elif name == "restricted_retrieval" and model == "hopfield":
        study["hopfield"]["donor_grid"] = "restricted"
    elif name in ("kl_only", "equal_gradient", "mse_only") and model == "hopfield":
        study["hopfield"]["objective"] = name
        del study["hopfield"]["fixed_mse_weight"]
    else:
        raise ValueError(f"Ablation {name} does not apply to model selection {model}")
    return TrainingStudy.model_validate(study)


def training_settings(
    root: Path, model: ModelName, study: TrainingStudy
) -> tuple[str, list[MILTrainConfig | HopfieldTrainConfig]]:
    """Resolve every seed against the original recipe before any fit starts."""
    pointer_name = "direct_mil" if model == "mil" else "asymmetric_hopfield"
    pointer = json.loads((root / "models" / (pointer_name + ".json")).read_bytes())
    # Paper reconstruction owns a separate, independently certified training recipe.
    source = pointer.get("paper_configuration", pointer["configuration"])
    settings = json.loads((root / source).read_bytes())[model + "_config"]
    seeds = study.mil_seeds if model == "mil" else study.hopfield_seeds
    overrides = study.mil if model == "mil" else study.hopfield
    schema = MILTrainConfig if model == "mil" else HopfieldTrainConfig
    recipes: list[MILTrainConfig | HopfieldTrainConfig] = []
    for seed in seeds:
        config = schema.model_validate(
            {**settings, **overrides, "seed": seed}, extra="forbid"
        )
        if isinstance(config, HopfieldTrainConfig):
            key = config.keys.dimensions
            if study.reconstruction.geometry.family_width not in (key, 2 * key):
                raise ValueError(
                    "Family coordinates must fill one or two Hopfield key blocks"
                )
        recipes.append(config)
    return source, recipes


def _train(
    root: Path,
    directory: Path,
    model: ModelName,
    inputs: Path,
    study: TrainingStudy = TrainingStudy(),
) -> list[dict[str, Any]]:
    """Retain each seed with its input references and effective settings."""
    source, recipes = training_settings(root, model, study)
    results = []
    for config in recipes:
        seed = config.seed
        name = f"{directory.name}_{model}_{seed}"
        record = directory / "records" / f"{model}_{seed}.json"
        signature = {
            "inputs": json.loads(inputs.read_bytes()),
            "configuration": source,
            "config": config.model_dump(mode="json"),
        }
        completed: dict[str, Any]
        if record.exists():
            completed = json.loads(record.read_bytes())
            if completed["signature"] != signature:
                raise ValueError(f"Training settings changed for {model}/{seed}")
        else:
            if isinstance(config, MILTrainConfig):
                result = publish_mil_benchmark.execute(
                    root,
                    name,
                    model_inputs=inputs,
                    confirm=False,
                    train_config=config,
                )
            else:
                result = publish_hopfield_benchmark.execute(
                    root,
                    name,
                    seed=seed,
                    model_inputs=inputs,
                    confirm=False,
                    training_config=config,
                )
            result["candidate"] = str(
                (root / str(result["candidate"])).relative_to(root)
            )
            completed = {"signature": signature, "result": result}
            write_json_atomic(record, completed)
        inference = directory / "records" / f"{model}_{seed}_inference.json"
        # A failure during confirmation or indexing can be retried without fitting.
        if "index" not in completed:
            completed["index"] = inference_index(
                root, model, Path(completed["result"]["candidate"]), inputs
            )
            write_json_atomic(record, completed)
        index = completed["index"]
        write_json_atomic(inference, index)
        results.append(
            {
                **completed["result"],
                "status": index["status"],
                "confirmation": index["artifacts"]["checkpoint"]["benchmark_result"],
                "independently_verified": True,
                "inference": str(inference),
            }
        )
    return results


def selected_models(model: str) -> tuple[ModelName, ...]:
    """Choose which training datasets the reconstruction must produce."""
    if model == "both":
        return ("mil", "hopfield")
    if model == "mil":
        return ("mil",)
    if model == "hopfield":
        return ("hopfield",)
    raise ValueError("Expected mil, hopfield or both")


def run(
    root: Path,
    run_id: str,
    model: str = "both",
    *,
    train: bool = False,
    resume: bool = False,
    refit_control_programs: bool = False,
    study: TrainingStudy | None = None,
) -> Path:
    """Build source-backed datasets and train only when explicitly requested."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", run_id):
        raise ValueError(
            "Run ID must contain 1-64 letters, digits, underscores or hyphens"
        )
    root = root.resolve()
    if study is None:
        study = TrainingStudy.model_validate_json(
            (root / "configs/studies/paper.json").read_bytes(), extra="forbid"
        )
    directory = root / "experiments" / run_id
    if directory.exists() and not resume:
        raise ValueError("Run already exists; use --resume or a new run ID")
    models = selected_models(model)
    if train:
        for name in models:
            training_settings(root, name, study)
    inputs = build_inputs(
        root,
        run_id,
        models=models,
        refit_control_programs=refit_control_programs,
        settings=study.reconstruction,
    )
    summary = directory / "pipeline.json"
    result: dict[str, Any] = (
        json.loads(summary.read_bytes()) if summary.exists() else {}
    )
    result.setdefault("model_inputs", {}).update(
        {name: str(inputs[name]) for name in models}
    )
    if train:
        for name in models:
            finished = _train(root, directory, name, inputs[name], study)
            previous = {item["inference"]: item for item in result.get(name, [])}
            previous.update({item["inference"]: item for item in finished})
            result[name] = list(previous.values())
    write_json_atomic(summary, result)
    return summary


def main() -> None:
    """Expose reconstruction, explicit training, prediction, evaluation and CPU smoke checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    commands = parser.add_subparsers(dest="command", required=True)
    reconstruction = commands.add_parser(
        "run", help="Rebuild inputs; --train also fits new model weights"
    )
    reconstruction.add_argument(
        "--model", choices=("mil", "hopfield", "both"), default="both"
    )
    reconstruction.add_argument("--run-id", required=True)
    reconstruction.add_argument("--train", action="store_true")
    recipe = reconstruction.add_mutually_exclusive_group()
    recipe.add_argument("--ablation", choices=PAPER_ABLATIONS)
    recipe.add_argument(
        "--study",
        type=Path,
        help="Study JSON (default: configs/studies/paper.json in the workspace)",
    )
    reconstruction.add_argument("--resume", action="store_true")
    reconstruction.add_argument("--refit-control-programs", action="store_true")
    acquisition = commands.add_parser(
        "fetch", help="Fetch the registered G inference files"
    )
    acquisition.add_argument(
        "--reference", action="store_true", help="Include smoke-test predictions"
    )
    inference = commands.add_parser(
        "predict",
        help="Predict with production G or an explicit confirmed inference index",
    )
    selection = inference.add_mutually_exclusive_group()
    selection.add_argument(
        "--seed", type=int, help="Registered G seed (default: release canonical seed)"
    )
    selection.add_argument(
        "--run",
        type=Path,
        help="Generated <model>_<seed>_inference.json (default: registered G)",
    )
    inference.add_argument("--output", type=Path, required=True)
    inference.add_argument("--split", choices=("tune", "hold"), default="hold")
    scoring = commands.add_parser("evaluate", help="Score saved predictions on CPU")
    scoring.add_argument("--predictions", type=Path, required=True)
    scoring.add_argument("--truth", type=Path)
    inspection = commands.add_parser(
        "smoke",
        help="Replay G on the reference GPU or check saved Hopfield scores on CPU",
    )
    inspection.add_argument(
        "--model", choices=("mil", "hopfield", "both"), default="both"
    )
    inspection.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "run":
        study = None
        if args.study:
            study = TrainingStudy.model_validate_json(
                args.study.read_bytes(), extra="forbid"
            )
        elif args.ablation:
            study = paper_ablation(args.root, args.ablation, args.model)
        print(
            run(
                args.root,
                args.run_id,
                args.model,
                train=args.train,
                study=study,
                resume=args.resume,
                refit_control_programs=args.refit_control_programs,
            )
        )
    elif args.command == "fetch":
        registered_mil.fetch_release(args.root, reference=args.reference)
    elif args.command == "predict":
        if args.run is None:
            print(
                registered_mil.predict_registered(
                    args.root, args.output, args.split, args.seed
                )
            )
        else:
            print(predict(args.run, args.output, args.split, root=args.root))
    elif args.command == "evaluate":
        print(json.dumps({"pearson_delta": evaluate(args.predictions, args.truth)}))
    else:
        models = selected_models(args.model)
        report = smoke(args.root.resolve(), models)
        if args.output:
            write_json_atomic(args.output, report)
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
