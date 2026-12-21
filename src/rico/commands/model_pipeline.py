"""Run source reconstruction, optional training, checkpoint prediction and CPU scoring."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from rico.commands import publish_hopfield_benchmark, publish_mil_benchmark
from rico.commands.model_prediction import evaluate, predict, smoke
from rico.commands.rebuild_models import ReconstructionConfig, build_inputs
from rico.domain.mil.serialization import file_sha256
from rico.files import write_json_atomic
from rico.plans.model_inputs import ModelName, read_references
from rico.stages.hopfield.config import HopfieldTrainConfig
from rico.stages.mil.config import MILTrainConfig


def _one_file(directory: Path) -> Path:
    """Require one declared artifact file rather than guessing among candidates."""
    files = [path for path in directory.rglob("*") if path.is_file()]
    if len(files) != 1:
        raise ValueError(
            f"Expected one artifact file under {directory}; found {len(files)}"
        )
    return files[0].resolve()


def inference_index(
    root: Path, model: ModelName, candidate: Path, inputs: Path
) -> dict[str, Any]:
    """Locate native outputs needed to reload a checkpoint in another process."""
    run = (root / candidate).parent
    if model == "mil":
        checkpoint = _one_file(run / "artifacts/train_shared_program/model")
        references = read_references(inputs)
        files = {}
        for name in ("response_data", "manifest"):
            ref = references[name]
            producer = (root / str(ref.run.stored_at.path)).parent
            files[name] = str(
                _one_file(
                    producer
                    / "artifacts"
                    / ref.artifact.stage_id
                    / ref.artifact.artifact_name
                )
            )
    else:
        checkpoint = _one_file(run / "artifacts/train_hopfield/model")
        files = {
            "fit_data": str(_one_file(run / "artifacts/hopfield_inputs/fit_data")),
            "queries": str(_one_file(run / "artifacts/hopfield_inputs/queries")),
            "keys": str(_one_file(run / "artifacts/donor_key_geometry/keys")),
        }
    return {
        "model": model,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": file_sha256(checkpoint),
        "files": files,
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


def training_settings(
    root: Path, model: ModelName, study: TrainingStudy
) -> tuple[str, list[MILTrainConfig | HopfieldTrainConfig]]:
    """Resolve every seed against the original recipe before any fit starts."""
    pointer_name = "direct_mil" if model == "mil" else "asymmetric_hopfield"
    pointer = json.loads((root / "models" / (pointer_name + ".json")).read_bytes())
    source = pointer["configuration"]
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
            completed = {"signature": signature, "result": result}
            write_json_atomic(record, completed)
        inference = directory / "records" / f"{model}_{seed}_inference.json"
        write_json_atomic(
            inference,
            inference_index(
                root, model, Path(completed["result"]["candidate"]), inputs
            ),
        )
        results.append({**completed["result"], "inference": str(inference)})
    return results


def run(
    root: Path,
    run_id: str,
    model: str = "both",
    *,
    train: bool = False,
    resume: bool = False,
    refit_control_programs: bool = False,
    study: TrainingStudy = TrainingStudy(),
) -> Path:
    """Build source-backed datasets and train only when explicitly requested."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", run_id):
        raise ValueError(
            "Run ID must contain 1-64 letters, digits, underscores or hyphens"
        )
    root = root.resolve()
    directory = root / "experiments" / run_id
    if directory.exists() and not resume:
        raise ValueError("Run already exists; use --resume or a new run ID")
    if model not in {"mil", "hopfield", "both"}:
        raise ValueError("Expected mil, hopfield or both")
    models: tuple[ModelName, ...] = ("mil", "hopfield")
    if model == "mil":
        models = ("mil",)
    elif model == "hopfield":
        models = ("hopfield",)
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
    result: dict[str, Any] = {
        "model_inputs": {name: str(inputs[name]) for name in models}
    }
    write_json_atomic(directory / "pipeline.json", result)
    if train:
        for name in models:
            result[name] = _train(root, directory, name, inputs[name], study)
            write_json_atomic(directory / "pipeline.json", result)
    return directory / "pipeline.json"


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
    reconstruction.add_argument(
        "--study",
        type=Path,
        help="JSON reconstruction settings, seed lists and model overrides",
    )
    reconstruction.add_argument("--resume", action="store_true")
    reconstruction.add_argument("--refit-control-programs", action="store_true")
    inference = commands.add_parser(
        "predict", help="Reload one saved checkpoint using its inference index"
    )
    inference.add_argument(
        "--run",
        type=Path,
        required=True,
        help="Generated <model>_<seed>_inference.json",
    )
    inference.add_argument("--output", type=Path, required=True)
    inference.add_argument("--split", choices=("tune", "hold"), default="hold")
    scoring = commands.add_parser("evaluate", help="Score saved predictions on CPU")
    scoring.add_argument("--predictions", type=Path, required=True)
    scoring.add_argument("--truth", type=Path)
    inspection = commands.add_parser(
        "smoke", help="Check the frozen checkpoints and re-score saved outputs on CPU"
    )
    inspection.add_argument(
        "--model", choices=("mil", "hopfield", "both"), default="both"
    )
    inspection.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "run":
        print(
            run(
                args.root,
                args.run_id,
                args.model,
                train=args.train,
                study=TrainingStudy.model_validate_json(
                    args.study.read_bytes(), extra="forbid"
                )
                if args.study
                else TrainingStudy(),
                resume=args.resume,
                refit_control_programs=args.refit_control_programs,
            )
        )
    elif args.command == "predict":
        print(predict(args.run, args.output, args.split))
    elif args.command == "evaluate":
        print(json.dumps({"pearson_delta": evaluate(args.predictions, args.truth)}))
    else:
        models = ("mil", "hopfield") if args.model == "both" else (args.model,)
        report = smoke(args.root.resolve(), models)
        if args.output:
            write_json_atomic(args.output, report)
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
