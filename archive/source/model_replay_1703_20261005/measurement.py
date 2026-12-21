"""Stage measurement driver for the October 5 VIPER environment."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, TypeVar

import torch
from pydantic import BaseModel, ConfigDict
from viper.config import Config, EmbedConfig
from viper.stages import StageContext

from rico.domain.mil.serialization import file_sha256, seed_all
from rico.stages.hopfield.config import HopfieldEvalConfig, HopfieldTrainConfig
from rico.stages.hopfield.inference import (
    donor_memory,
    encode_queries,
    evaluate_hopfield,
)
from rico.stages.hopfield.training import train_encoder
from rico.stages.mil.config import MILTrainConfig, ResponseEvalConfig
from rico.stages.mil.evaluation import evaluate_response
from rico.stages.mil.training import train_mil

ConfigT = TypeVar("ConfigT", bound=Config)


class FileInput(BaseModel):
    """One immutable file read by a measurement."""

    model_config = ConfigDict(extra="forbid")
    path: Path
    sha256: str


class MetricInput(BaseModel):
    """Explicit callable discovery within the measured source revision."""

    path: Path
    symbol: str


class Request(BaseModel):
    """Source, inputs, settings, and destination for one model measurement."""

    model_config = ConfigDict(extra="forbid")
    family: str
    mode: str
    source_commit: str
    source_root: Path
    source_files: dict[str, str]
    run_id: str
    run_root: Path
    inputs: dict[str, FileInput]
    configuration: dict[str, Any]
    metrics: dict[str, MetricInput]


def context(
    request: Request,
    stage: str,
    config: ConfigT,
    inputs: dict[str, Path],
    outputs: dict[str, str],
    *,
    training: bool = False,
) -> StageContext[ConfigT]:
    """Bind native stages to separate output paths and Viper metric sinks."""
    paths = {
        name: request.run_root / "artifacts" / stage / name / filename
        for name, filename in outputs.items()
    }
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(path)
    metrics = {}
    if training:
        # Only the original training driver needs these legacy VIPER objects.
        # Comparing saved arrays requires no training context.
        from viper.config import MetricConfig
        from viper.metrics import (
            MeasurementSink,
            MetricContext,
            MetricHandle,
            load_metric,
        )

        for name, metric in request.metrics.items():
            metrics[name] = MetricHandle(
                load_metric(metric.path, metric.symbol),
                MeasurementSink(
                    request.run_root
                    / "attempts/1/measurements"
                    / f"{stage}.{name}.jsonl",
                    run_id=request.run_id,
                    attempt_id=1,
                    stage_id=stage,
                    metric_id=name,
                ),
                MetricContext(config=MetricConfig()),
            )
    return StageContext(
        run_id=request.run_id,
        attempt_id=1,
        stage_id=stage,
        config=config,
        inputs=inputs,
        outputs=paths,
        metrics=metrics,
        numpy_generators={},
    )


def replay(request: Request, model: Path) -> list[Path]:
    """Exercise strict checkpoint loading, encoding, decoding, and split checks."""
    inputs = {name: value.path for name, value in request.inputs.items()}
    outputs = []
    if request.family == "hopfield":
        memory = context(
            request,
            "donor_memory",
            EmbedConfig(),
            {name: inputs[name] for name in ("fit_data", "keys")} | {"model": model},
            {"memory": "memory.pt"},
        )
        donor_memory(memory)
        query = context(
            request,
            "encode_queries",
            EmbedConfig(),
            {"queries": inputs["queries"], "model": model},
            {"encoded_queries": "queries.pt"},
        )
        encode_queries(query)
        inputs |= dict(memory.outputs) | dict(query.outputs)
    for split in ("tune", "hold"):
        stage = "evaluate_" + split
        evaluation_inputs = inputs | {
            "model": model,
            "test": inputs[split + "_membership"],
            "scoring_truth": inputs[split + "_truth"],
        }
        if request.family == "mil":
            evaluation = context(
                request,
                stage,
                ResponseEvalConfig(split=split),
                evaluation_inputs,
                {"predictions": "predictions.npz"},
            )
            evaluate_response(evaluation)
        else:
            hopfield_evaluation = context(
                request,
                stage,
                HopfieldEvalConfig(split=split),
                evaluation_inputs,
                {"predictions": "predictions.npz"},
            )
            evaluate_hopfield(hopfield_evaluation)
        outputs.append(
            request.run_root / "artifacts" / stage / "predictions/predictions.npz"
        )
    return outputs


def verify_request(request: Request) -> None:
    """Reject changed source files, tensor inputs, or a foreign imported package."""
    if request.family not in ("mil", "hopfield") or request.mode not in (
        "replay",
        "train",
    ):
        raise ValueError("Unknown model family or measurement mode")
    for path, expected in request.source_files.items():
        if file_sha256(request.source_root / path) != expected:
            raise ValueError("Source changed: " + path)
    active_source = Path(evaluate_response.__code__.co_filename).resolve()
    if not active_source.is_relative_to(request.source_root.resolve()):
        raise ValueError("Loaded model code belongs to another source revision")
    for name, value in request.inputs.items():
        if file_sha256(value.path) != value.sha256:
            raise ValueError("Input changed: " + name)


def measure(request_path: Path) -> None:
    """Verify identities before compute and save an output inventory afterward."""
    request = Request.model_validate_json(request_path.read_text())
    verify_request(request)
    request.run_root.mkdir(parents=True, exist_ok=True)
    binding = request.run_root / "request.json"
    if binding.exists():
        raise FileExistsError(binding)
    binding.write_text(request.model_dump_json(indent=2) + "\n")
    runtime = dict(
        python=sys.version,
        executable=sys.executable,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),
        cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    )
    (request.run_root / "runtime.json").write_text(json.dumps(runtime, indent=2) + "\n")
    inputs = {name: value.path for name, value in request.inputs.items()}
    model = inputs.get("model")
    seed_all(int(request.configuration["seed"]))
    if request.mode == "train":
        if request.family == "mil":
            training = context(
                request,
                "train_mil",
                MILTrainConfig(**request.configuration),
                inputs,
                dict(
                    model="model.pt",
                    selection_predictions="tune_predictions.npz",
                    training_snapshot="snapshot.pt",
                    resume_state="resume.pt",
                    training_record="training.json",
                ),
                training=True,
            )
            train_mil(training)
            model = training.outputs["model"]
        else:
            hopfield_training = context(
                request,
                "train_hopfield",
                HopfieldTrainConfig(**request.configuration),
                inputs,
                dict(
                    model="model.pt",
                    resume_state="resume.pt",
                    predictions="tune_predictions.npz",
                    selection="selection.json",
                ),
                training=True,
            )
            train_encoder(hopfield_training)
            model = hopfield_training.outputs["model"]
    if model is None:
        raise ValueError("Replay requires a checkpoint")
    replay(request, model)
    files = {
        str(path.relative_to(request.run_root)): dict(
            sha256=file_sha256(path), bytes=path.stat().st_size
        )
        for path in sorted(request.run_root.rglob("*"))
        if path.is_file()
    }
    (request.run_root / "completed.json").write_text(json.dumps(files, indent=2) + "\n")
