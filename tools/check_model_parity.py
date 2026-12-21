"""Measure native model stages once, then compare their retained outputs.

Run the same driver in separate processes with each revision's ``src`` on
PYTHONPATH. Metric files are explicit Viper callable-discovery inputs. Requests
bind every tensor input and every source file by SHA-256 before execution.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict
from viper.config import Config, EmbedConfig
from viper.stages import StageContext

from rico.domain.mil.serialization import file_sha256, seed_all
from rico.metrics.pearson import pearson_delta_torch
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


def compare_arrays(left: Path, right: Path) -> dict[str, Any]:
    """Compare predictions only when both files name the same genes and perturbations."""
    with (
        np.load(left, allow_pickle=False) as a,
        np.load(right, allow_pickle=False) as b,
    ):
        for key in ("target", "perts", "genes"):
            np.testing.assert_array_equal(a[key], b[key], err_msg=key)
        target = a["target"]
        if not np.isfinite(target).all():
            raise ValueError("Targets must be finite")
        if a["prediction"].shape != b["prediction"].shape:
            raise ValueError("Prediction axes differ")
        x, y = a["prediction"], b["prediction"]
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise ValueError("Predictions must be finite")
        error = x.astype(np.float64) - y.astype(np.float64)
        scores = [pearson_delta_torch(value, target, device="cpu") for value in (x, y)]
        return dict(
            shape=list(x.shape),
            exact=np.array_equal(x, y),
            max_absolute_error=float(np.abs(error).max()),
            rmse=float(np.sqrt(np.square(error).mean())),
            reference_pearson=scores[0],
            candidate_pearson=scores[1],
            reference_sha256=file_sha256(left),
            candidate_sha256=file_sha256(right),
        )


def compare_tensors(
    left: torch.Tensor, right: torch.Tensor, path: str
) -> dict[str, Any]:
    """Record shape, dtype, finiteness, and numerical differences for one tensor."""
    finite = bool(torch.isfinite(left).all() & torch.isfinite(right).all())
    equal = finite and left.dtype == right.dtype and torch.equal(left, right)
    differences = []
    if not equal:
        difference: dict[str, Any] = dict(
            path=path,
            left_shape=list(left.shape),
            right_shape=list(right.shape),
            left_dtype=str(left.dtype),
            right_dtype=str(right.dtype),
            finite=finite,
        )
        if left.shape == right.shape and finite:
            error = left.to(torch.float64) - right.to(torch.float64)
            difference["max_absolute_error"] = (
                float(error.abs().max()) if error.numel() else 0.0
            )
            difference["rmse"] = (
                float(error.square().mean().sqrt()) if error.numel() else 0.0
            )
        differences.append(difference)
    return dict(tensors=1, exact=equal, differences=differences)


def compare_values(left: object, right: object, path: str = "root") -> dict[str, Any]:
    """Compare unordered mapping keys and every tensor, sequence, and scalar."""
    result: dict[str, Any] = dict(tensors=0, exact=True, differences=[])
    if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
        return compare_tensors(left, right, path)
    if isinstance(left, dict) and isinstance(right, dict):
        if set(left) != set(right):
            result["differences"].append(
                dict(
                    path=path,
                    left_only=sorted(set(left) - set(right), key=str),
                    right_only=sorted(set(right) - set(left), key=str),
                )
            )
        for key in sorted(set(left) & set(right), key=str):
            child = compare_values(left[key], right[key], f"{path}.{key}")
            result["tensors"] += child["tensors"]
            result["differences"].extend(child["differences"])
    elif isinstance(left, (tuple, list)) and isinstance(right, (tuple, list)):
        if len(left) != len(right):
            result["differences"].append(
                dict(path=path, left_length=len(left), right_length=len(right))
            )
        for index, (a, b) in enumerate(zip(left, right)):
            child = compare_values(a, b, f"{path}[{index}]")
            result["tensors"] += child["tensors"]
            result["differences"].extend(child["differences"])
    elif left != right:
        result["differences"].append(dict(path=path, left=left, right=right))
    result["exact"] = not result["differences"]
    return result


def compare_states(left: Path, right: Path, key: str | None) -> dict[str, Any]:
    """Compare saved model or optimizer states without model execution."""
    a = torch.load(left, map_location="cpu", weights_only=True)
    b = torch.load(right, map_location="cpu", weights_only=True)
    if key is not None:
        a, b = a[key], b[key]
    return compare_values(a, b)


def main() -> None:
    """Run a measurement or an offline prediction comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    measurement = commands.add_parser("measure")
    measurement.add_argument("request", type=Path)
    comparison = commands.add_parser("compare")
    comparison.add_argument("reference", type=Path)
    comparison.add_argument("candidate", type=Path)
    comparison.add_argument("output", type=Path)
    states = commands.add_parser("compare-states")
    states.add_argument("reference", type=Path)
    states.add_argument("candidate", type=Path)
    states.add_argument("output", type=Path)
    states.add_argument("--key")
    args = parser.parse_args()
    if args.command == "measure":
        measure(args.request)
    else:
        result = (
            compare_arrays(args.reference, args.candidate)
            if args.command == "compare"
            else compare_states(args.reference, args.candidate, args.key)
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result))


if __name__ == "__main__":
    main()
