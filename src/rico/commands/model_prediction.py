"""Reload existing model weights for prediction and score saved arrays on CPU."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from viper.artifact_values import ArtifactPointer
from viper.artifacts import artifact, artifact_reference

from rico.domain.hopfield.asymmetric.retrieval import calibrated_weights, views
from rico.domain.hopfield.model import configure_reproducible_torch, restore_encoder
from rico.domain.mil.config import ModelConfig
from rico.domain.mil.inference import TEMPERATURE_MULTIPLIER, predict_split
from rico.domain.mil.inputs import load_response_data, read_manifest
from rico.domain.mil.model import construct_model
from rico.domain.mil.serialization import file_sha256, load_tensor_file, seed_all
from rico.files import FileSource
from rico.metrics.pearson import pearson_delta_torch


def mil_prediction(
    checkpoint: FileSource, files: Mapping[str, FileSource], split: str
) -> dict[str, np.ndarray]:
    """Use the evaluation stage's strict MIL reload and prediction operations."""
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    manifest = read_manifest(files["manifest"])
    data = load_response_data(files["response_data"], manifest)
    saved = load_tensor_file(checkpoint, device="cuda")
    if saved["schema_version"] != 3 or saved["input_manifest_sha256"] != file_sha256(
        files["manifest"]
    ):
        raise ValueError("Model and declared prepared inputs differ")
    seed_all(saved["seed"])
    env = data.environment(saved["dependency"])
    multiplier = saved.get("gene_temperature_multiplier", TEMPERATURE_MULTIPLIER)
    model, _ = construct_model(
        data,
        env,
        saved["seed"],
        saved["program_rank"],
        saved["propagation_depth"],
        ModelConfig(**saved["architecture"]),
        gene_temperature_multiplier=multiplier,
    )
    model.load_state_dict(saved["model"], strict=True)
    return {
        "prediction": predict_split(
            model, env, split, gene_temperature_multiplier=multiplier
        )
        .cpu()
        .numpy(),
        "perts": np.asarray(data.perturbations[split]).astype(str),
        "genes": np.asarray(data.gene_ids).astype(str),
    }


def hopfield_prediction(
    checkpoint: FileSource, files: Mapping[str, FileSource], split: str
) -> dict[str, np.ndarray]:
    """Weight measured FIT responses by similarity to the selected gene queries."""
    configure_reproducible_torch(123457, torch.device("cuda"))
    saved = load_tensor_file(checkpoint, device="cuda")
    model, layout = restore_encoder(saved, "cuda")
    data = load_tensor_file(files["fit_data"], device="cuda")
    queries = load_tensor_file(files["queries"], device="cuda")
    key = load_tensor_file(files["keys"], device="cuda")["key"]
    with torch.no_grad():
        donors = model(
            layout.response(key) if layout else views(torch.zeros_like(key), key)
        )
        family = queries["family_" + split]
        query = model(layout.query(family) if layout else views(family))
        weights = calibrated_weights(query @ donors.T, saved["policy"])
        prediction = (
            (weights @ data["values"] + queries["shift_" + split]).cpu().numpy()
        )
    return {
        "prediction": prediction,
        "perts": np.asarray(queries["ids_" + split]).astype(str),
        "genes": np.asarray(queries["gene_ids"]).astype(str),
    }


def predict(
    index: Path, output: Path, split: str = "hold", *, root: Path | None = None
) -> Path:
    """Read the confirmed model and its inputs without opening scoring truth."""
    if output.exists():
        raise FileExistsError(output)
    settings = json.loads(index.read_bytes())
    model = settings["model"]
    refs = {
        name: ArtifactPointer.model_validate(value)
        for name, value in settings["artifacts"].items()
    }
    ref = refs.pop("checkpoint")
    stage = {"mil": "train_shared_program", "hopfield": "train_hopfield"}[model]
    if (
        ref.benchmark_result is None
        or ref.artifact.stage_id != stage
        or ref.artifact.artifact_name != "model"
    ):
        raise ValueError("Expected a confirmed checkpoint for the selected model")
    checkpoint = artifact(ref, root=root)
    digest = artifact_reference(
        ref.run, ref.artifact, root=root, benchmark_result=ref.benchmark_result
    ).sha256
    if model == "mil":
        files = {
            name: artifact(refs[name], root=root)
            for name in ("response_data", "manifest")
        }
        arrays = mil_prediction(checkpoint, files, split)
    else:
        # All three outputs must belong to this exact run, even when another
        # seed has the same gene axes and tensor shapes.
        files = {
            "fit_data": artifact(
                ref.run, "fit_data", stage="hopfield_inputs", root=root
            ),
            "queries": artifact(ref.run, "queries", stage="hopfield_inputs", root=root),
            "keys": artifact(ref.run, "keys", stage="donor_key_geometry", root=root),
        }
        arrays = hopfield_prediction(checkpoint, files, split)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as destination:
        np.savez_compressed(
            destination,
            prediction=arrays["prediction"],
            perts=arrays["perts"],
            genes=arrays["genes"],
            split=split,
            checkpoint_sha256=digest,
        )
    return output


def evaluate(predictions: Path, truth: Path | None = None) -> float:
    """Check named axes and compute the official score from saved arrays on CPU."""
    with np.load(predictions, allow_pickle=False) as arrays:
        prediction = arrays["prediction"]
        if truth is None:
            target = arrays["target"]
        else:
            with np.load(truth, allow_pickle=False) as expected:
                np.testing.assert_array_equal(
                    arrays["perts"].astype(str), expected["perts"].astype(str)
                )
                gene_axis = (
                    "genes" if "genes" in expected.files else "response_gene_ids"
                )
                np.testing.assert_array_equal(
                    arrays["genes"].astype(str), expected[gene_axis].astype(str)
                )
                target = expected["historical"].copy()
        if not np.isfinite(prediction).all() or not np.isfinite(target).all():
            raise ValueError("Predictions and targets must be finite")
        return pearson_delta_torch(prediction, target, device="cpu")


def smoke(root: Path, models: tuple[str, ...]) -> dict[str, Any]:
    """Verify G by inference and historical releases by saved-prediction scoring."""
    report: dict[str, Any] = {}
    for model in models:
        pointer = "direct_mil" if model == "mil" else "asymmetric_hopfield"
        record = json.loads((root / "models" / (pointer + ".json")).read_bytes())
        if model == "mil" and record.get("trial") == "G":
            from rico.commands.registered_mil import smoke_registered

            report[model] = [
                smoke_registered(root, r["canonical_seed"]) for r in record["seeds"]
            ]
            continue
        entries = [record] if model == "mil" else record["seeds"]
        measurements = []
        for entry in entries:
            selected = entry["selected_checkpoint"]
            checkpoint_path = root / selected["path"]
            if file_sha256(checkpoint_path) != selected["sha256"]:
                raise ValueError(f"{model} checkpoint hash differs")
            checkpoint = torch.load(
                checkpoint_path, map_location="cpu", weights_only=True
            )
            if model == "mil":
                if checkpoint["schema_version"] != 3:
                    raise ValueError("Unsupported MIL checkpoint schema")
                state = checkpoint["model"]
            else:
                restore_encoder(checkpoint, "cpu")
                state = checkpoint["state_dict"]
            if any(not torch.isfinite(value).all() for value in state.values()):
                raise ValueError(f"{model} checkpoint contains nonfinite weights")
            predictions = entry["hold_predictions"]
            prediction_path = root / predictions["path"]
            if file_sha256(prediction_path) != predictions["sha256"]:
                raise ValueError(f"{model} saved predictions changed")
            score = evaluate(prediction_path)
            if abs(score - entry["canonical_HOLD_PD"]) > 1e-12:
                raise ValueError(f"{model} saved score differs: {score}")
            measurements.append({"seed": entry["canonical_seed"], "HOLD": score})
        report[model] = measurements
    return {
        "scope": "Registered G inference parity and/or historical checkpoint and score checks",
        "models": report,
    }
