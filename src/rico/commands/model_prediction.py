"""Reload existing model weights for prediction and score saved arrays on CPU."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rico.domain.hopfield.asymmetric.retrieval import calibrated_weights, views
from rico.domain.hopfield.model import HopfieldEncoder, configure_reproducible_torch
from rico.domain.mil.config import ModelConfig
from rico.domain.mil.inference import TEMPERATURE_MULTIPLIER, predict_split
from rico.domain.mil.inputs import load_response_data, read_manifest
from rico.domain.mil.model import construct_model
from rico.domain.mil.serialization import file_sha256, seed_all
from rico.metrics.pearson import pearson_delta_torch


def mil_prediction(
    checkpoint: Path, files: Mapping[str, Path], split: str
) -> dict[str, np.ndarray]:
    """Use the evaluation stage's strict MIL reload and prediction operations."""
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    manifest = read_manifest(files["manifest"])
    data = load_response_data(files["response_data"], manifest)
    saved = torch.load(checkpoint, map_location="cuda", weights_only=True)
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
    checkpoint: Path, files: Mapping[str, Path], split: str
) -> dict[str, np.ndarray]:
    """Encode response donors and Family64 queries with the saved retrieval policy."""
    configure_reproducible_torch(123457, torch.device("cuda"))
    saved = torch.load(checkpoint, map_location="cuda", weights_only=True)
    model = HopfieldEncoder(192, saved["hidden_dim"], saved["latent_dim"]).cuda()
    model.load_state_dict(saved["state_dict"], strict=True)
    model.eval()
    data = torch.load(files["fit_data"], map_location="cuda", weights_only=True)
    queries = torch.load(files["queries"], map_location="cuda", weights_only=True)
    key = torch.load(files["keys"], map_location="cuda", weights_only=True)["key"]
    with torch.no_grad():
        donors = model(views(torch.zeros_like(key), key))
        query = model(views(queries["family_" + split]))
        weights = calibrated_weights(query @ donors.T, saved["policy"])
        prediction = (
            (weights @ data["values"] + queries["shift_" + split]).cpu().numpy()
        )
    return {
        "prediction": prediction,
        "perts": np.asarray(queries["ids_" + split]).astype(str),
        "genes": np.asarray(queries["gene_ids"]).astype(str),
    }


def predict(index: Path, output: Path, split: str = "hold") -> Path:
    """Load a generated inference index and save predictions independently of truth."""
    if output.exists():
        raise FileExistsError(output)
    settings = json.loads(index.read_bytes())
    checkpoint = Path(settings["checkpoint"])
    if file_sha256(checkpoint) != settings["checkpoint_sha256"]:
        raise ValueError("Checkpoint changed since inference inputs were indexed")
    files = {name: Path(path) for name, path in settings["files"].items()}
    functions = {"mil": mil_prediction, "hopfield": hopfield_prediction}
    arrays = functions[settings["model"]](checkpoint, files, split)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as destination:
        np.savez_compressed(
            destination,
            prediction=arrays["prediction"],
            perts=arrays["perts"],
            genes=arrays["genes"],
            split=split,
            checkpoint_sha256=settings["checkpoint_sha256"],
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
    """Check saved checkpoint hashes and re-score existing predictions without fitting."""
    report: dict[str, Any] = {}
    for model in models:
        pointer = "direct_mil" if model == "mil" else "asymmetric_hopfield"
        record = json.loads((root / "models" / (pointer + ".json")).read_bytes())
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
                encoder = HopfieldEncoder(
                    192, checkpoint["hidden_dim"], checkpoint["latent_dim"]
                )
                encoder.load_state_dict(checkpoint["state_dict"], strict=True)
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
        "scope": "CPU checkpoint loading and saved-prediction scoring; no new forward passes",
        "models": report,
    }
