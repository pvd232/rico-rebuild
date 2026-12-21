"""Declared MIL evaluation boundary."""

from __future__ import annotations

import numpy as np
import torch
from viper.stages import StageContext, eval

from rico.domain.mil.config import ModelConfig
from rico.domain.mil.inference import TEMPERATURE_MULTIPLIER, predict_split
from rico.domain.mil.inputs import load_response_data, read_manifest
from rico.domain.mil.model import construct_model
from rico.domain.mil.serialization import file_sha256, load_tensor_file, seed_all
from rico.domain.mil.training import attach_supervised_identity
from rico.files import open_binary
from rico.stages.mil.config import ResponseEvalConfig


@eval(config=ResponseEvalConfig)
def evaluate_response(context: StageContext[ResponseEvalConfig]) -> None:
    manifest = read_manifest(context.input_file("manifest"))
    data = load_response_data(context.input_file("response_data"), manifest)
    saved = load_tensor_file(context.input_file("model"), device="cuda")
    if saved["schema_version"] != 3 or saved["input_manifest_sha256"] != file_sha256(
        context.input_file("manifest")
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
    attach_supervised_identity(model, saved["dependency"])
    model.load_state_dict(saved["model"], strict=True)
    split = context.config.split
    with (
        open_binary(context.input_file("test")) as stream,
        np.load(stream, allow_pickle=False) as selection,
    ):
        rows = selection["rows"]
        if (
            rows.ndim != 1
            or rows.dtype.kind not in "iu"
            or len(np.unique(rows)) != len(rows)
        ):
            raise ValueError("Invalid evaluation row membership")
        if np.any(rows < 0) or np.any(rows >= len(data.perturbations[split])):
            raise ValueError("Evaluation rows are outside the declared split")
        perts = np.asarray(data.perturbations[split]).astype(str)[rows]
        np.testing.assert_array_equal(selection["perts"].astype(str), perts)
    prediction = (
        predict_split(
            model,
            env,
            split,
            torch.as_tensor(rows, device="cuda"),
            gene_temperature_multiplier=multiplier,
            adjust_residual=True,
        )
        .cpu()
        .numpy()
    )
    with (
        open_binary(context.input_file("scoring_truth")) as stream,
        np.load(stream, allow_pickle=False) as truth,
    ):
        np.testing.assert_array_equal(perts, truth["perts"].astype(str))
        target = truth["historical"]
        if prediction.shape != target.shape:
            raise ValueError("Prediction and target axes differ")
        for name in ("genes", "response_gene_ids"):
            if name in truth:
                np.testing.assert_array_equal(data.gene_ids, truth[name].astype(str))
        np.savez_compressed(
            context.outputs["predictions"],
            prediction=prediction,
            target=target,
            perts=perts,
            genes=np.asarray(data.gene_ids).astype(str),
            split=split,
        )
