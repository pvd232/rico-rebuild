"""Persist donor memory and encode queries before benchmark evaluation."""

from __future__ import annotations

from typing import TypedDict

import numpy as np
import torch
from viper.config import EmbedConfig
from viper.stages import StageContext, embed, eval

from rico.domain.hopfield.asymmetric.retrieval import (
    EncoderLayout,
    calibrated_weights,
    views,
)
from rico.domain.hopfield.model import HopfieldEncoder, restore_encoder
from rico.domain.mil.serialization import (
    file_sha256,
    load_tensor_file,
    save_tensor_file,
)
from rico.files import FileSource, open_binary
from rico.stages.hopfield.config import HopfieldEvalConfig


class HopfieldCheckpoint(TypedDict):
    layout: EncoderLayout | None
    hidden_dim: int
    latent_dim: int
    state_dict: dict[str, torch.Tensor]
    policy: dict[str, object]


def load_model(path: FileSource) -> tuple[HopfieldEncoder, HopfieldCheckpoint]:
    saved = load_tensor_file(path, device="cuda")
    model, layout = restore_encoder(saved, "cuda")
    checkpoint = HopfieldCheckpoint(
        layout=layout,
        hidden_dim=saved["hidden_dim"],
        latent_dim=saved["latent_dim"],
        state_dict=saved["state_dict"],
        policy=saved["policy"],
    )
    return model, checkpoint


@embed(config=EmbedConfig)
def donor_memory(context: StageContext[EmbedConfig]) -> None:
    model, checkpoint = load_model(context.input_file("model"))
    data = load_tensor_file(context.input_file("fit_data"), device="cuda")
    key = load_tensor_file(context.input_file("keys"), device="cuda")["key"]
    with torch.no_grad():
        layout = checkpoint["layout"]
        embedding = model(
            layout.response(key) if layout else views(torch.zeros_like(key), key)
        )
    save_tensor_file(
        context.outputs["memory"],
        dict(
            embedding=embedding,
            values=data["values"],
            policy=checkpoint["policy"],
            model_sha256=file_sha256(context.input_file("model")),
        ),
    )


@embed(config=EmbedConfig)
def encode_queries(context: StageContext[EmbedConfig]) -> None:
    model, checkpoint = load_model(context.input_file("model"))
    data = load_tensor_file(context.input_file("queries"), device="cuda")
    with torch.no_grad():
        layout = checkpoint["layout"]
        pack = layout.query if layout else views
        embeddings = {s: model(pack(data["family_" + s])) for s in ("tune", "hold")}
    save_tensor_file(
        context.outputs["encoded_queries"],
        dict(
            embeddings=embeddings,
            shifts={s: data["shift_" + s] for s in ("tune", "hold")},
            ids={s: data["ids_" + s] for s in ("tune", "hold")},
            gene_ids=data["gene_ids"],
            model_sha256=file_sha256(context.input_file("model")),
        ),
    )


@eval(config=HopfieldEvalConfig)
def evaluate_hopfield(context: StageContext[HopfieldEvalConfig]) -> None:
    # The model remains an explicit eval input under Viper's evaluation contract.
    digest = file_sha256(context.input_file("model"))
    memory = load_tensor_file(context.input_file("memory"), device="cuda")
    query = load_tensor_file(context.input_file("encoded_queries"), device="cuda")
    if memory["model_sha256"] != digest or query["model_sha256"] != digest:
        raise ValueError("Donor/query embeddings belong to another checkpoint")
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
            raise ValueError("Invalid evaluation membership")
        if np.any(rows < 0) or np.any(rows >= len(query["ids"][split])):
            raise ValueError("Evaluation rows outside split")
        perts = np.asarray(query["ids"][split])[rows]
        np.testing.assert_array_equal(selection["perts"].astype(str), perts)
    index = torch.as_tensor(rows, device="cuda")
    with torch.no_grad():
        sim = query["embeddings"][split][index] @ memory["embedding"].T
        prediction = (
            (
                calibrated_weights(sim, memory["policy"]) @ memory["values"]
                + query["shifts"][split][index]
            )
            .cpu()
            .numpy()
        )
    with (
        open_binary(context.input_file("scoring_truth")) as stream,
        np.load(stream, allow_pickle=False) as truth,
    ):
        np.testing.assert_array_equal(truth["perts"].astype(str), perts)
        target = truth["historical"]
        if target.shape != prediction.shape:
            raise ValueError("Target axes differ")
        for name in ("genes", "response_gene_ids"):
            if name in truth:
                np.testing.assert_array_equal(
                    truth[name].astype(str), query["gene_ids"]
                )
    np.savez_compressed(
        context.outputs["predictions"],
        prediction=prediction,
        target=target,
        perts=perts,
        genes=np.asarray(query["gene_ids"]),
        split=split,
    )
