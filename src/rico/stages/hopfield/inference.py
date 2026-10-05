"""Persist donor memory and encode queries before benchmark evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict

import numpy as np
import torch
from viper.config import EmbedConfig
from viper.stages import StageContext, embed, eval

from rico.domain.hopfield.asymmetric.retrieval import calibrated_weights, views
from rico.domain.hopfield.model import HopfieldEncoder
from rico.domain.mil.serialization import file_sha256, save_tensor_file
from rico.stages.hopfield.config import HopfieldEvalConfig


class HopfieldCheckpoint(TypedDict):
    hidden_dim: int
    latent_dim: int
    state_dict: dict[str, torch.Tensor]
    policy: dict[str, object]


def load_model(path: Path) -> tuple[HopfieldEncoder, HopfieldCheckpoint]:
    checkpoint = torch.load(path, map_location="cuda", weights_only=True)
    model = HopfieldEncoder(
        192, checkpoint["hidden_dim"], checkpoint["latent_dim"]
    ).cuda()
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    return model, checkpoint


@embed(config=EmbedConfig)
def donor_memory(context: StageContext[EmbedConfig]) -> None:
    model, checkpoint = load_model(context.inputs["model"])
    data = torch.load(
        context.inputs["fit_data"], map_location="cuda", weights_only=True
    )
    key = torch.load(context.inputs["keys"], map_location="cuda", weights_only=True)[
        "key"
    ]
    with torch.no_grad():
        embedding = model(views(torch.zeros_like(key), key))
    save_tensor_file(
        context.outputs["memory"],
        dict(
            embedding=embedding,
            values=data["values"],
            policy=checkpoint["policy"],
            model_sha256=file_sha256(context.inputs["model"]),
        ),
    )


@embed(config=EmbedConfig)
def encode_queries(context: StageContext[EmbedConfig]) -> None:
    model, _ = load_model(context.inputs["model"])
    data = torch.load(context.inputs["queries"], map_location="cuda", weights_only=True)
    with torch.no_grad():
        embeddings = {s: model(views(data["family_" + s])) for s in ("tune", "hold")}
    save_tensor_file(
        context.outputs["encoded_queries"],
        dict(
            embeddings=embeddings,
            shifts={s: data["shift_" + s] for s in ("tune", "hold")},
            ids={s: data["ids_" + s] for s in ("tune", "hold")},
            gene_ids=data["gene_ids"],
            model_sha256=file_sha256(context.inputs["model"]),
        ),
    )


@eval(config=HopfieldEvalConfig)
def evaluate_hopfield(context: StageContext[HopfieldEvalConfig]) -> None:
    # The model remains an explicit eval input under Viper's evaluation contract.
    digest = file_sha256(context.inputs["model"])
    memory = torch.load(
        context.inputs["memory"], map_location="cuda", weights_only=True
    )
    query = torch.load(
        context.inputs["encoded_queries"], map_location="cuda", weights_only=True
    )
    if memory["model_sha256"] != digest or query["model_sha256"] != digest:
        raise ValueError("Donor/query embeddings belong to another checkpoint")
    split = context.config.split
    with np.load(context.inputs["test"], allow_pickle=False) as selection:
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
    with np.load(context.inputs["scoring_truth"], allow_pickle=False) as truth:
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
