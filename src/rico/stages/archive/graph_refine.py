"""VIPER graph-refinement stages over frozen direct-SVD descriptors."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as functional
from pydantic import Field
from viper.config import BuildConfig, TrainConfig
from viper.randomness import capture_main_process_rng
from viper.resume import (
    DataLoaderConfiguration,
    DataLoaderResumeState,
    ResumeState,
    save_resume_state,
)
from viper.stages import StageContext, build, train

from rico.domain.cluster64 import load_cluster64_hopfield_arrays
from rico.domain.graph_refine import (
    GraphFamilyRefiner,
    family64_full_matrix,
    graph_candidates,
    replace_family_block,
    split_indices,
    standardize_refined_family,
)
from rico.domain.hopfield.model import configure_reproducible_torch
from rico.files import write_bytes_atomic, write_npz_compressed_atomic
from rico.identifiers import load_gene_catalog


class GraphRefineTrainConfig(TrainConfig):
    """Configure FIT-supervised sparse graph refinement."""

    seed: int = Field(default=123_457, ge=0)
    device: Literal["cpu", "cuda"] = "cuda"
    epochs: int = Field(default=160, gt=0)
    patience: int = Field(default=20, gt=0)
    learning_rate: float = Field(default=3.0e-4, gt=0.0)
    weight_decay: float = Field(default=1.0e-4, ge=0.0)
    gradient_clip: float = Field(default=5.0, gt=0.0)
    neighbor_count: int = Field(default=64, gt=0)
    heads: int = Field(default=4, gt=0)
    layers: int = Field(default=2, gt=0)
    cosine_loss_weight: float = Field(default=0.50, ge=0.0)
    identity_loss_weight: float = Field(default=0.05, ge=0.0)


class GraphRefineInferenceConfig(BuildConfig):
    """Configure graph-refined descriptor materialization."""

    device: Literal["cpu", "cuda"] = "cuda"
    family_scale: float = Field(default=1.4, gt=0.0)


def _row_correlation(
    prediction: torch.Tensor,
    truth: torch.Tensor,
) -> torch.Tensor:
    prediction = prediction - prediction.mean(dim=1, keepdim=True)
    truth = truth - truth.mean(dim=1, keepdim=True)
    return functional.cosine_similarity(prediction, truth, dim=1)


def _write_json(path: Path, payload: dict[str, object]) -> None:
    write_bytes_atomic(
        path,
        (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode(),
    )


@train(config=GraphRefineTrainConfig)
def train_graph_refiner(context: StageContext[GraphRefineTrainConfig]) -> None:
    """Train graph attention on FIT coefficients and select on TUNE correlation."""
    started = time.perf_counter()
    device = torch.device(context.config.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("graph refinement requested CUDA but CUDA is unavailable")
    configure_reproducible_torch(context.config.seed, device, fast_cuda=False)
    if device.type == "cuda":
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        torch.cuda.reset_peak_memory_stats(device)

    arrays = load_cluster64_hopfield_arrays(
        cluster64_descriptors_path=context.inputs["cluster64_descriptors"],
        response_targets_path=context.inputs["response_targets"],
        response_targets_metadata_path=context.inputs["response_targets_metadata"],
    )
    catalog, neighbors, edge_features = graph_candidates(
        gene_catalog=context.inputs["gene_catalog"],
        ppi_spectral=context.inputs["ppi_spectral"],
        joung_tfatlas=context.inputs["joung_tfatlas"],
        neighbor_count=context.config.neighbor_count,
        device=device,
    )
    family_full, _, family_labels, family_ids = family64_full_matrix(
        context.inputs["family64"],
        catalog,
    )
    for split in ("fit", "tune", "hold"):
        if not np.array_equal(family_labels[split], arrays.perturbations[split]):
            raise ValueError(f"Family64 and frozen descriptor labels differ for {split}")
    family_full = family_full.to(device=device, dtype=torch.float32)
    indices = split_indices(catalog, family_ids, device)
    y_fit = torch.as_tensor(
        arrays.coefficient["fit"], device=device, dtype=torch.float32
    )
    y_tune = torch.as_tensor(
        arrays.coefficient["tune"], device=device, dtype=torch.float32
    )

    model = GraphFamilyRefiner(
        coefficient_dim=y_fit.shape[1],
        layers=context.config.layers,
        heads=context.config.heads,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=context.config.learning_rate,
        weight_decay=context.config.weight_decay,
        fused=device.type == "cuda",
    )

    best_score = float("-inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    stale = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, context.config.epochs + 1):
        model.train()
        state, coefficient_prediction = model(
            family_full,
            neighbors,
            edge_features,
        )
        fit_prediction = coefficient_prediction[indices["fit"]]
        mse = functional.mse_loss(fit_prediction, y_fit)
        cosine = 1.0 - functional.cosine_similarity(
            fit_prediction, y_fit, dim=1
        ).mean()
        identity = functional.mse_loss(
            state[indices["fit"]],
            family_full[indices["fit"]],
        )
        loss = (
            mse
            + context.config.cosine_loss_weight * cosine
            + context.config.identity_loss_weight * identity
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), context.config.gradient_clip
        )
        optimizer.step()

        model.eval()
        with torch.no_grad():
            _, all_prediction = model(family_full, neighbors, edge_features)
            tune_score = float(
                _row_correlation(
                    all_prediction[indices["tune"]],
                    y_tune,
                ).mean().detach().cpu()
            )
        context.metrics["tune_coefficient_correlation"].record(
            tune_score,
            epoch=epoch,
            step=epoch,
        )
        history.append(
            {
                "epoch": float(epoch),
                "loss": float(loss.detach().cpu()),
                "fit_mse": float(mse.detach().cpu()),
                "fit_cosine_loss": float(cosine.detach().cpu()),
                "identity_loss": float(identity.detach().cpu()),
                "tune_coefficient_row_correlation": tune_score,
            }
        )
        if tune_score > best_score:
            best_score = tune_score
            best_epoch = epoch
            best_state = {
                name: value.detach().clone()
                for name, value in model.state_dict().items()
            }
            stale = 0
        else:
            stale += 1
            if stale >= context.config.patience:
                break

    if best_state is None:
        raise RuntimeError("graph refiner produced no checkpoint")
    model.load_state_dict(best_state)

    context.outputs["model"].parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "schema_version": 1,
            "seed": context.config.seed,
            "selected_epoch": best_epoch,
            "configuration": context.config.model_dump(mode="json"),
            "coefficient_dim": int(y_fit.shape[1]),
            "state_dict": {
                name: value.detach().cpu()
                for name, value in model.state_dict().items()
            },
        },
        context.outputs["model"],
    )
    save_resume_state(
        context.outputs["resume_state"],
        ResumeState(
            optimizer_state=optimizer.state_dict(),
            main_process_rng=capture_main_process_rng(
                context.numpy_generators,
                capture_legacy_global=True,
            ),
            dataloader=DataLoaderResumeState(
                configuration=DataLoaderConfiguration(workers=0),
                state_dict={"epoch": context.config.epochs},
            ),
        ),
    )
    _write_json(
        context.outputs["training_record"],
        {
            "schema_version": 1,
            "selected_epoch": best_epoch,
            "selected_tune_coefficient_row_correlation": best_score,
            "history": history,
            "runtime_seconds": time.perf_counter() - started,
            "peak_gpu_memory_bytes": (
                int(torch.cuda.max_memory_allocated(device))
                if device.type == "cuda"
                else 0
            ),
            "frozen_direct_svd": True,
        },
    )


@build(config=GraphRefineInferenceConfig)
def build_graph_refined_descriptors(
    context: StageContext[GraphRefineInferenceConfig],
) -> None:
    """Materialize [frozen cluster64 | frozen SVD64 | refined family64]."""
    device = torch.device(context.config.device)
    checkpoint = torch.load(
        context.inputs["model"],
        map_location=device,
        weights_only=True,
    )
    train_config = GraphRefineTrainConfig.model_validate(
        checkpoint["configuration"]
    )
    configure_reproducible_torch(
        int(checkpoint["seed"]),
        device,
        fast_cuda=False,
    )

    catalog, neighbors, edge_features = graph_candidates(
        gene_catalog=context.inputs["gene_catalog"],
        ppi_spectral=context.inputs["ppi_spectral"],
        joung_tfatlas=context.inputs["joung_tfatlas"],
        neighbor_count=train_config.neighbor_count,
        device=device,
    )
    family_full, _, _, family_ids = family64_full_matrix(
        context.inputs["family64"],
        catalog,
    )
    family_full = family_full.to(device=device, dtype=torch.float32)
    indices = split_indices(catalog, family_ids, device)

    model = GraphFamilyRefiner(
        coefficient_dim=int(checkpoint["coefficient_dim"]),
        layers=train_config.layers,
        heads=train_config.heads,
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    with torch.no_grad():
        state, _ = model(family_full, neighbors, edge_features)

    split_state = {
        split: (
            state[indices[split]].detach().cpu().numpy().astype(np.float32)
        )
        for split in ("fit", "tune", "hold")
    }
    refined = standardize_refined_family(
        split_state,
        scale=context.config.family_scale,
    )
    arrays = replace_family_block(
        context.inputs["cluster64_descriptors"],
        refined,
    )
    write_npz_compressed_atomic(
        context.outputs["cluster64_descriptors"],
        arrays,
    )
    _write_json(
        context.outputs["metadata"],
        {
            "schema_version": 1,
            "method": "frozen_direct_svd_graph_refined_family64",
            "recomputed_direct_svd": False,
            "frozen_columns": [0, 128],
            "refined_columns": [128, 192],
            "family_scale": context.config.family_scale,
            "selected_graph_epoch": int(checkpoint["selected_epoch"]),
        },
    )
