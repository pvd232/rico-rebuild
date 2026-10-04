"""VIPER stages for graph-assisted frozen direct-SVD64 imputation."""

from __future__ import annotations

import json
from typing import Literal

import numpy as np
import torch
from pydantic import Field
from viper.config import BuildConfig, MetricConfig, TrainConfig
from viper.metrics import MetricContext, metric
from viper.randomness import capture_main_process_rng
from viper.resume import (
    DataLoaderConfiguration,
    DataLoaderResumeState,
    ResumeState,
    save_resume_state,
)
from viper.stages import StageContext, build, train

from rico.domain.graph_refine import family64_full_matrix, graph_candidates
from rico.domain.graph_svd_impute import (
    apply_graph_policy_to_hold,
    build_imputed_descriptors,
    frozen_descriptor_blocks,
    tune_graph_policy,
)
from rico.domain.hopfield.model import configure_reproducible_torch
from rico.files import write_bytes_atomic, write_npz_compressed_atomic
from rico.types import RefitScope


class GraphSVDImputeTrainConfig(TrainConfig):
    """Configure TUNE-only graph policy selection."""

    seed: int = Field(default=123_457, ge=0)
    device: Literal["cpu", "cuda"] = "cuda"
    neighbor_count: int = Field(default=64, gt=0)
    knn_k: int = Field(default=16, gt=0)
    knn_temperature: float = Field(default=0.18, gt=0.0)
    relation_candidates: tuple[str, ...] = (
        "ppi",
        "grn_forward",
        "grn_reverse",
        "grn_symmetric",
        "ppi_grn_half",
        "all_equal",
    )
    step_candidates: tuple[int, ...] = (1, 2, 4, 8)
    alpha_candidates: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)


class GraphSVDImputeBuildConfig(BuildConfig):
    """Configure checkpoint-only HOLD descriptor materialization."""

    refit_scope: RefitScope = "fit_and_tune"
    device: Literal["cpu", "cuda"] = "cuda"


@metric(metric_id="graph_svd_tune_correlation", mode="stateless")
def graph_svd_tune_correlation(
    _context: MetricContext[MetricConfig],
    value: float,
) -> float:
    return float(value)


def _write_json(path, payload: dict[str, object]) -> None:
    write_bytes_atomic(
        path,
        (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode(),
    )


@train(config=GraphSVDImputeTrainConfig)
def train_graph_svd_imputer(
    context: StageContext[GraphSVDImputeTrainConfig],
) -> None:
    """Select graph propagation using TUNE as a fake HOLD split."""
    device = torch.device(context.config.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("graph SVD imputer requested CUDA but CUDA is unavailable")
    configure_reproducible_torch(context.config.seed, device, fast_cuda=False)

    feature, descriptor_labels = frozen_descriptor_blocks(
        context.inputs["cluster64_descriptors"]
    )
    catalog, neighbors, edge_features = graph_candidates(
        gene_catalog=context.inputs["gene_catalog"],
        ppi_spectral=context.inputs["ppi_spectral"],
        joung_tfatlas=context.inputs["joung_tfatlas"],
        neighbor_count=context.config.neighbor_count,
        device=device,
    )
    _, raw_family, family_labels, family_ids = family64_full_matrix(
        context.inputs["family64"],
        catalog,
    )
    for split in ("fit", "tune", "hold"):
        if not np.array_equal(descriptor_labels[split], family_labels[split]):
            raise ValueError(f"frozen descriptor and Family64 labels differ for {split}")

    best, history = tune_graph_policy(
        feature=feature,
        catalog=catalog,
        split_ids=family_ids,
        raw_family=raw_family,
        neighbors=neighbors,
        edge_features=edge_features,
        relation_candidates=context.config.relation_candidates,
        step_candidates=context.config.step_candidates,
        alpha_candidates=context.config.alpha_candidates,
        knn_k=context.config.knn_k,
        knn_temperature=context.config.knn_temperature,
        device=device,
    )
    selected = float(best["tune_svd_row_correlation"])
    context.metrics["graph_svd_tune_correlation"].record(
        selected,
        epoch=1,
        step=1,
    )

    context.outputs["model"].parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "schema_version": 1,
            "seed": context.config.seed,
            "configuration": context.config.model_dump(mode="json"),
            "policy": best,
            "recomputed_direct_svd": False,
        },
        context.outputs["model"],
    )
    save_resume_state(
        context.outputs["resume_state"],
        ResumeState(
            optimizer_state={"state": {}, "param_groups": []},
            main_process_rng=capture_main_process_rng(
                context.numpy_generators,
                capture_legacy_global=True,
            ),
            dataloader=DataLoaderResumeState(
                configuration=DataLoaderConfiguration(workers=0),
                state_dict={"epoch": 1},
            ),
        ),
    )
    _write_json(
        context.outputs["selection_record"],
        {
            "schema_version": 1,
            "policy": best,
            "history": history,
            "fit_only_selection": True,
            "tune_as_fake_hold": True,
            "recomputed_direct_svd": False,
        },
    )


@build(config=GraphSVDImputeBuildConfig)
def build_graph_svd_imputed_descriptors(
    context: StageContext[GraphSVDImputeBuildConfig],
) -> None:
    """Apply the selected graph policy to HOLD only."""
    device = torch.device(context.config.device)
    checkpoint = torch.load(
        context.inputs["model"],
        map_location=device,
        weights_only=True,
    )
    config = GraphSVDImputeTrainConfig.model_validate(checkpoint["configuration"])
    configure_reproducible_torch(
        int(checkpoint["seed"]),
        device,
        fast_cuda=False,
    )
    feature, descriptor_labels = frozen_descriptor_blocks(
        context.inputs["cluster64_descriptors"]
    )
    catalog, neighbors, edge_features = graph_candidates(
        gene_catalog=context.inputs["gene_catalog"],
        ppi_spectral=context.inputs["ppi_spectral"],
        joung_tfatlas=context.inputs["joung_tfatlas"],
        neighbor_count=config.neighbor_count,
        device=device,
    )
    _, _, family_labels, family_ids = family64_full_matrix(
        context.inputs["family64"],
        catalog,
    )
    for split in ("fit", "tune", "hold"):
        if not np.array_equal(descriptor_labels[split], family_labels[split]):
            raise ValueError(f"descriptor and graph labels differ for {split}")

    hold_svd = apply_graph_policy_to_hold(
        feature=feature,
        catalog=catalog,
        split_ids=family_ids,
        neighbors=neighbors,
        edge_features=edge_features,
        policy=checkpoint["policy"],
        device=device,
        refit_scope=context.config.refit_scope,
        knn_k=config.knn_k,
        knn_temperature=config.knn_temperature,
    )
    arrays = build_imputed_descriptors(
        context.inputs["cluster64_descriptors"],
        hold_svd,
    )
    write_npz_compressed_atomic(
        context.outputs["cluster64_descriptors"],
        arrays,
    )
    _write_json(
        context.outputs["metadata"],
        {
            "schema_version": 1,
            "policy": checkpoint["policy"],
            "recomputed_direct_svd": False,
            "modified_split": "hold",
            "modified_columns": [64, 128],
            "fit_tune_descriptors_unchanged": True,
        },
    )
