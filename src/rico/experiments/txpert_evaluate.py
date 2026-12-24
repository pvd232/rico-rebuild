"""Private academic replay of the unchanged released TxPert GAT.

The publisher source, data and checkpoint remain external to this project.
This adapter uses its data module and evaluator, matching exactly the released
K562 split and metric. Only the computational graph is changed between arms.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import types
from pathlib import Path

import numpy as np


def main() -> None:  # noqa: C901
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publisher", type=Path, required=True)
    parser.add_argument("--projection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    # The execution controller admits only the exact checked publisher tree.
    import sys

    sys.path.insert(0, str(args.publisher))
    import gspp.constants as cs
    import torch
    from gspp.data.datamodule import PertDataModule
    from gspp.data.graphmodule import GSPGraph
    from gspp.evaluation import evaluate
    from gspp.metrics import CELL_TYPE_MEAN_CONTROL, metrics_calculation
    from gspp.predictor import PertPredictor
    from gspp.utils import set_seed
    from omegaconf import OmegaConf
    from txpert_topology import substitute_edges

    config = OmegaConf.load(args.publisher / "configs/config-gat.yaml")
    projection = json.loads(args.projection.read_text())
    if (
        hashlib.sha256(args.projection.read_bytes()).hexdigest()
        != "275095c3e97cf77faf8436240c116b9038575bcbae5f49318bcd3ffca6c5337f"
    ):
        raise ValueError("Unexpected fixed projection")
    if not torch.cuda.is_available():
        raise RuntimeError("Released GAT replay requires the approved worker GPU")
    set_seed(int(config.seed))
    dm = PertDataModule(**OmegaConf.to_container(config.datamodule, resolve=True))
    dm.prepare_data()
    if (
        list(dm.pert2id.keys()) != projection["node_axis"] + ["ctrl"]
        or dm.pert2id["ctrl"] != -1
    ):
        raise ValueError("Publisher node order differs")
    for key, expected in (("train", "fit"), ("val", "tune"), ("test", "hold")):
        observed = {
            "+".join(p for p in name.split("+") if p != "ctrl")
            for name in dm.condition_group[key]
        }
        wanted = {
            projection["node_axis"][i] for i in projection["split_indices"][expected]
        }
        observed.discard("")
        if observed != wanted:
            raise ValueError(f"Publisher {key} membership differs")
    graph = GSPGraph(pert2id=dm.pert2id, gene2id=dm.gene2id, **config.graph)
    original, weight, n = next(iter(graph.graph_dict.values()))
    if n != 9854 or original.ndim != 2 or original.shape[0] != 2:
        raise ValueError("Original GAT graph shape differs")
    adapted, coverage = substitute_edges(original.cpu().numpy(), projection)
    # Use the actual unmodified publisher loader for the official checkpoint.
    checkpoint = args.publisher / "cache/checkpoints" / config.checkpoint_name
    model = (
        PertPredictor.load_from_checkpoint(
            checkpoint,
            input_dim=dm.input_dim,
            output_dim=dm.output_dim,
            adata_output_dim=dm.adata_output_dim,
            num_perts=len(dm.pert2id),
            graph=graph,
            pert_names=list(dm.pert2id.keys()),
            model_args=OmegaConf.to_container(config.model, resolve=True),
            device="cuda",
        )
        .to("cuda")
        .eval()
    )
    if (
        model.model.pert_model.use_edge_weight
        or model.model.pert_model.use_cntr
        or model.model.pert_model.cat_cntr
    ):
        raise ValueError(
            "Released GAT is not the declared unweighted control-independent model"
        )

    def weights_hash() -> str:
        h = hashlib.sha256()
        for name, t in sorted(model.state_dict().items()):
            h.update(name.encode())
            h.update(t.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()

    pinned_weights = weights_hash()
    # Exact single-cell K562 validation setup: same controls as the publisher
    # _create_datasets for its same-cell-line validation split. Do not build
    # the training data loader or use FIT response labels in graph selection.
    dm.val_cell_type_mask = dm.treatment_data.obs[cs.CELL_TYPE] == dm.test_cell_type
    dm.control_data_val = dm.control_data_test
    dm.setup("validate")
    dm.setup("test")
    loaders = {"tune": dm.val_dataloader, "hold": dm.test_dataloader}
    scores = {}
    cache_parity = {}
    profiles = {}
    for arm, edge_index, edge_weight in (
        ("released", original, weight),
        (
            "rico_gene_projection",
            torch.as_tensor(adapted),
            torch.ones(adapted.shape[1]),
        ),
    ):
        set_seed(int(config.seed))
        model.model.edge_index = edge_index.to("cuda")
        model.model.edge_weight = edge_weight.to("cuda")
        # In evaluation the GAT embedding is constant across cell batches.
        # Verify exact prediction parity for a real validation batch before
        # reusing it. This makes the official per-cell evaluator practical.
        pert = model.model.pert_model
        original_forward = pert.forward
        batch = next(iter(loaders["tune"]()))
        with torch.no_grad():
            direct = model.sample_inference(
                batch.control, batch.pert_idxs, batch.p, batch.cell_types
            )
            embedding = original_forward(
                model.model.edge_index, model.model.edge_weight
            )
            pert.forward = types.MethodType(lambda self, *a, **k: embedding, pert)
            cached = model.sample_inference(
                batch.control, batch.pert_idxs, batch.p, batch.cell_types
            )
            torch.testing.assert_close(cached, direct, rtol=0, atol=1e-6)
            cache_parity[arm] = {
                "passed": True,
                "max_abs": float((cached - direct).abs().max()),
                "absolute_tolerance": 1e-6,
            }
        try:
            scores[arm] = {}
            for split, loader in loaders.items():
                set_seed(int(config.seed))
                results = evaluate(loader(), model, "cuda", dm.adata, dm.id2pert)
                metrics, by_pert = metrics_calculation(
                    results, ["pearson_delta"], dm.adata, match_cntr=True
                )
                # Compact group-mean delta profiles are sufficient for an
                # independent native Pearson check; retain no per-cell arrays.
                names, predicted, observed = [], [], []
                for pert_name in sorted(by_pert):
                    mask = results[cs.RES_PERT_CAT] == pert_name
                    if (
                        len(np.unique(results[cs.RES_DOSE_CAT][mask])) != 1
                        or len(np.unique(results[cs.RES_CELL_TYPE][mask])) != 1
                    ):
                        raise ValueError(
                            "Expected one published group per perturbation"
                        )
                    cell_type = results[cs.RES_CELL_TYPE][mask][0]
                    control = (
                        CELL_TYPE_MEAN_CONTROL[cell_type][1]
                        .loc[results[cs.RES_EXP_BATCH][mask].astype(str), :]
                        .to_numpy()
                    )
                    names.append(pert_name)
                    predicted.append((results[cs.RES_PRED][mask] - control).mean(0))
                    observed.append((results[cs.RES_TRUTH][mask] - control).mean(0))
                prefix = f"{arm}_{split}"
                profiles[prefix + "_names"] = np.asarray(names)
                profiles[prefix + "_predicted"] = np.stack(predicted)
                profiles[prefix + "_observed"] = np.stack(observed)
                if len(by_pert) != len(projection["split_indices"][split]):
                    raise ValueError("Scored perturbation count differs")
                scores[arm][split] = {
                    "pearson_delta": float(metrics["pearson_delta"]),
                    "perturbations": len(by_pert),
                    "cells": len(results["pert_cat"]),
                    "per_perturbation": {
                        k: float(v["pearson_delta"]) for k, v in sorted(by_pert.items())
                    },
                }
                del results
                print(arm, split, scores[arm][split]["pearson_delta"], flush=True)
        finally:
            pert.forward = original_forward
        if weights_hash() != pinned_weights:
            raise ValueError("Graph-only replay changed released checkpoint weights")
    report = {
        "same_checkpoint_weights_sha256": pinned_weights,
        "checkpoint_sha256": hashlib.file_digest(
            checkpoint.open("rb"), "sha256"
        ).hexdigest(),
        "publisher_commit": "08d82eea86746b044cf7531f4ec8c5f60e1cb73f",
        "projection_sha256": hashlib.sha256(args.projection.read_bytes()).hexdigest(),
        "graph_coverage": coverage,
        "cached_prediction_parity": cache_parity,
        "scores": scores,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "seed": int(config.seed),
        "metric": "publisher batch-matched Pearson delta; equal perturbation-dose-cell type groups",
        "training": "none; one released checkpoint, unchanged weights",
        "hold_selection": False,
    }
    profiles_path = args.output.with_name("delta_profiles.npz")
    np.savez_compressed(profiles_path, **profiles)
    report["delta_profiles_sha256"] = hashlib.file_digest(
        profiles_path.open("rb"), "sha256"
    ).hexdigest()
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
