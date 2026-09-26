"""Evaluate the released TxPert GAT checkpoint on its published K562 test split.

This is an author-checkpoint reproduction check, not a retraining result or a
RICO HOLD evaluation. Only repeated deterministic control means are cached.
"""
from __future__ import annotations
import argparse
import json
import platform
from pathlib import Path
import numpy as np
import torch
from omegaconf import OmegaConf
from gspp.data.datamodule import PertDataModule, XcelltypePerturbDataset
from gspp.data.graphmodule import GSPGraph
from gspp.predictor import PertPredictor
from gspp.evaluation import evaluate
from gspp.metrics import compute_metrics
from gspp.utils import set_seed
from gspp import constants as cs


def main() -> None:
    """Run native prediction and both published batch-matched and global-control metrics."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = OmegaConf.load(args.root / "TxPert/configs/config-gat.yaml")
    set_seed(cfg.seed)
    dm = PertDataModule(**OmegaConf.to_container(cfg.datamodule, resolve=True))
    dm.prepare_data()
    graph = GSPGraph(pert2id=dm.pert2id, gene2id=dm.gene2id,
                     **OmegaConf.to_container(cfg.graph, resolve=True))
    model = PertPredictor.load_from_checkpoint(args.root / "TxPert/cache/checkpoints" / cfg.checkpoint_name,
        input_dim=dm.input_dim, output_dim=dm.output_dim, adata_output_dim=dm.adata_output_dim,
        graph=graph, model_args=OmegaConf.to_container(cfg.model, resolve=True), device="cuda", strict=True)
    model = model.cuda().eval()
    dm.setup("test")
    original = XcelltypePerturbDataset._get_control_data
    def cached_control(dataset, index):
        """Reuse the exact original mean for an identical cell-type/batch input."""
        if not (dataset.avg_cntr and dataset.match_cntr):
            return original(dataset, index)
        key = (dataset.treatment_cell_types.iloc[index], dataset.treatment_cell_batches.iloc[index])
        if not hasattr(dataset, "_reproduction_control_cache"):
            dataset._reproduction_control_cache = {}
        if key not in dataset._reproduction_control_cache:
            dataset._reproduction_control_cache[key] = original(dataset, index)
        return dataset._reproduction_control_cache[key]
    for i in range(min(16, len(dm.test_data))):
        torch.testing.assert_close(cached_control(dm.test_data, i), original(dm.test_data, i), rtol=0, atol=0)
    XcelltypePerturbDataset._get_control_data = cached_control
    results = evaluate(dm.test_dataloader(), model, "cuda", dm.adata, dm.id2pert)
    matched, perts = compute_metrics(results, dm.adata, cs.FAST, match_cntr=True)
    global_metrics, _ = compute_metrics(results, dm.adata, cs.FAST, match_cntr=False)
    summary = {"status": "completed", "kind": "released-checkpoint native evaluation; no training",
        "host": platform.node(), "configuration": OmegaConf.to_container(cfg, resolve=True),
        "native_batch_matched_metrics": matched, "native_global_control_metrics": global_metrics,
        "test_cells": len(results[cs.RES_PERT_CAT]), "test_perturbations": len(perts),
        "expression_genes": dm.adata_output_dim, "graph_nodes": len(dm.pert2id),
        "split_sizes": {s: len(v) for s,v in dm.condition_group.items()},
        "RICO_target_passed": False, "RICO_note": "Different normalization/control/split; do not promote from native score",
        "control_cache_check": "16 sampled controls bitwise equal"}
    serial = lambda v: v.item() if isinstance(v, np.generic) else v.tolist() if isinstance(v, np.ndarray) else str(v)
    (args.out / "native_metrics.json").write_text(json.dumps(summary, default=serial, indent=2))
    (args.out / "native_per_perturbation.json").write_text(json.dumps(perts, default=serial, indent=2))
    (args.out / "native_splits.json").write_text(json.dumps(dm.condition_group, default=serial, indent=2))
    (args.out / "native_axes.json").write_text(json.dumps({"genes": dm.adata.var_names.tolist(),
        "perturbations": dm.pert2id, "obs_columns": dm.adata.obs.columns.tolist(),
        "adata_shape": list(dm.adata.shape)}, default=serial, indent=2))
    legacy = Path("/home/machina/rico-controlstate-stopping-experiment/strict_fit_only_1500/global_control_scoring_truth.npz")
    if legacy.exists():
        with np.load(legacy, allow_pickle=False) as z:
            raw = {k: {"shape": list(z[k].shape), "dtype": str(z[k].dtype)} for k in z.files}
        (args.out / "rico_scoring_axes.json").write_text(json.dumps(raw, indent=2))
    print("NATIVE_REFERENCE", json.dumps(summary, default=serial), flush=True)


if __name__ == "__main__":
    main()
