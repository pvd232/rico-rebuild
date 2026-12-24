"""Matched graph-only fine-tuning of the released TxPert GAT.

The publisher source, data and checkpoint remain external to this project.
This adapter uses its data module and evaluator, matching exactly the released
K562 split and metric. Both arms train only the graph encoder; basal and decoder stay frozen.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import types
from pathlib import Path
from typing import Any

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
    dm_args = OmegaConf.to_container(config.datamodule, resolve=True)
    dm_args["mode"] = "baseline"
    dm = PertDataModule(**dm_args)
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

    if not (
        dm.match_cntr
        and dm.avg_cntr
        and dm_args["obsm_key"] == "raw"
        and model.model.mse_weight == 1
        and not model.model.omit_cntr
    ):
        raise ValueError(
            "Grouped mean MSE requires matched deterministic raw control and pure MSE"
        )
    # The publisher adds control examples to the FIT dataset. Group identical
    # inputs, retaining exact cell counts; within-group target variance is
    # constant with respect to parameters, so the MSE gradient is unchanged.
    train_mask = dm.treatment_data.obs[cs.CONDITION].isin(
        dm.condition_group["train"]
    ) & dm.treatment_data.obs[cs.CELL_TYPE].isin(dm.train_cell_types)
    fit_data = dm.treatment_data[train_mask]
    control = dm.control_data_train
    group_controls = {}
    for batch, idx in control.obs.groupby(cs.BATCH, observed=True).indices.items():
        rows = torch.as_tensor(control.X[idx].toarray(), device="cuda")
        group_controls[batch] = rows.mean(0)
    condition_ids, counts, targets, basal = [], [], [], []
    for data, is_control in ((fit_data, False), (control, True)):
        matrix = data.X
        for (name, batch), idx in data.obs.groupby(
            [cs.CONDITION, cs.BATCH], observed=True
        ).indices.items():
            ids = [-1] if is_control else [dm.pert2id[g] for g in name.split("+")]
            condition_ids.append(ids)
            counts.append(len(idx))
            targets.append(np.asarray(matrix[idx].mean(axis=0)).ravel())
            basal.append(group_controls[batch])
    if sum(counts) != fit_data.n_obs + control.n_obs:
        raise ValueError("FIT cell grouping lost rows")
    print(
        "FIT groups",
        len(counts),
        "FIT perturbed cells",
        fit_data.n_obs,
        "FIT control cells",
        control.n_obs,
        flush=True,
    )
    # Use padded positive node indexes together with a mask, including ctrl
    # at its actual last node; the model adds the pert embeddings per group.
    width = max(map(len, condition_ids))
    ids = torch.zeros((len(counts), width), dtype=torch.long, device="cuda")
    valid = torch.zeros_like(ids, dtype=torch.bool)
    for i, idx in enumerate(condition_ids):
        ids[i, : len(idx)] = torch.tensor([j % n for j in idx], device="cuda")
        valid[i, : len(idx)] = True
    target = torch.as_tensor(np.stack(targets), dtype=torch.float32, device="cuda")
    cntr = torch.stack(basal)
    mass = torch.tensor(counts, dtype=torch.float32, device="cuda")
    mass /= mass.sum()
    with torch.no_grad():
        z_intrinsic = model.model.cntr_model.forward(cntr)[0]
    del targets, basal, fit_data, matrix
    model.requires_grad_(False)
    pert = model.model.pert_model
    pert.requires_grad_(True)
    initial = {k: v.detach().cpu().clone() for k, v in pert.state_dict().items()}

    def frozen_hash() -> str:
        h = hashlib.sha256()
        for name, t in sorted(model.state_dict().items()):
            if not name.startswith("model.pert_model."):
                h.update(name.encode())
                h.update(t.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()

    frozen = frozen_hash()
    dm.val_cell_type_mask = dm.treatment_data.obs[cs.CELL_TYPE] == dm.test_cell_type
    dm.control_data_val = dm.control_data_test
    dm.setup("validate")
    scores, profiles, cache_parity, selections = {}, {}, {}, {}
    selected_states = {}
    arms = (
        ("released", original, weight),
        (
            "rico_gene_projection",
            torch.as_tensor(adapted),
            torch.ones(adapted.shape[1]),
        ),
    )

    def set_edges(edge: torch.Tensor, edge_weight: torch.Tensor) -> None:
        model.model.edge_index = edge.to("cuda")
        model.model.edge_weight = edge_weight.to("cuda")

    def predict_groups(embedding: torch.Tensor, sl: slice) -> torch.Tensor:
        q = (embedding[ids[sl]] * valid[sl, :, None]).sum(1)
        return model.model.decoder(
            torch.cat([z_intrinsic[sl] + q, cntr[sl, model.model.output_dim :]], dim=-1)
        )

    def score(arm: str, split: str, retain: bool = False) -> dict[str, Any]:
        original_forward = pert.forward
        loader = dm.val_dataloader if split == "tune" else dm.test_dataloader
        set_seed(int(config.seed))
        with torch.no_grad():
            embedding = original_forward(
                model.model.edge_index, model.model.edge_weight
            )
            pert.forward = types.MethodType(lambda self, *a, **k: embedding, pert)
        try:
            results = evaluate(loader(), model, "cuda", dm.adata, dm.id2pert)
            metrics, by_pert = metrics_calculation(
                results, ["pearson_delta"], dm.adata, match_cntr=True
            )
            result = {
                "pearson_delta": float(metrics["pearson_delta"]),
                "perturbations": len(by_pert),
                "cells": len(results[cs.RES_PERT_CAT]),
                "per_perturbation": {
                    k: float(v["pearson_delta"]) for k, v in sorted(by_pert.items())
                },
            }
            if len(by_pert) != len(projection["split_indices"][split]):
                raise ValueError("Scored perturbation count differs")
            if retain:
                names, predicted, observed = [], [], []
                for name in sorted(by_pert):
                    mask = results[cs.RES_PERT_CAT] == name
                    if (
                        len(np.unique(results[cs.RES_DOSE_CAT][mask])) != 1
                        or len(np.unique(results[cs.RES_CELL_TYPE][mask])) != 1
                    ):
                        raise ValueError("Expected one group per perturbation")
                    cell_type = results[cs.RES_CELL_TYPE][mask][0]
                    ctrl = (
                        CELL_TYPE_MEAN_CONTROL[cell_type][1]
                        .loc[results[cs.RES_EXP_BATCH][mask].astype(str), :]
                        .to_numpy()
                    )
                    names.append(name)
                    predicted.append((results[cs.RES_PRED][mask] - ctrl).mean(0))
                    observed.append((results[cs.RES_TRUTH][mask] - ctrl).mean(0))
                prefix = f"{arm}_{split}"
                profiles[prefix + "_names"] = np.asarray(names)
                profiles[prefix + "_predicted"] = np.stack(predicted)
                profiles[prefix + "_observed"] = np.stack(observed)
            return result
        finally:
            pert.forward = original_forward

    # Predeclared matched protocol: one full-FIT grouped gradient per step,
    # same seed/state/AdamW, TUNE at 0 and every 10, min30/patience3/max100.
    import time

    for arm, edge, ew in arms:
        set_seed(int(config.seed))
        pert.load_state_dict(initial)
        set_edges(edge, ew)
        if weights_hash() != pinned_weights:
            raise ValueError("Initial checkpoint mismatch")
        opt = torch.optim.AdamW(pert.parameters(), lr=0.001, weight_decay=0.0)
        with torch.no_grad():
            embedding = pert.forward(model.model.edge_index, model.model.edge_weight)
            # Check direct grouped computation on actual FIT input rows.
            sl = slice(0, min(64, len(counts)))
            raw_ids = condition_ids[sl]
            direct = model.sample_inference(
                cntr[sl],
                raw_ids,
                torch.zeros((len(raw_ids), 2), device="cuda"),
                ["K562"] * len(raw_ids),
            )
            grouped = predict_groups(embedding, sl)
            torch.testing.assert_close(grouped, direct, rtol=0, atol=2e-6)
            cache_parity[arm] = {
                "passed": True,
                "max_abs": float((grouped - direct).abs().max()),
                "absolute_tolerance": 2e-6,
            }
        baseline = score(arm, "tune")
        expected = {
            "released": 0.5995929837226868,
            "rico_gene_projection": 0.5489751100540161,
        }[arm]
        if abs(baseline["pearson_delta"] - expected) > 2e-6:
            raise ValueError("Step zero does not reproduce released TUNE")
        best = baseline["pearson_delta"]
        best_step, stale = 0, 0
        state = {k: v.detach().cpu().clone() for k, v in pert.state_dict().items()}
        history = [{"step": 0, "tune": best}]
        print("FINE_TUNE", arm, "step", 0, "TUNE", best, flush=True)
        for step in range(1, 101):
            t = time.monotonic()
            opt.zero_grad(set_to_none=True)
            z = pert.forward(model.model.edge_index, model.model.edge_weight)
            leaf = z.detach().requires_grad_(True)
            loss = 0.0
            for start in range(0, len(counts), 64):
                sl = slice(start, start + 64)
                prediction = predict_groups(leaf, sl)
                term = ((prediction - target[sl]).square().mean(1) * mass[sl]).sum()
                term.backward()
                loss += float(term.detach())
            if leaf.grad is None or not torch.isfinite(leaf.grad).all():
                raise ValueError("Invalid grouped gradient")
            z.backward(leaf.grad)
            opt.step()
            if step == 1 or step % 10 == 0:
                print(
                    "FINE_TUNE",
                    arm,
                    "step",
                    step,
                    "grouped_mse",
                    loss,
                    "seconds",
                    round(time.monotonic() - t, 3),
                    "peak_GB",
                    round(torch.cuda.max_memory_allocated() / 1e9, 3),
                    flush=True,
                )
            if step % 10 == 0:
                tune = score(arm, "tune")["pearson_delta"]
                history.append({"step": step, "tune": tune})
                print("FINE_TUNE", arm, "step", step, "TUNE", tune, flush=True)
                if tune > best:
                    best, best_step, stale = tune, step, 0
                    state = {
                        k: v.detach().cpu().clone()
                        for k, v in pert.state_dict().items()
                    }
                else:
                    stale += 1
                if step >= 30 and stale >= 3:
                    break
        pert.load_state_dict(state)
        if frozen_hash() != frozen:
            raise ValueError("Frozen basal/decoder changed")
        selected_states[arm] = state
        selections[arm] = {
            "history": history,
            "selected_step": best_step,
            "completed_steps": step,
            "selected_model_sha256": weights_hash(),
            "frozen_parameters_sha256": frozen,
        }
        scores[arm] = {"tune": score(arm, "tune", retain=True)}
        if abs(scores[arm]["tune"]["pearson_delta"] - best) > 2e-6:
            raise ValueError("Selected TUNE replay mismatch")
        print("FINE_TUNE_SELECTED", arm, best_step, step, best, flush=True)
        del opt, z, leaf, state
        torch.cuda.empty_cache()
    # HOLD is instantiated and scored only after both selections are frozen.
    dm.setup("test")
    for arm, edge, ew in arms:
        pert.load_state_dict(selected_states[arm])
        set_edges(edge, ew)
        scores[arm]["hold"] = score(arm, "hold", retain=True)
        print(
            "FINE_TUNE_FINAL",
            arm,
            "TUNE",
            scores[arm]["tune"]["pearson_delta"],
            "HOLD",
            scores[arm]["hold"]["pearson_delta"],
            flush=True,
        )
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
        "selection": selections,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "seed": int(config.seed),
        "metric": "publisher batch-matched Pearson delta; equal perturbation-dose-cell type groups",
        "training": "matched graph-only fine-tuning, identical released weights, all FIT cells, frozen basal and decoder, dropout off",
        "optimizer": {
            "type": "AdamW",
            "lr": 0.001,
            "weight_decay": 0.0,
            "max_updates": 100,
            "min_updates": 30,
            "patience": 3,
            "tune_interval": 10,
        },
        "fit_groups": len(counts),
        "fit_cells_with_controls": sum(counts),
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
