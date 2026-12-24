"""Matched frozen representation adapters for released TxPert GAT.

The publisher source, data and checkpoint remain external to this project.
This adapter uses its data module and evaluator, matching exactly the released
K562 split and metric. Only a matched 128→64 affine adapter is fit; publisher weights remain frozen.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch


def fit_pca(values: torch.Tensor, n_fit: int, width: int) -> tuple[torch.Tensor, float]:
    """Fit a fixed-width projection using FIT rows only."""
    x = values.cpu().double()
    x -= x[:n_fit].mean(0)
    _, singular, v = torch.linalg.svd(x[:n_fit], full_matrices=False)
    if singular[width - 1] <= 0:
        raise ValueError("FIT PCA lacks requested rank")
    axes = v[:width]
    axes = axes * axes.gather(1, axes.abs().argmax(1, keepdim=True)).sign()
    return (x @ axes.T).to(values), float(
        singular[:width].square().sum() / singular.square().sum()
    )


def fit_standardize(values: torch.Tensor, n_fit: int) -> torch.Tensor:
    """Freeze the feature normalization on FIT only."""
    return (values - values[:n_fit].mean(0)) / values[:n_fit].std(
        0, unbiased=False
    ).clamp_min(1e-6)


def fit_alignment(
    values: torch.Tensor, target: torch.Tensor, n_fit: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """FIT-only ridge match to original released 64-coordinate perturbation vectors."""
    x, y = values[:n_fit].double(), target[:n_fit].double()
    xm, ym = x.mean(0), y.mean(0)
    a, b = x - xm, y - ym
    w = torch.linalg.solve(
        a.T @ a + 0.001 * n_fit * torch.eye(a.shape[1], dtype=a.dtype, device=a.device),
        a.T @ b,
    )
    return w.T.to(values), (ym - xm @ w).to(values)


def main() -> None:  # noqa: C901
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publisher", type=Path, required=True)
    parser.add_argument("--projection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--representations", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument(
        "--prefix-tune",
        type=Path,
        help="Verified prior 100-step TUNE history only; enables predeclared extension",
    )
    args = parser.parse_args()
    prefix = (
        None if args.prefix_tune is None else json.loads(args.prefix_tune.read_text())
    )
    max_updates, min_updates, patience = (
        (100, 30, 3) if prefix is None else (500, 100, 5)
    )
    if prefix is not None and (
        set(prefix) != {"txpert_hidden", "graph_off", "graph_on"}
        or any(
            [r["step"] for r in rows] != list(range(0, 101, 10))
            for rows in prefix.values()
        )
    ):
        raise ValueError("Expected exact prior 100-update TUNE-only histories")
    # The execution controller admits only the exact checked publisher tree.
    import sys

    sys.path.insert(0, str(args.publisher))
    import gspp.constants as cs
    from gspp.data.datamodule import PertDataModule
    from gspp.data.graphmodule import GSPGraph
    from gspp.evaluation import evaluate
    from gspp.metrics import CELL_TYPE_MEAN_CONTROL, metrics_calculation
    from gspp.predictor import PertPredictor
    from gspp.utils import set_seed
    from omegaconf import OmegaConf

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
    model.model.edge_index = original.to("cuda")
    model.model.edge_weight = weight.to("cuda")
    hidden = []

    def capture(module: torch.nn.Module, args0: tuple[torch.Tensor, ...]) -> None:
        hidden.append(args0[0].detach().clone())

    hook = pert.out_nn.register_forward_pre_hook(capture)
    with torch.no_grad():
        released = pert.forward(model.model.edge_index, model.model.edge_weight)
    hook.remove()
    if released.shape != (9854, 64) or len(hidden) != 1 or hidden[0].shape[0] != 9854:
        raise ValueError("Publisher latent axes differ")
    audit = json.loads(args.audit.read_text())
    if (
        audit["source_sha256"]["model"]
        != "d3e5f0bd29ae451283293be35a49ebe6a055e51ede2b2d73195363c70b2e6461"
        or audit["source_sha256"]["manifest"]
        != "ca14c73a3626500fa0348043c66df3b38894abd0cd3b91a483c65d653590834c"
        or audit["tune_hold_targets_loaded"] is not False
        or audit["fit_graph_observations"] != 733
        or hashlib.file_digest(args.representations.open("rb"), "sha256").hexdigest()
        != audit["representations_sha256"]
    ):
        raise ValueError("Unverified restricted representation archive")
    with np.load(args.representations, allow_pickle=False) as data:
        mapped = np.concatenate(
            [
                np.asarray(projection["split_indices"][split])
                for split in ("fit", "tune", "hold")
            ]
        )
        np.testing.assert_array_equal(data["node_indices"], mapped)
        np.testing.assert_array_equal(
            data["perts"], [projection["node_axis"][i] for i in mapped]
        )
        np.testing.assert_array_equal(
            data["splits"], ["fit"] * 733 + ["tune"] * 82 + ["hold"] * 272
        )
        node = torch.as_tensor(mapped, device="cuda")
        raw = {
            key: torch.as_tensor(data[key], device="cuda")
            for key in ("graph_on", "graph_off")
        }
    latent, variance = fit_pca(hidden[0][node], 733, 128)
    hidden.clear()
    raw["txpert_hidden"] = latent
    if any(v.shape != (1087, 128) or not torch.isfinite(v).all() for v in raw.values()):
        raise ValueError("Matched 128D source representations differ")
    candidates = {k: fit_standardize(v, 733) for k, v in raw.items()}
    # All arms replace exactly the same scored gene coordinates; control and
    # other nodes retain the original released perturbation vectors.
    expected_cells = (101079 + 10691, 30008)
    if (sum(counts), len(counts)) != expected_cells:
        raise ValueError("Publisher FIT cell counts differ")
    dm.val_cell_type_mask = dm.treatment_data.obs[cs.CELL_TYPE] == dm.test_cell_type
    dm.control_data_val = dm.control_data_test
    dm.setup("validate")
    scores, profiles, cache_parity, selections = {}, {}, {}, {}
    selected_states = {}

    def predict_groups(embedding: torch.Tensor, sl: slice) -> torch.Tensor:
        q = (embedding[ids[sl]] * valid[sl, :, None]).sum(1)
        return model.model.decoder(
            torch.cat([z_intrinsic[sl] + q, cntr[sl, model.model.output_dim :]], dim=-1)
        )

    def score(
        arm: str, split: str, embedding: torch.Tensor, retain: bool = False
    ) -> dict[str, Any]:
        original_forward = pert.forward
        loader = dm.val_dataloader if split == "tune" else dm.test_dataloader
        set_seed(int(config.seed))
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

    import time

    with torch.no_grad():
        sl = slice(0, 64)
        direct = model.sample_inference(
            cntr[sl],
            condition_ids[sl],
            torch.zeros((64, 2), device="cuda"),
            ["K562"] * 64,
        )
        grouped = predict_groups(released, sl)
        torch.testing.assert_close(grouped, direct, rtol=0, atol=2e-6)
        cache_parity["released"] = {
            "passed": True,
            "max_abs": float((grouped - direct).abs().max()),
            "absolute_tolerance": 2e-6,
        }
    scores["released"] = {"tune": score("released", "tune", released, retain=True)}
    if abs(scores["released"]["tune"]["pearson_delta"] - 0.5995929837226868) > 2e-6:
        raise ValueError("Released baseline replay differs")
    for arm in ("txpert_hidden", "graph_off", "graph_on"):
        sl = slice(0, 64)
        set_seed(int(config.seed))
        x = candidates[arm]
        adapter = torch.nn.Linear(128, 64, device="cuda")
        w, b = fit_alignment(x, released[node], 733)
        with torch.no_grad():
            adapter.weight.copy_(w)
            adapter.bias.copy_(b)
        opt = torch.optim.AdamW(adapter.parameters(), lr=0.001, weight_decay=0.0)

        def embed() -> torch.Tensor:
            return released.index_copy(0, node, adapter(x))

        with torch.no_grad():
            z = embed()
            alignment = float(
                (z[node[:733]] - released[node[:733]]).square().mean().sqrt()
            )
            if not torch.equal(z[-1], released[-1]):
                raise ValueError("Control embedding changed")
            original_forward = pert.forward
            try:
                pert.forward = types.MethodType(lambda self, *a, **k: z, pert)
                direct = model.sample_inference(
                    cntr[sl],
                    condition_ids[sl],
                    torch.zeros((64, 2), device="cuda"),
                    ["K562"] * 64,
                )
            finally:
                pert.forward = original_forward
            grouped = predict_groups(z, sl)
            torch.testing.assert_close(grouped, direct, rtol=0, atol=2e-6)
            cache_parity[arm] = {
                "passed": True,
                "max_abs": float((grouped - direct).abs().max()),
                "absolute_tolerance": 2e-6,
            }
        baseline = score(arm, "tune", z)["pearson_delta"]
        if prefix is not None and abs(baseline - prefix[arm][0]["tune"]) > 2e-6:
            raise ValueError("Step-zero TUNE prefix differs")
        best, best_step, stale = baseline, 0, 0
        state = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
        history = [{"step": 0, "tune": best}]
        print(
            "ADAPTER",
            arm,
            "step",
            0,
            "TUNE",
            best,
            "FIT_alignment_rmse",
            alignment,
            flush=True,
        )
        for step in range(1, max_updates + 1):
            t = time.monotonic()
            opt.zero_grad(set_to_none=True)
            z = embed()
            leaf = z.detach().requires_grad_(True)
            loss = 0.0
            for start in range(0, len(counts), 64):
                sl = slice(start, start + 64)
                term = (
                    (predict_groups(leaf, sl) - target[sl]).square().mean(1) * mass[sl]
                ).sum()
                term.backward()
                loss += float(term.detach())
            if leaf.grad is None or not torch.isfinite(leaf.grad).all():
                raise ValueError("Invalid adapter gradient")
            z.backward(leaf.grad)
            opt.step()
            if step == 1 or step % 10 == 0:
                print(
                    "ADAPTER",
                    arm,
                    "step",
                    step,
                    "grouped_mse",
                    loss,
                    "seconds",
                    round(time.monotonic() - t, 3),
                    flush=True,
                )
            if step % 10 == 0:
                with torch.no_grad():
                    z = embed()
                tune = score(arm, "tune", z)["pearson_delta"]
                if (
                    prefix is not None
                    and step <= 100
                    and abs(tune - prefix[arm][step // 10]["tune"]) > 2e-6
                ):
                    raise ValueError("Extended repeat TUNE prefix differs")
                history.append({"step": step, "tune": tune})
                print("ADAPTER", arm, "step", step, "TUNE", tune, flush=True)
                if tune > best:
                    best, best_step, stale = tune, step, 0
                    state = {
                        k: v.detach().cpu().clone()
                        for k, v in adapter.state_dict().items()
                    }
                else:
                    stale += 1
                if step >= min_updates and stale >= patience:
                    break
        adapter.load_state_dict(state)
        with torch.no_grad():
            selected_states[arm] = embed().detach().clone()
        h = hashlib.sha256()
        for k, v in sorted(state.items()):
            h.update(k.encode())
            h.update(v.numpy().tobytes())
        selections[arm] = {
            "history": history,
            "selected_step": best_step,
            "completed_steps": step,
            "adapter_sha256": h.hexdigest(),
            "frozen_parameters_sha256": weights_hash(),
            "fit_alignment_rmse": alignment,
            "trainable_parameters": sum(p.numel() for p in adapter.parameters()),
        }
        scores[arm] = {"tune": score(arm, "tune", selected_states[arm], retain=True)}
        if (
            abs(scores[arm]["tune"]["pearson_delta"] - best) > 2e-6
            or weights_hash() != pinned_weights
        ):
            raise ValueError("Selection replay or frozen weights differ")
        print("ADAPTER_SELECTED", arm, best_step, step, best, flush=True)
        del opt, leaf, state
    # HOLD is instantiated only once all matched selections have frozen.
    dm.setup("test")
    for arm in ("released", "txpert_hidden", "graph_off", "graph_on"):
        e = released if arm == "released" else selected_states[arm]
        scores[arm]["hold"] = score(arm, "hold", e, retain=True)
        print(
            "ADAPTER_FINAL",
            arm,
            "TUNE",
            scores[arm]["tune"]["pearson_delta"],
            "HOLD",
            scores[arm]["hold"]["pearson_delta"],
            flush=True,
        )
    if (
        abs(scores["released"]["hold"]["pearson_delta"] - 0.5954940319061279) > 2e-6
        or weights_hash() != pinned_weights
    ):
        raise ValueError("Unadapted released HOLD or frozen model differs")
    report = {
        "same_checkpoint_weights_sha256": pinned_weights,
        "checkpoint_sha256": hashlib.file_digest(
            checkpoint.open("rb"), "sha256"
        ).hexdigest(),
        "publisher_commit": "08d82eea86746b044cf7531f4ec8c5f60e1cb73f",
        "projection_sha256": hashlib.sha256(args.projection.read_bytes()).hexdigest(),
        "representation_audit": audit,
        "cached_prediction_parity": cache_parity,
        "scores": scores,
        "selection": selections,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "seed": int(config.seed),
        "metric": "publisher batch-matched Pearson delta; equal perturbation-dose-cell type groups",
        "training": "matched frozen 128D source representation to 64D TxPert affine adapters; FIT-only alignment and MSE; all publisher weights frozen",
        "optimizer": {
            "type": "AdamW",
            "lr": 0.001,
            "weight_decay": 0.0,
            "max_updates": max_updates,
            "min_updates": min_updates,
            "patience": patience,
            "tune_interval": 10,
        },
        "fit_groups": len(counts),
        "fit_cells_with_controls": sum(counts),
        "fit_alignment": {
            "ridge": 0.001,
            "fit_rows": 733,
            "width": 128,
            "target_width": 64,
            "txpert_hidden_fit_pca_variance": variance,
        },
        "hold_selection": False,
    }
    if prefix is not None:
        report["prefix_tune_sha256"] = hashlib.file_digest(
            args.prefix_tune.open("rb"), "sha256"
        ).hexdigest()
        report["prefix_tune"] = prefix
        report["extension_reason"] = (
            "All three earlier TUNE histories peaked at update100; same protocol continued to 500 with plateau patience5"
        )
    profiles_path = args.output.with_name("delta_profiles.npz")
    np.savez_compressed(profiles_path, **profiles)
    report["delta_profiles_sha256"] = hashlib.file_digest(
        profiles_path.open("rb"), "sha256"
    ).hexdigest()
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
