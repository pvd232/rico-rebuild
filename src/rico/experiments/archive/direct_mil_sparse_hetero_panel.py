"""Matched dense, sparse and AdaPert-loss heterogeneous Direct-MIL students.

This is a fixed-decoder/teacher adaptation, not a reproduction of either paper's
complete system. Statistical labels and losses use matched-control residuals.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from rico.experiments.archive import direct_mil_control64_panel as control
from rico.experiments.archive import direct_mil_sparse_hetero_model as architecture

panel, base = control.panel, control.base
SEEDS, SPLITS = panel.SEEDS, panel.SPLITS
ARMS = ("dense", "sparse", "sparse_adapert")
EPOCHS = (8, 16, 32)
BLOCKS = ("raw_gene_family", "raw_ppi", "raw_grn", "raw_corum")
RELATIONS = ("ppi", "grn", "grn_reverse", "go", "depmap")
ASSET_SHA = "c13c047e095d15f17140226d4ed5c217d0fde6462142de39c5a2d9eb48751a26"
METADATA_SHA = "8d8ca974f10a4bfed6a8c02a26f3b804df5db90dc80c053ff140b6391215bbc3"
CONTROL_SHA = "356be4720c87894b39bf1ad12e822bdd068cf961dee63561f8e5ccafe1e142b8"
# Populated from the independently reviewed FIT-cell extraction receipt.
DEG_SHA = "b25a1777527124eb4148558c5f5632b60d631ccf9d6a2275d41f5694eeb7bef4"
DEG_METADATA_SHA = "e2406d1463cdeb71963c9cf7e178fbf0ce898c57c9767bed0ecc0e391895032a"


def prepare(args):
    if base.sha(Path(control.__file__)) != CONTROL_SHA:
        raise RuntimeError("Control/stack loader changed")
    data_by_arm, probabilities, control_audit = control.prepare(args)
    data = data_by_arm["baseline"]
    del data["legacy"]  # No direct legacy Family64 or PPI112 student input.
    device = data["device"]
    for path, expected in ((args.assets, ASSET_SHA), (args.asset_metadata, METADATA_SHA),
                           (args.deg, DEG_SHA), (args.deg_metadata, DEG_METADATA_SHA)):
        actual = base.sha(path)
        if actual != expected:
            raise RuntimeError("Pinned new input changed: " + str(path))
        data["hashes"][str(path)] = actual
    for path in (Path(__file__), Path(architecture.__file__), Path(control.__file__)):
        data["hashes"][str(path)] = base.sha(path)
    features, masks, edges, indices, audit, normalizers = {}, {}, {}, {}, {}, {}
    with np.load(args.assets, allow_pickle=False) as z:
        genes = z["genes"].astype(str)
        n = len(genes)
        for s in SPLITS:
            idx = np.asarray(z[s + "_indices"], np.int64)
            np.testing.assert_array_equal(z["perts_" + s].astype(str), data["perts"][s])
            np.testing.assert_array_equal(genes[idx], data["hgnc_ids"][s])
            indices[s] = torch.as_tensor(idx, device=device)
        all_indices = torch.cat(list(indices.values())).cpu().numpy()
        if len(all_indices) != n or len(np.unique(all_indices)) != n:
            raise ValueError("Graph universe must partition exactly into FIT/TUNE/HOLD")
        for name in BLOCKS:
            raw = np.asarray(z[name], np.float32)
            mask = np.asarray(z[name + "_mask"], bool)
            if raw.ndim != 2 or len(raw) != n or mask.shape != (n,) or not np.isfinite(raw[mask]).all():
                raise ValueError("Invalid feature block: " + name)
            fit = raw[all_indices[:len(indices["fit"])]][mask[all_indices[:len(indices["fit"])]]].astype(np.float64)
            if len(fit) < 2:
                raise ValueError("Insufficient FIT feature support")
            if name in ("raw_gene_family", "raw_corum"):
                if not np.isin(raw[mask], [0., 1.]).all():
                    raise ValueError("Expected bounded binary annotation: " + name)
                center, scale = np.zeros(raw.shape[1]), 1.
                kind = "bounded_binary_no_standardization"
            else:
                center = fit.mean(0)
                scale = float(np.sqrt(np.mean((fit - center) ** 2)))
                if not np.isfinite(scale) or scale <= 0:
                    raise ValueError("Degenerate continuous block: " + name)
                kind = "FIT_center_shared_block_RMS"
            value = np.zeros_like(raw)
            value[mask] = ((raw[mask] - center) / scale).astype(np.float32)
            features[name] = torch.as_tensor(value, device=device)
            masks[name] = torch.as_tensor(mask, device=device)
            normalizers[name + "_center"] = center
            normalizers[name + "_scale"] = np.asarray(scale)
            audit[name] = {"shape": list(raw.shape), "normalization": kind,
                           "observed_nodes": int(mask.sum()), "scale": scale,
                           "max_absolute_transformed": float(np.abs(value).max()),
                           "FIT_constant_columns": int((fit.std(0) == 0).sum()),
                           "masked_feature_columns": 0}
        genept = np.asarray(z["genept"], np.float32)
        genept_mask = np.asarray(z["genept_mask"], bool)
        if genept.shape != (n, 1536) or not np.isfinite(genept).all():
            raise ValueError("Invalid GenePT")
        genept[~genept_mask] = 0
        data["genept"] = torch.as_tensor(genept, device=device)
        audit["genept"] = {"coverage": int(genept_mask.sum()), "missing_query": "zero vector"}
        for name in RELATIONS:
            edge = np.asarray(z["relation_" + name], np.int64)
            _, degree = panel.normalized_adjacency(edge, n, torch.device("cpu"))
            edges[name] = (torch.as_tensor(edge[0], device=device),
                           torch.as_tensor(edge[1], device=device), torch.ones(edge.shape[1], device=device))
            audit[name] = {"edges": int(edge.shape[1]), "inactive_nodes": int((degree == 0).sum()),
                           "weights": "binary", "direction": "source row0 to destination row1"}
    controls = torch.empty(n, 64, device=device)
    for s in SPLITS:
        controls[indices[s]] = torch.as_tensor(probabilities[s], device=device)
    with np.load(args.deg, allow_pickle=False) as z, np.load(args.stack / "response_target_bundle.npz", allow_pickle=False) as bundle:
        np.testing.assert_array_equal(z["perts_fit"].astype(str), data["perts"]["fit"])
        np.testing.assert_array_equal(z["gene_ids"].astype(str), bundle["response_gene_ids"].astype(str))
        mean = np.asarray(z["matched_mean"], np.float32)
        np.testing.assert_allclose(mean, bundle["matched_delta_fit"], rtol=1e-5, atol=1e-5)
        deg = np.asarray(z["deg_mask"], bool)
        if deg.shape != (len(data["memory"]), len(data["decoder"])) or mean.shape != deg.shape:
            raise ValueError("Statistical DEG shape mismatch")
        counts = np.asarray(z["counts"], np.int64)
        if counts.shape != (len(mean),) or counts.min() < 2:
            raise ValueError("Invalid per-perturbation FIT cell counts")
        delta = float(z["huber_delta"])
        if not np.isfinite(delta) or delta <= 0:
            raise ValueError("Invalid FIT non-DEG Huber delta")
        data.update(deg=torch.as_tensor(deg, device=device),
                    signed_deg=torch.as_tensor(mean * deg, device=device), huber_delta=delta)
        audit["deg"] = {"counts_quantiles": np.quantile(deg.sum(1), [0, .25, .5, .75, 1]).tolist(),
                        "FIT_cells": int(counts.sum()), "huber_delta": delta,
                        "reference": "matched-control residual; no additive global shift"}
    prepared_edges = architecture.prepare_edges(edges, n, device)
    data.update(blocks=features, masks=masks, edges=prepared_edges, indices=indices, controls=controls,
                decoder_t=torch.as_tensor(data["decoder"], device=device), n_nodes=n)
    data["normalizers"] = normalizers
    data["input_audit"] = {"features_graph_DEG": audit, "control64": control_audit}
    return data


def initialize(seed, data):
    base.seed_all(seed + 23)
    return architecture.Model({name: data["blocks"][name].shape[1] for name in BLOCKS}).to(data["device"])


def forward(model, arm, data, rows, generator=None):
    return model(data["blocks"], data["masks"], data["edges"], data["genept"], data["controls"],
                 rows, sparse=arm != "dense", sampler_generator=generator)


def loss_terms(model, arm, data, idx, representations):
    r = representations
    logits = panel.retrieval_logits(r["query"][idx], r["z"][idx], r["z"], data["keys"], self_idx=idx)
    prediction = logits.softmax(1) @ data["memory"]
    mse = F.mse_loss(prediction, data["memory"][idx])
    corr = 1 - base.rowcorr_t(prediction, data["memory"][idx]).mean()
    identity = 1 - F.cosine_similarity(r["query"][idx], data["keys"][idx], dim=1).mean()
    nondeg = prediction.new_zeros(())
    alignment = prediction.new_zeros(())
    if arm == "sparse_adapert":
        # Matched residual labels require matched decoded effects; adding the
        # global control shift here would silently change the biological target.
        decoded = prediction @ data["decoder_t"].T
        element = F.huber_loss(decoded, torch.zeros_like(decoded), reduction="none", delta=data["huber_delta"])
        nondeg = (element * (~data["deg"][idx])).sum(1).mean()
        target = data["signed_deg"][idx]
        valid = target.square().sum(1) > 0
        projected = model.project_delta(target)
        alignment_rows = 2 * (1 - F.cosine_similarity(r["context"][idx], projected, dim=1))
        alignment = (alignment_rows * valid).sum() / valid.sum().clamp_min(1)
    total = mse + .2 * corr + identity + .01 * nondeg + .1 * alignment
    return {"total": total, "coefficient_MSE": mse, "coefficient_corr": corr, "teacher_identity": identity,
            "nonDEG_Huber_sum": nondeg, "signed_DEG_alignment": alignment}


def stats(value):
    x = value.detach()
    unit = F.normalize(x, dim=1)
    centered = x - x.mean(0)
    singular = torch.linalg.svdvals(centered)
    return {"coordinate_std_mean": float(x.std(0, unbiased=False).mean().cpu()),
            "centered_stable_rank": float((singular.square().sum() / singular.square().max().clamp_min(1e-12)).cpu()),
            "zero_norm_rows": int((x.norm(dim=1) == 0).sum().cpu()),
            "pairwise_cosine": float(((unit.sum(0).square().sum() - unit.square().sum()) / (len(x) * (len(x) - 1))).cpu())}


@torch.no_grad()
def predictions(model, arm, data):
    model.eval()
    r = forward(model, arm, data, torch.arange(data["n_nodes"], device=data["device"]))
    fit_z = r["z"][data["indices"]["fit"]]
    outputs, diagnostics = {}, {}
    for split in SPLITS:
        rows = data["indices"][split]
        query, z = r["query"][rows], r["z"][rows]
        logits = panel.retrieval_logits(query, z, fit_z, data["keys"],
                                        self_idx=torch.arange(len(rows), device=rows.device) if split == "fit" else None)
        coef = (logits.softmax(1) @ data["memory"]).cpu().numpy().astype(np.float32)
        outputs[split] = {"perts": data["perts"][split], "coefficients": coef,
                          "identity_z": z.cpu().numpy(), "student_query": query.cpu().numpy()}
        if split != "fit":
            outputs[split]["gene_delta"] = np.asarray(coef @ data["decoder"].T + data["shifts"][split], np.float32)
        if not all(np.isfinite(v).all() for k, v in outputs[split].items() if k != "perts"):
            raise RuntimeError("Nonfinite prediction")
        diagnostics[split] = {"identity": stats(z), "query": stats(query), "context": stats(r["context"][rows]),
                              "selected_count_quantiles": np.quantile(r["counts"][rows].cpu().numpy(), [0, .25, .5, .75, 1]).tolist(),
                              "fallback_fraction": float(r["fallback"][rows].float().mean().cpu())}
    diagnostics["FIT_loo_coefficient_rowcorr"] = float(panel.pearson_rows(outputs["fit"]["coefficients"], data["memory"].cpu().numpy()).mean())
    projected = model.project_delta(data["signed_deg"])
    diagnostics["signed_target_projection"] = stats(projected)
    # Measure trained semantic conditioning with graph representations fixed.
    # This intervention uses external text only, not any response labels.
    permuted_context, permuted_probability, _, _ = model.context_selector(
        r["node_embeddings"], data["genept"].roll(1, 0),
        torch.arange(data["n_nodes"], device=data["device"]), arm != "dense")
    diagnostics["trained_semantic_sensitivity"] = {
        "intervention": "cyclically permute GenePT rows with encoded graph held fixed",
        "probability_mean_absolute_change": float((r["probabilities"] - permuted_probability).abs().mean().cpu()),
        "context_mean_row_l2_change": float((r["context"] - permuted_context).norm(dim=1).mean().cpu()),
        "context_mean_coordinate_std": float(r["context"].std(0, unbiased=False).mean().cpu())}
    weights = r["relation_weights"]
    inactive = weights.masked_select(~r["active_relations"][None].expand_as(weights))
    diagnostics["relations"] = {
        "mean_weights_by_layer": weights.mean(1).cpu().tolist(), "order": list(RELATIONS),
        "inactive_mass_max": float(inactive.abs().max().cpu()) if inactive.numel() else 0.}
    return outputs, diagnostics


def save(model, arm, seed, epoch, data, args, history):
    folder = args.out / "runs" / arm / str(seed) / str(epoch)
    folder.mkdir(parents=True)
    checkpoint = folder / "model.pt"
    torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "arm": arm, "seed": seed, "epoch": epoch, "history": history}, checkpoint)
    outputs, diagnostics = predictions(model, arm, data)
    for split, output in outputs.items():
        np.savez_compressed(folder / (split + ".npz"), **output)
    row = {"arm": arm, "seed": seed, "epoch": epoch, "checkpoint": str(checkpoint),
           "checkpoint_sha256": base.sha(checkpoint), "diagnostics": diagnostics,
           "tune_PearsonDelta": float(panel.pearson_delta(outputs["tune"]["gene_delta"], data["truth_tune"])),
           "training": history[-1]}
    base.write_json(folder / "result.json", row)
    print("HETERO_CHECKPOINT", json.dumps({k: row[k] for k in ("arm", "seed", "epoch", "tune_PearsonDelta")}), flush=True)
    return row


def train(arm, seed, data, args):
    model = initialize(seed, data)
    opt = torch.optim.AdamW(model.parameters(), lr=base.LR, weight_decay=base.WD, fused=True)
    order_rng = torch.Generator(device=data["device"]).manual_seed(seed + 29)
    sampler_rng = torch.Generator(device=data["device"]).manual_seed(seed + 173)
    history, checkpoints = [], {}
    started = time.monotonic()
    for epoch in range(1, EPOCHS[-1] + 1):
        model.train()
        order = torch.randperm(len(data["memory"]), generator=order_rng, device=data["device"])
        totals, selection, fallback, selector_gradients = [], [], [], []
        for start in range(0, len(order), base.BATCH):
            idx = order[start:start + base.BATCH]
            r = forward(model, arm, data, data["indices"]["fit"], sampler_rng)
            terms = loss_terms(model, arm, data, idx, r)
            if not torch.isfinite(torch.stack(list(terms.values()))).all():
                raise RuntimeError("Nonfinite loss")
            opt.zero_grad(set_to_none=True)
            terms["total"].backward()
            selector_gradients.append(model.context_selector.score.weight.grad.detach().norm())
            if epoch == 1 and start == 0:
                gradients = {name: float(p.grad.norm().cpu()) for name, p in model.named_parameters() if p.grad is not None}
                base.write_json(args.out / f"initial_gradients_{arm}_{seed}.json", gradients)
                print("HETERO_FIRST_BACKWARD", arm, seed, time.monotonic() - started,
                      torch.cuda.max_memory_allocated() / 2**30, flush=True)
            torch.nn.utils.clip_grad_norm_(model.parameters(), base.GRAD_CLIP, error_if_nonfinite=True)
            opt.step()
            totals.append(torch.stack([t.detach() for t in terms.values()]))
            selection.append(r["counts"].float().mean().detach())
            fallback.append(r["fallback"].float().mean().detach())
        row = dict(zip(terms, torch.stack(totals).mean(0).cpu().tolist()), epoch=epoch,
                   elapsed_seconds=time.monotonic() - started,
                   noisy_train_selected_mean=float(torch.stack(selection).mean().cpu()),
                   noisy_train_fallback=float(torch.stack(fallback).mean().cpu()),
                   selector_gradient_norm_mean=float(torch.stack(selector_gradients).mean().cpu()))
        history.append(row)
        print("HETERO_EPOCH", json.dumps({"arm": arm, "seed": seed, **row}), flush=True)
        if epoch in EPOCHS:
            checkpoints[str(epoch)] = save(model, arm, seed, epoch, data, args, history)
    return checkpoints


def verify(args):
    manifest = panel.read_json(args.out / "manifest.json")
    for p, expected in {**manifest["files_sha256"], **manifest["outputs_sha256"]}.items():
        if base.sha(Path(p)) != expected:
            raise RuntimeError("Changed source/input/output: " + p)
    data = prepare(args)
    freeze = panel.read_json(args.out / "tune_freeze.json")
    errors = {}
    for arm in ARMS:
        for seed in SEEDS:
            folder = args.out / "runs" / arm / str(seed) / str(freeze["epochs"][arm])
            model = initialize(seed, data)
            model.load_state_dict(torch.load(folder / "model.pt", map_location=data["device"], weights_only=False)["state_dict"], strict=True)
            output, _ = predictions(model, arm, data)
            for split in SPLITS:
                with np.load(folder / (split + ".npz"), allow_pickle=False) as z:
                    np.testing.assert_array_equal(z["perts"].astype(str), output[split]["perts"])
                    for field in output[split]:
                        if field == "perts":
                            continue
                        error = float(np.max(np.abs(z[field] - output[split][field])))
                        if error > 1e-5:
                            raise RuntimeError(f"Replay mismatch {arm}/{seed}/{split}/{field}: {error}")
                        errors[f"{arm}/{seed}/{split}/{field}"] = error
            del model
    base.write_json(args.out / "runner_verification.json", {"verified": True, "models": 9,
                    "max_absolute_errors": errors, "tolerance": 1e-5, "host": platform.node(),
                    "github_sha": os.environ.get("GITHUB_SHA")})
    print("HETERO_VERIFIED", max(errors.values()), flush=True)


def self_test():
    torch.manual_seed(47)
    n = 5
    model = architecture.Model({"fixture": 3}, hidden=8, layers=1, heads=2, dropout=0.)
    query = F.normalize(torch.randn(n, 8), dim=1)
    representation = {"query": query, "z": torch.randn(n, 8), "context": torch.randn(n, 8)}
    data = {"keys": F.normalize(torch.randn(n, 8), dim=1), "memory": torch.randn(n, 7),
            "decoder_t": torch.randn(5000, 7), "deg": torch.zeros(n, 5000, dtype=torch.bool),
            "signed_deg": torch.zeros(n, 5000), "huber_delta": .12}
    data["deg"][:, :100] = True
    data["signed_deg"][:, :100] = torch.randn(n, 100)
    idx = torch.arange(n)
    terms = loss_terms(model, "sparse_adapert", data, idx, representation)
    assert all(torch.isfinite(v) for v in terms.values())
    assert terms["nonDEG_Huber_sum"] > 0 and terms["signed_DEG_alignment"] > 0
    data["shifts"] = {"fit": torch.full((n, 5000), 1e9)}
    changed = loss_terms(model, "sparse_adapert", data, idx, representation)
    assert all(torch.equal(terms[k], changed[k]) for k in terms), "Global shift leaked into matched-reference losses"
    data["deg"][:] = True
    data["signed_deg"].zero_()
    zero = loss_terms(model, "sparse_adapert", data, idx, representation)
    assert zero["nonDEG_Huber_sum"] == 0 and zero["signed_DEG_alignment"] == 0
    dense = loss_terms(model, "dense", data, idx, representation)
    assert dense["nonDEG_Huber_sum"] == 0 and dense["signed_DEG_alignment"] == 0
    assert stats(torch.zeros(3, 8))["pairwise_cosine"] == 0
    report = {"passed": True, "matched_reference_shift_invariant": True,
              "empty_auxiliary_sets_finite": True, "loss_arm_isolation": True}
    print("HETERO_LOSS_SELF_TEST", json.dumps(report), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--original", type=Path, default=control.ORIGINAL)
    parser.add_argument("--cache", type=Path, default=panel.CACHE)
    parser.add_argument("--stack", type=Path, default=panel.SOURCE / "stack")
    parser.add_argument("--freeze", type=Path, default=Path("configs/frozen_direct_mil_1500_clean_2026-09-25.json"))
    parser.add_argument("--assets", type=Path, default=control.ORIGINAL / "assets/assets.npz")
    parser.add_argument("--asset-metadata", type=Path, default=control.ORIGINAL / "assets/metadata.json")
    parser.add_argument("--deg", type=Path, default=base.EXP / "sparse_hetero_inputs/deg_assets.npz")
    parser.add_argument("--deg-metadata", type=Path, default=base.EXP / "sparse_hetero_inputs/metadata.json")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test(); return
    if args.out is None:
        parser.error("--out is required")
    if args.verify:
        verify(args); return
    if args.out.exists() and any(args.out.iterdir()):
        raise RuntimeError("Fresh output directory required")
    args.out.mkdir(parents=True, exist_ok=True)
    policy = {"arms": list(ARMS), "seeds": list(SEEDS), "checkpoint_epochs": list(EPOCHS), "new_fits": 9,
              "optimizer": {"lr": base.LR, "weight_decay": base.WD, "batch_size": base.BATCH, "grad_clip": base.GRAD_CLIP},
              "selector": {"temperature": 1., "threshold": "1/N", "training": "Gumbel threshold with cardinality-matched softmax straight-through derivative", "evaluation": "deterministic"},
              "loss": {"nonDEG_weight": .01, "nonDEG_reduction": "sum genes then mean perturbations", "alignment_weight": .1,
                       "alignment": "2*(1-cos), signed FIT DEG projection", "reference": "matched control"},
              "initialization": "identical weights and dropout RNG per paired seed; independent sampler RNG",
              "remaining_family_dependencies": ["predicted Control64", "fixed additive shift", "historical frozen teacher"],
              "selection": "Per-arm epoch maximizing 3-seed mean TUNE; highest mean arm eligible if wins dense in >=2/3 TUNE seeds; else dense",
              "hold_status": "previously observed development HOLD; opened only after TUNE freeze in this run",
              "canonical_seed": SEEDS[0], "production_promotion": False}
    base.write_json(args.out / "predeclared_policy.json", policy)
    base.write_json(args.out / "model_self_test.json", architecture.self_test())
    base.write_json(args.out / "loss_self_test.json", self_test())
    data = prepare(args)
    base.write_json(args.out / "input_audit.json", data["input_audit"])
    np.savez_compressed(args.out / "normalizers.npz", **data["normalizers"])
    results = {arm: {} for arm in ARMS}
    for seed in SEEDS:
        for arm in ARMS:
            results[arm][str(seed)] = train(arm, seed, data, args)
    epochs = {arm: max(EPOCHS, key=lambda e: np.mean([results[arm][str(s)][str(e)]["tune_PearsonDelta"] for s in SEEDS])) for arm in ARMS}
    selected = {a: {str(s): results[a][str(s)][str(epochs[a])] for s in SEEDS} for a in ARMS}
    means = {a: float(np.mean([r["tune_PearsonDelta"] for r in selected[a].values()])) for a in ARMS}
    eligible = ["dense"] + [a for a in ARMS[1:] if means[a] > means["dense"] and sum(selected[a][str(s)]["tune_PearsonDelta"] > selected["dense"][str(s)]["tune_PearsonDelta"] for s in SEEDS) >= 2]
    chosen = max(eligible, key=means.get)
    freeze = {"epochs": epochs, "selected_arm": chosen, "mean_TUNE": means, "eligible": eligible,
              "canonical_seed": SEEDS[0], "hold_truth_opened": False, "production_promotion": False}
    base.write_json(args.out / "tune_freeze.json", freeze)
    with np.load(data["scoring"], allow_pickle=False) as z:
        truth = np.asarray(z["global_delta_hold"], np.float32)
        np.testing.assert_array_equal(z["perts_hold"].astype(str), data["perts"]["hold"])
    scores, aggregate = {}, {}
    for arm in ARMS:
        scores[arm] = []
        for seed in SEEDS:
            row = selected[arm][str(seed)]
            folder = Path(row["checkpoint"]).parent
            with np.load(folder / "hold.npz", allow_pickle=False) as z:
                score = panel.pearson_rows(z["gene_delta"], truth)
            scores[arm].append(score)
            row["hold_PearsonDelta"] = float(score.mean())
            base.write_json(folder / "result.json", row)
        scores[arm] = np.stack(scores[arm])
        aggregate[arm] = {s: {"mean": float(np.mean([r[s + "_PearsonDelta"] for r in selected[arm].values()])),
                               "sample_sd": float(np.std([r[s + "_PearsonDelta"] for r in selected[arm].values()], ddof=1))} for s in ("tune", "hold")}
    uncertainty = {a + "_minus_" + b: panel.paired_uncertainty(scores[a], scores[b])
                   for a, b in (("sparse", "dense"), ("sparse_adapert", "sparse"), ("sparse_adapert", "dense"))}
    np.savez_compressed(args.out / "hold_row_scores.npz", perts=data["perts"]["hold"], seeds=np.asarray(SEEDS), **scores)
    summary = {"selection": freeze, "aggregate": aggregate, "paired_hold_uncertainty": uncertainty,
               "selected_results": selected, "all_checkpoints": results, "new_fits": 9, "production_promotion": False}
    base.write_json(args.out / "summary.json", summary)
    outputs = {str(p): base.sha(p) for p in args.out.rglob("*") if p.is_file()}
    base.write_json(args.out / "manifest.json", {"files_sha256": data["hashes"], "outputs_sha256": outputs,
                    "host": platform.node(), "github_sha": os.environ.get("GITHUB_SHA"), "gpu": torch.cuda.get_device_name()})
    print("HETERO_FINAL", json.dumps({"selection": freeze, "aggregate": aggregate, "uncertainty": uncertainty}), flush=True)


if __name__ == "__main__":
    main()
