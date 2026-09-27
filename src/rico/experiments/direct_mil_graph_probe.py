"""Two matched, end-to-end KNN/PPI graph arms on the frozen Direct-MIL stack.

Adaptation of the historical sequential operator, not a replay of old scores:
corrected PPI, current FIT response64 seed, query-specific self exclusion across
all two-hop paths, graph output appended to current student, task loss end-to-end.
Only difference between arms is zero versus fixed GenePT node features.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from rico.domain.direct_mil import DirectMILStudent
from rico.eval.metrics import pearson_delta, pearson_rows
from rico.experiments import direct_mil_1500_clean_recovery as base
from rico.experiments.clean_mil_behavior_distill import _ridge_predict
from rico.experiments.direct_mil_text_probe import paired_bootstrap, require_close
from rico.identifiers import load_gene_catalog
from rico.priors.family64 import load_prior_build

SPLITS = ("fit", "tune", "hold")
ARMS = ("graph", "graph_text")
SOURCE = base.EXP / "direct_mil_1500_clean_recovery"
CACHE = base.EXP / "targeted_architecture_audit/36146908076-1"
TEXT = base.EXP / "genept_text_probe/36149256095-1/text_preprocessing.npz"


def build_query_graph(feat, perts, coefficients, family_path, ppi_path, catalog_path,
                      text_path, out, device, *, ppi_features_by_split=None):
    """For every root, remove its response from every local KNN seed.

    A root has four children and sixteen grandchildren. Duplicate nodes retain
    duplicate positions, exactly as evaluating two message steps on the graph.
    Observed FIT neighbors retain their true response and are clamped, matching
    the historical operator. The query root is always treated as unknown, at
    every occurrence in the ego graph. No seed uses observed TUNE/HOLD response.
    No FIT root target appears as a donor anywhere in its depth-two graph.
    """
    catalog = load_gene_catalog(catalog_path)
    ppi = load_prior_build(ppi_path, catalog=catalog)
    row_by_id = {g.hgnc_id: i for i, g in enumerate(catalog.genes)}
    if tuple(ppi.hgnc_ids) != tuple(row_by_id):
        raise ValueError("PPI catalog ordering differs")
    indices = {}
    with np.load(family_path, allow_pickle=False) as z:
        for s in SPLITS:
            suffix = "hold_proxy" if s == "hold" else s
            np.testing.assert_array_equal(z[f"perts_{suffix}"].astype(str), perts[s])
            indices[s] = np.asarray([row_by_id[x] for x in z[f"hgnc_ids_{suffix}"].astype(str)], np.int64)
    all_rows = np.concatenate([indices[s] for s in SPLITS])
    if len(np.unique(all_rows)) != len(catalog.genes) or len(all_rows) != len(catalog.genes):
        raise ValueError("Split rows must partition the graph catalog")
    n, nf = len(catalog.genes), len(indices["fit"])
    if ppi_features_by_split is None:
        ppi_matrix = torch.as_tensor(np.asarray(ppi.matrix, np.float32), device=device)
    else:
        width = ppi_features_by_split["fit"].shape[1]
        ppi_matrix = torch.empty((n, width), dtype=torch.float32, device=device)
        for split in SPLITS:
            block = torch.as_tensor(ppi_features_by_split[split], dtype=torch.float32, device=device)
            if block.shape != (len(indices[split]), width) or not torch.isfinite(block).all():
                raise ValueError("Invalid alternative PPI node features")
            ppi_matrix[indices[split]] = block
    pm = F.normalize(ppi_matrix, dim=1)
    sim = pm @ pm.T
    sim.fill_diagonal_(-torch.inf)
    pval, nbr = torch.topk(sim, k=4, dim=1)
    weight = pval.clamp_min(0).pow(.35)
    weight /= weight.sum(1, keepdim=True).clamp_min(1e-8)

    family = torch.empty((n, 64), device=device)
    node_text = torch.empty((n, 64), device=device)
    with np.load(text_path, allow_pickle=False) as z:
        for s in SPLITS:
            np.testing.assert_array_equal(z[f"perts_{s}"].astype(str), perts[s])
            family[indices[s]] = torch.as_tensor(feat[s][:, :64], device=device)
            node_text[indices[s]] = torch.as_tensor(z[f"text64_{s}"], device=device)
    fit = family[indices["fit"]]
    mean, std = fit.mean(0), fit.std(0, unbiased=False).clamp_min(1e-6)
    normalized = F.normalize((family - mean) / std, dim=1)
    knn_sim = normalized @ normalized[indices["fit"]].T
    # Seventeen stored candidates allow exact top16 after root exclusion.
    kval, kind = torch.topk(knn_sim, k=17, dim=1)

    # Auxiliary response64 only; the frozen response decoder is never modified.
    _, _, vh = np.linalg.svd(coefficients.astype(np.float64), full_matrices=False)
    basis = vh[:64].T.astype(np.float32)
    coords = coefficients @ basis
    cm = coords.mean(0, keepdims=True)
    cs = np.maximum(coords.std(0, keepdims=True), 1e-6)
    values = torch.as_tensor((coords - cm) / cs, device=device)
    fit_row_for_node = torch.full((n,), -1, dtype=torch.long, device=device)
    fit_row_for_node[indices["fit"]] = torch.arange(nf, device=device)
    np.savez_compressed(out / "graph_response_projection.npz", basis=basis, mean=cm, std=cs)

    tensors, saved, audit = {}, {}, {}
    for split in SPLITS:
        root = torch.as_tensor(indices[split], device=device)
        child = nbr[root]
        grandchild = nbr[child]
        nodes = torch.cat((root[:, None], child, grandchild.flatten(1)), 1)
        donor_index = kind[nodes]
        donor_logits = kval[nodes].clone()
        if split == "fit":
            excluded = torch.arange(nf, device=device)[:, None, None]
            donor_logits.masked_fill_(donor_index == excluded, -torch.inf)
        top = torch.topk(donor_logits, 16, dim=-1)
        selected = torch.gather(donor_index, 2, top.indices)
        if split == "fit" and torch.any(selected == excluded):
            raise AssertionError("FIT root response entered its local graph")
        kw = F.softmax(top.values / .18, dim=-1)
        proxy = (kw[..., None] * values[selected]).sum(2)
        observed_index = fit_row_for_node[nodes]
        observed = observed_index >= 0
        if split == "fit":
            observed &= observed_index != torch.arange(nf, device=device)[:, None]
        if observed[:, 0].any():
            raise AssertionError("Query root must be unobserved")
        seeds = torch.where(observed[..., None], values[observed_index.clamp_min(0)], proxy)
        tensors[split] = {
            "seed": seeds, "text": node_text[nodes],
            "root_weight": weight[root], "child_weight": weight[child],
            "observed": observed,
        }
        if not all(torch.isfinite(v).all() for v in tensors[split].values()):
            raise ValueError("Nonfinite graph tensor")
        saved[f"nodes_{split}"] = nodes.cpu().numpy()
        saved[f"knn_donors_{split}"] = selected.cpu().numpy()
        saved[f"root_weight_{split}"] = weight[root].cpu().numpy()
        saved[f"observed_{split}"] = observed.cpu().numpy()
        audit[split] = {"queries": len(root), "nodes_per_query": 21,
                        "seed_donors_per_node": 16,
                        "query_response_excluded_entire_ego_graph": split == "fit",
                        "observed_fit_neighbors_clamped": True,
                        "observed_node_fraction": float(observed.float().mean().cpu()),
                        "graph_rows_without_positive_weight": int((weight[root].sum(1) == 0).sum().cpu())}
    np.savez_compressed(out / "graph_topology_and_donors.npz", **saved)
    base.write_json(out / "graph_diagnostics.json", audit)
    return tensors, audit


class GraphStudent(nn.Module):
    def __init__(self, device):
        super().__init__()
        # Keep the original student initialization byte-equivalent and add a
        # zero-initialized graph input block, as in the earlier text probe.
        self.student = DirectMILStudent(240).to(device)
        base.seed_all(base.SEED + 23)
        original = DirectMILStudent(176).to(device)
        state = original.state_dict()
        w = state["body.0.weight"]
        state["body.0.weight"] = torch.cat((w, torch.zeros((len(w), 64), device=device)), 1)
        self.student.load_state_dict(state)
        self.msg = nn.Linear(64, 64, bias=False).to(device)
        nn.init.eye_(self.msg.weight)
        self.text_projection = nn.Linear(64, 64, bias=False).to(device)
        nn.init.zeros_(self.text_projection.weight)
        self.alpha_logit = nn.Parameter(torch.tensor(math.log(.38 / .62), device=device))

    def forward(self, x, graph, idx, *, use_text):
        seed = graph["seed"][idx]
        text = graph["text"][idx] if use_text else torch.zeros_like(graph["text"][idx])
        observed = graph["observed"][idx]
        seed = seed + self.text_projection(text) * (~observed)[..., None]
        root = seed[:, 0]
        child = seed[:, 1:5]
        grandchild = seed[:, 5:].reshape(-1, 4, 4, 64)
        a = torch.sigmoid(self.alpha_logit)
        child_msg = (graph["child_weight"][idx][..., None] * grandchild).sum(2)
        child_state = torch.where(observed[:, 1:5, None], child,
                                  child + a * self.msg(child_msg - child))
        root_msg = (graph["root_weight"][idx][..., None] * child_state).sum(1)
        state = root + a * self.msg(root_msg - root)
        return self.student(torch.cat((x[idx], state), 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--text-cache", type=Path, default=TEXT)
    parser.add_argument("--stack", type=Path, default=SOURCE / "stack")
    parser.add_argument("--ppi", type=Path, default=SOURCE / "sources/ppi_spectral.npz")
    parser.add_argument("--catalog", type=Path, default=base.PROD / "inputs/regenerated/gene_catalog.json")
    parser.add_argument("--freeze", type=Path, default=Path("configs/frozen_direct_mil_1500_clean_2026-09-25.json"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    base.seed_all(base.SEED)
    frozen = json.loads(args.freeze.read_text())
    diagnostics = json.loads((args.cache / "loader_diagnostics.json").read_text())
    paths = [args.freeze, Path(__file__), Path(base.__file__), args.ppi, args.catalog, args.text_cache]
    paths += [args.stack / p for p in ("family64.npz", "response_target_bundle.npz", "ctrl19_holdout.npz")]
    paths += [args.cache / p for p in ("features.npz", "teacher_keys.npy", "baseline.pt", "loader_diagnostics.json")]
    hashes = {str(p): base.sha(p) for p in paths}
    for name, key in (("family64.npz", "family64_sha256"), ("response_target_bundle.npz", "response_bundle_sha256"),
                      ("ctrl19_holdout.npz", "ctrl19_sha256")):
        if hashes[str(args.stack / name)] != frozen["stack"][key]:
            raise RuntimeError(f"Frozen stack hash mismatch: {name}")
    with np.load(args.cache / "features.npz", allow_pickle=False) as z:
        feat = {s: np.asarray(z[f"input_{s}"], np.float32) for s in SPLITS}
        perts = {s: z[f"perts_{s}"].astype(str) for s in SPLITS}
    with np.load(args.stack / "response_target_bundle.npz", allow_pickle=False) as z:
        coefficients = np.asarray(z["coefficient_targets_fit"], np.float32)
        decoder = np.asarray(z["response_decoder"], np.float32)
        shift_fit = np.asarray(z["gene_shift_fit"], np.float32)
        for s in SPLITS:
            np.testing.assert_array_equal(z[f"perts_{s}"].astype(str), perts[s])
    penalty = float(diagnostics["shift_selection"]["selected"]["penalty"])
    shifts = {}
    with np.load(args.stack / "ctrl19_holdout.npz", allow_pickle=False) as z:
        ctrl_fit = np.asarray(z["ctrl19_fit"], np.float32)
        ctrl_decoder = np.asarray(z["cluster_decoder"], np.float32)
        for s in SPLITS:
            np.testing.assert_array_equal(z[f"perts_{s}"].astype(str), perts[s])
        for s in ("tune", "hold"):
            ctrl = np.asarray(z[f"cluster_probability_{s}"], np.float32) @ ctrl_decoder
            shifts[s] = _ridge_predict(ctrl_fit, shift_fit, ctrl, penalty)
    scoring = base.BASE_ROOT / "global_control_scoring_truth.npz"
    hashes[str(scoring)] = base.sha(scoring)
    with np.load(scoring, allow_pickle=False) as z:
        truth_tune = np.asarray(z["global_delta_tune"], np.float32)
        np.testing.assert_array_equal(z["perts_tune"].astype(str), perts["tune"])
    graph, audit = build_query_graph(feat, perts, coefficients, args.stack / "family64.npz", args.ppi,
                                    args.catalog, args.text_cache, args.out, device)
    manifest = {"files_sha256": hashes, "github_sha": os.environ.get("GITHUB_SHA"),
                "github_run_id": os.environ.get("GITHUB_RUN_ID"), "gpu": torch.cuda.get_device_name(device),
                "epochs": 8, "arms": list(ARMS), "teacher_retrained": False,
                "response_decoder_changed": False, "shift_penalty": penalty,
                "graph": {"ppi_k": 4, "power": .35, "steps": 2, "alpha_init": .38,
                          "knn_k": 16, "knn_temperature": .18, "fit_query_response_excluded_all_local_seeds": True,
                          "observed_fit_nodes_clamped_except_query": True,
                          "unknown_nodes_use_knn_proxy": True,
                          "text_added_only_to_unknown_node_seeds": True,
                          "family64_is_frozen_in_sample_fit": True},
                "adaptation": "Historical sequential KNN-PPI operator with observed FIT response clamping, corrected spectral graph and current auxiliary response64; query-specific LOO hides each FIT query at every occurrence and from every KNN proxy; appended graph64 trained through Direct-MIL task loss. Not exact historical score replay.",
                "limitation": "Exclusion removes direct response seed leakage; frozen supervised Family64/shared response projection still fit on all FIT. PRESS is tested separately.",
                "training": {"temperature": .06, "family_weight": 0., "loss": "coeff_MSE + .2*(1-coeff_corr) + 1-cos_identity"},
                "inference": {"temperature": .20, "family_weight": 4., "support": "all FIT"}}
    base.write_json(args.out / "manifest.json", manifest)
    x = {s: torch.as_tensor(feat[s], device=device) for s in SPLITS}
    family = {s: F.normalize(x[s][:, :64], dim=1) for s in SPLITS}
    keys = F.normalize(torch.as_tensor(np.load(args.cache / "teacher_keys.npy", allow_pickle=False), device=device), dim=1)
    memory = torch.as_tensor(coefficients, device=device)
    results, predictions = {}, {}

    # Verify cached control on the exact current scoring/shift path.
    checkpoint = torch.load(args.cache / "baseline.pt", map_location=device, weights_only=False)
    baseline = DirectMILStudent(176).to(device)
    baseline.load_state_dict(checkpoint["state_dict"])
    baseline.eval()
    predictions["baseline"] = {}
    with torch.no_grad():
        for s in ("tune", "hold"):
            q = F.normalize(baseline(x[s]), dim=1)
            logits = q @ keys.T / .20 + 4. * (family[s] @ family["fit"].T)
            cp = (F.softmax(logits, 1) @ memory).cpu().numpy()
            predictions["baseline"][s] = np.asarray(cp @ decoder.T + shifts[s], np.float32)
    results["baseline"] = {"tune_PearsonDelta": float(pearson_delta(predictions["baseline"]["tune"], truth_tune))}
    require_close(results["baseline"]["tune_PearsonDelta"], frozen["metrics"]["step02_tune_PearsonDelta"], "TUNE baseline")
    for arm in ARMS:
        use_text = arm == "graph_text"
        model = GraphStudent(device)
        opt = torch.optim.AdamW(model.parameters(), lr=base.LR, weight_decay=base.WD, fused=True)
        gen = torch.Generator(device=device).manual_seed(base.SEED + 29)
        history = []
        for epoch in range(1, 9):
            model.train()
            order = torch.randperm(len(x["fit"]), generator=gen, device=device)
            losses = []
            for start in range(0, len(order), base.BATCH):
                idx = order[start:start + base.BATCH]
                ident = model(x["fit"], graph["fit"], idx, use_text=use_text)
                logits = base.logits(ident, keys, x["fit"][idx, :64], x["fit"][:, :64],
                                     temperature=.06, family_weight=0., self_idx=idx)
                pred = base.readout(logits, memory)
                loss = F.mse_loss(pred, memory[idx]) + .20 * (1 - base.rowcorr_t(pred, memory[idx]).mean())
                loss = loss + 1 - F.cosine_similarity(ident, keys[idx], dim=1).mean()
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite loss in {arm} epoch {epoch}")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), base.GRAD_CLIP)
                opt.step()
                losses.append(float(loss.detach().cpu()))
            row = {"arm": arm, "epoch": epoch, "loss": float(np.mean(losses)),
                   "alpha": float(torch.sigmoid(model.alpha_logit).detach().cpu()),
                   "message_update_norm": float((model.msg.weight - torch.eye(64, device=device)).norm().detach().cpu()),
                   "text_weight_norm": float(model.text_projection.weight.norm().detach().cpu())}
            history.append(row)
            print("GRAPH_EPOCH", json.dumps(row), flush=True)
        torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "arm": arm,
                    "epochs": 8, "history": history}, args.out / f"{arm}.pt")
        model.eval()
        predictions[arm] = {}
        with torch.no_grad():
            for s in ("tune", "hold"):
                idx = torch.arange(len(x[s]), device=device)
                q = F.normalize(model(x[s], graph[s], idx, use_text=use_text), dim=1)
                logits = q @ keys.T / .20 + 4. * (family[s] @ family["fit"].T)
                cp = (F.softmax(logits, 1) @ memory).cpu().numpy().astype(np.float32)
                gp = np.asarray(cp @ decoder.T + shifts[s], np.float32)
                predictions[arm][s] = gp
                np.savez_compressed(args.out / f"{arm}_{s}.npz", coefficients=cp, gene_delta=gp, perts=perts[s])
        results[arm] = {"tune_PearsonDelta": float(pearson_delta(predictions[arm]["tune"], truth_tune)),
                        "training_diagnostics": history[-1]}
        print("GRAPH_ARM_TUNE", json.dumps({"arm": arm, **results[arm]}), flush=True)
    all_arms = ("baseline",) + ARMS
    ranking = sorted(all_arms, key=lambda a: results[a]["tune_PearsonDelta"], reverse=True)
    decision = {"selected": ranking[0], "ranking": ranking, "results": results,
                "hold_truth_opened": False, "policy": "Two fixed eight-epoch graph arms; cached verified control; TUNE ranking before HOLD"}
    base.write_json(args.out / "tune_freeze.json", decision)
    print("GRAPH_TUNE_FREEZE", json.dumps(decision), flush=True)
    with np.load(scoring, allow_pickle=False) as z:
        truth_hold = np.asarray(z["global_delta_hold"], np.float32)
        np.testing.assert_array_equal(z["perts_hold"].astype(str), perts["hold"])
    hold_rows = {a: pearson_rows(predictions[a]["hold"], truth_hold) for a in all_arms}
    for arm in all_arms:
        results[arm]["hold_PearsonDelta"] = float(pearson_delta(predictions[arm]["hold"], truth_hold))
        results[arm]["hold_paired_vs_baseline"] = paired_bootstrap(hold_rows[arm], hold_rows["baseline"])
    np.savez_compressed(args.out / "hold_row_scores.npz", perts=perts["hold"], **hold_rows)
    summary = {"selected_before_hold": ranking[0], "results": results, "graph_diagnostics": audit,
               "graph_text_vs_graph_hold": paired_bootstrap(hold_rows["graph_text"], hold_rows["graph"]),
               "interval_scope": "Paired perturbation bootstrap, not training-seed uncertainty", "out": str(args.out)}
    base.write_json(args.out / "summary.json", summary)
    print("GRAPH_FINAL", json.dumps(summary), flush=True)
    require_close(results["baseline"]["hold_PearsonDelta"], frozen["metrics"]["step02_hold_PearsonDelta"], "HOLD baseline")


if __name__ == "__main__":
    main()
