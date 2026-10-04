"""Fixed eight-epoch text-information probe reusing the frozen teacher and stack.

The three arms differ only in appended text features: zero, real, or shuffled.
Text preprocessing uses FIT genes only. No teacher/PPI/response-SVD rebuilding.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rico.domain.archive.direct_mil import DirectMILStudent
from rico.eval.metrics import pearson_delta, pearson_rows
from rico.experiments.archive import direct_mil_1500_clean_recovery as base
from rico.experiments.archive.clean_mil_behavior_distill import _ridge_predict

SPLITS = ("fit", "tune", "hold")
ARMS = ("baseline", "text", "shuffled_text")
SOURCE = base.EXP / "direct_mil_1500_clean_recovery"
DEFAULT_CACHE = base.EXP / "targeted_architecture_audit/36146908076-1"
TOL = 2e-5


def symbol(label):
    """Only explicit single-gene +ctrl notation is accepted; no fuzzy mapping."""
    pieces = str(label).strip().split("+")
    pieces = [p for p in pieces if p.lower() != "ctrl"]
    if len(pieces) != 1 or not pieces[0]:
        raise ValueError(f"Not a supported single-gene perturbation: {label!r}")
    return pieces[0].upper()


def require_close(actual, expected, label):
    if not np.isfinite(actual) or abs(actual - expected) > TOL:
        raise RuntimeError(f"{label}: {actual} != {expected} within {TOL}")


def paired_bootstrap(candidate, baseline):
    valid = np.isfinite(candidate) & np.isfinite(baseline)
    diff = candidate[valid] - baseline[valid]
    if not diff.size:
        raise ValueError("No finite paired perturbations")
    rng = np.random.default_rng(base.SEED)
    means = diff[rng.integers(diff.size, size=(2000, diff.size))].mean(1)
    return {"delta": float(diff.mean()), "ci95": np.quantile(means, [.025, .975]).tolist(),
            "n_pairs": int(diff.size), "wins": int((diff > 0).sum()),
            "losses": int((diff < 0).sum()), "excluded": int((~valid).sum())}


def text_features(path, perts, out, device):
    with np.load(path, allow_pickle=False) as z:
        labels = [symbol(s) for s in z["gene_symbols"].astype(str)]
        raw = np.asarray(z["embeddings"], np.float32)
    if raw.ndim != 2 or len(labels) != len(raw) or not np.isfinite(raw).all():
        raise ValueError("Invalid text embedding axes or nonfinite values")
    if len(set(labels)) != len(labels):
        raise ValueError("Duplicate normalized symbols in text source")
    index = {g: i for i, g in enumerate(labels)}
    rows = {s: np.array([index.get(symbol(g), -1) for g in perts[s]], np.int64) for s in SPLITS}
    present = {s: rows[s] >= 0 for s in SPLITS}
    if int(present["fit"].sum()) < 65:
        raise ValueError("Fewer than 65 FIT genes have text embeddings")
    normalized = raw / np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-12)
    if np.any(np.linalg.norm(raw[rows["fit"][present["fit"]]], axis=1) < 1e-12):
        raise ValueError("Zero-valued text embeddings cannot be treated as covered")
    fit = torch.as_tensor(normalized[rows["fit"][present["fit"]]], device=device)
    mean = fit.mean(0, keepdim=True)
    base.seed_all(base.SEED + 101)
    _, singular, components = torch.pca_lowrank(fit - mean, q=64, center=False, niter=2)
    pivot = components.abs().argmax(0)
    signs = torch.sign(components[pivot, torch.arange(64, device=device)])
    components *= torch.where(signs == 0, torch.ones_like(signs), signs)
    fit_pc = (fit - mean) @ components
    pc_mean = fit_pc.mean(0, keepdim=True)
    pc_std = fit_pc.std(0, unbiased=False, keepdim=True).clamp_min(1e-6)
    output, diagnostics = {}, {}
    rng = np.random.default_rng(base.SEED + 107)
    saved = {"input_mean": mean.cpu().numpy(), "components": components.cpu().numpy(),
             "pc_mean": pc_mean.cpu().numpy(), "pc_std": pc_std.cpu().numpy(),
             "singular_values": singular.cpu().numpy()}
    shuffled = {}
    for s in SPLITS:
        x = np.zeros((len(perts[s]), 64), np.float32)
        covered = np.flatnonzero(present[s])
        text = torch.as_tensor(normalized[rows[s][present[s]]], device=device)
        if covered.size:
            x[covered] = (((text - mean) @ components - pc_mean) / pc_std).cpu().numpy()
            sim = text @ fit.T
            if s == "fit":
                sim.fill_diagonal_(-torch.inf)
            nearest = sim.max(1).values.cpu().numpy()
        else:
            nearest = np.empty(0, np.float32)
        permutation = np.arange(len(x), dtype=np.int64)
        permutation[covered] = rng.permutation(covered)
        output[s], shuffled[s] = x, x[permutation]
        saved.update({f"text64_{s}": x, f"source_row_{s}": rows[s],
                      f"shuffle_index_{s}": permutation, f"perts_{s}": perts[s]})
        diagnostics[s] = {"covered": int(covered.size), "total": len(x),
                          "missing": perts[s][~present[s]].tolist(),
                          "nearest_fit_text_cosine_mean": float(nearest.mean()) if nearest.size else None,
                          "nearest_fit_text_cosine_max": float(nearest.max()) if nearest.size else None,
                          "shuffle_fixed_points_covered": int((permutation[covered] == covered).sum())}
    np.savez_compressed(out / "text_preprocessing.npz", **saved)
    base.write_json(out / "text_diagnostics.json", diagnostics)
    return output, shuffled, diagnostics


def initialized_model(device):
    # Build the expanded architecture before resetting the original RNG stream.
    expanded = DirectMILStudent(240).to(device)
    base.seed_all(base.SEED + 23)
    original = DirectMILStudent(176).to(device)
    state = original.state_dict()
    old = state["body.0.weight"]
    state["body.0.weight"] = torch.cat((old, torch.zeros((old.shape[0], 64), device=device)), 1)
    expanded.load_state_dict(state, strict=True)
    return expanded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text-npz", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--stack", type=Path, default=SOURCE / "stack")
    parser.add_argument("--freeze", type=Path,
                        default=Path("configs/frozen_direct_mil_1500_clean_2026-09-25.json"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    frozen = json.loads(args.freeze.read_text())
    diagnostics = json.loads((args.cache / "loader_diagnostics.json").read_text())
    paths = [args.text_npz, args.freeze, Path(__file__), Path(base.__file__),
             args.stack / "response_target_bundle.npz", args.stack / "ctrl19_holdout.npz"]
    paths += [args.cache / p for p in ("features.npz", "teacher_keys.npy", "baseline.pt",
                                      "loader_diagnostics.json", "teacher.pt")]
    hashes = {str(p): base.sha(p) for p in paths}
    for name, key in (("response_target_bundle.npz", "response_bundle_sha256"),
                      ("ctrl19_holdout.npz", "ctrl19_sha256")):
        if hashes[str(args.stack / name)] != frozen["stack"][key]:
            raise RuntimeError(f"Frozen stack hash mismatch: {name}")
    manifest = {"files_sha256": hashes, "github_sha": os.environ.get("GITHUB_SHA"),
                "github_run_id": os.environ.get("GITHUB_RUN_ID"), "torch": torch.__version__,
                "numpy": np.__version__, "gpu": torch.cuda.get_device_name(device),
                "teacher_retrained": False, "response_svd_recomputed": False,
                "ppi_features_recomputed": False, "text_preprocessing_scope": "covered FIT genes only",
                "shuffle_policy": "Within each split among covered rows; missing mask unchanged",
                "epochs": 8, "training": {"temperature": .06, "family_weight": 0.,
                "loss": "coeff_MSE + 0.2*(1-coeff_corr) + 1-cos_identity"},
                "inference": {"temperature": .20, "family_weight": 4., "support": "all FIT"}}
    source_meta = args.text_npz.with_suffix('.json')
    if source_meta.exists():
        manifest['text_source'] = json.loads(source_meta.read_text())
        if manifest['text_source']['output_sha256'] != hashes[str(args.text_npz)]:
            raise RuntimeError('Prepared GenePT source hash differs from metadata')
    base.write_json(args.out / "manifest.json", manifest)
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
    manifest["files_sha256"][str(scoring)] = base.sha(scoring)
    manifest["shift_penalty_reused"] = penalty
    base.write_json(args.out / "manifest.json", manifest)
    with np.load(scoring, allow_pickle=False) as z:
        truth_tune = np.asarray(z["global_delta_tune"], np.float32)
        np.testing.assert_array_equal(z["perts_tune"].astype(str), perts["tune"])
    text, shuffled, text_diag = text_features(args.text_npz, perts, args.out, device)
    keys = F.normalize(torch.as_tensor(np.load(args.cache / "teacher_keys.npy", allow_pickle=False), device=device), dim=1)
    memory = torch.as_tensor(coefficients, device=device)
    fam = {s: torch.as_tensor(feat[s][:, :64], device=device) for s in SPLITS}
    fam_fit = F.normalize(fam["fit"], dim=1)
    results, predictions = {}, {}
    for arm in ARMS:
        extra = ({s: np.zeros_like(text[s]) for s in SPLITS} if arm == "baseline"
                 else text if arm == "text" else shuffled)
        x = {s: torch.as_tensor(np.concatenate((feat[s], extra[s]), 1), device=device) for s in SPLITS}
        model = initialized_model(device)
        opt = torch.optim.AdamW(model.parameters(), lr=base.LR, weight_decay=base.WD, fused=True)
        gen = torch.Generator(device=device).manual_seed(base.SEED + 29)
        for epoch in range(1, 9):
            order = torch.randperm(len(x["fit"]), generator=gen, device=device)
            losses = []
            for start in range(0, len(order), base.BATCH):
                idx = order[start:start + base.BATCH]
                ident = model(x["fit"][idx])
                logits = base.logits(ident, keys, fam["fit"][idx], fam["fit"],
                                     temperature=.06, family_weight=0., self_idx=idx)
                pred = base.readout(logits, memory)
                loss = (F.mse_loss(pred, memory[idx]) + .20 * (1 - base.rowcorr_t(pred, memory[idx]).mean())
                        + (1 - F.cosine_similarity(ident, keys[idx], dim=1).mean()))
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite loss: {arm} epoch {epoch}")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), base.GRAD_CLIP)
                opt.step()
                losses.append(float(loss.detach().cpu()))
            print("TEXT_EPOCH", json.dumps({"arm": arm, "epoch": epoch, "loss": float(np.mean(losses))}), flush=True)
        torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "epochs": 8, "arm": arm}, args.out / f"{arm}.pt")
        model.eval()
        predictions[arm] = {}
        with torch.no_grad():
            for s in ("tune", "hold"):
                q = F.normalize(model(x[s]), dim=1)
                logits = q @ keys.T / .20 + 4. * (F.normalize(fam[s], dim=1) @ fam_fit.T)
                cp = (torch.softmax(logits, 1) @ memory).cpu().numpy().astype(np.float32)
                gp = np.asarray(cp @ decoder.T + shifts[s], np.float32)
                predictions[arm][s] = gp
                np.savez_compressed(args.out / f"{arm}_{s}.npz", coefficients=cp, gene_delta=gp, perts=perts[s])
        results[arm] = {"tune_PearsonDelta": float(pearson_delta(predictions[arm]["tune"], truth_tune)),
                        "text_weight_norm": float(model.body[0].weight[:, 176:].norm().detach().cpu())}
        if arm == "baseline":
            require_close(results[arm]["tune_PearsonDelta"], frozen["metrics"]["step02_tune_PearsonDelta"], "TUNE baseline")
        print("TEXT_ARM_TUNE", json.dumps({"arm": arm, **results[arm]}), flush=True)
    ranking = sorted(ARMS, key=lambda a: results[a]["tune_PearsonDelta"], reverse=True)
    decision = {"selected": ranking[0], "ranking": ranking, "results": results,
                "hold_truth_opened": False, "policy": "Three fixed eight-epoch arms; TUNE ranking before HOLD"}
    base.write_json(args.out / "tune_freeze.json", decision)
    print("TEXT_TUNE_FREEZE", json.dumps(decision), flush=True)
    with np.load(scoring, allow_pickle=False) as z:
        truth_hold = np.asarray(z["global_delta_hold"], np.float32)
        np.testing.assert_array_equal(z["perts_hold"].astype(str), perts["hold"])
    hold_rows = {a: pearson_rows(predictions[a]["hold"], truth_hold) for a in ARMS}
    for arm in ARMS:
        results[arm]["hold_PearsonDelta"] = float(pearson_delta(predictions[arm]["hold"], truth_hold))
        results[arm]["hold_paired_vs_baseline"] = paired_bootstrap(hold_rows[arm], hold_rows["baseline"])
    np.savez_compressed(args.out / "hold_row_scores.npz", perts=perts["hold"], **hold_rows)
    summary = {"selected_before_hold": ranking[0], "results": results, "text_diagnostics": text_diag,
               "text_vs_shuffled_hold": paired_bootstrap(hold_rows["text"], hold_rows["shuffled_text"]),
               "interval_scope": "Paired perturbation bootstrap only; does not estimate training-seed uncertainty",
               "out": str(args.out)}
    base.write_json(args.out / "summary.json", summary)
    print("TEXT_FINAL", json.dumps(summary), flush=True)
    require_close(results["baseline"]["hold_PearsonDelta"], frozen["metrics"]["step02_hold_PearsonDelta"], "HOLD baseline")


if __name__ == "__main__":
    main()
