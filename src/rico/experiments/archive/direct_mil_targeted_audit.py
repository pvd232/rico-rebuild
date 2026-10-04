"""Three fixed K=1 arms: parity, train/scorer alignment, then gene-Pearson loss.

Upstream FIT predictions are in-sample, NOT out-of-fold. This is an initial
diagnostic, not a claim of OOF training. HOLD is scored only after TUNE freeze.
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import platform
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rico.domain.archive.direct_mil import DirectMILStudent
from rico.eval.metrics import pearson_delta, pearson_rows
from rico.experiments.archive import direct_mil_1500_clean_recovery as base
from rico.experiments.archive.clean_mil_behavior_distill import _ridge_predict

SOURCE = base.EXP / "direct_mil_1500_clean_recovery"
ARMS = (("baseline", .06, 0., False), ("aligned", .20, 4., False),
        ("aligned_gene", .20, 4., True))
TOL = 2e-5


def require_close(actual, expected, label):
    if not np.isfinite(actual) or abs(actual - expected) > TOL:
        raise RuntimeError(f"{label} parity failed: actual={actual}, expected={expected}, tolerance={TOL}")


def paired_bootstrap(candidate, baseline):
    valid = np.isfinite(candidate) & np.isfinite(baseline)
    diff = candidate[valid] - baseline[valid]
    if not len(diff):
        raise ValueError("No finite paired HOLD rows")
    rng = np.random.default_rng(base.SEED)
    means = diff[rng.integers(len(diff), size=(2000, len(diff)))].mean(axis=1)
    return {"delta": float(diff.mean()), "ci95": np.quantile(means, [.025, .975]).tolist(),
            "n_pairs": int(len(diff)), "excluded": int((~valid).sum()),
            "wins": int((diff > 0).sum()), "losses": int((diff < 0).sum()),
            "ties": int((diff == 0).sum()), "replicates": 2000}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path,
                        default=Path("configs/frozen_direct_mil_1500_clean_2026-09-25.json"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    run = os.environ.get("GITHUB_RUN_ID")
    if args.out is None and not run:
        parser.error("Set --out outside GitHub Actions")
    out = args.out or base.EXP / "direct_mil_targeted_audit" / f"{run}-{os.environ.get('GITHUB_RUN_ATTEMPT', '1')}"
    out.mkdir(parents=True, exist_ok=False)  # Never overwrite previous experiment artifacts.
    frozen = json.loads(args.freeze.read_text())
    stack, device = SOURCE / "stack", torch.device("cuda")
    paths = {"control_state_sha256": base.STATE_ROOT / "control_state.npz",
             "control_state_metadata_sha256": base.STATE_ROOT / "control_state.json",
             "family64_sha256": stack / "family64.npz",
             "ctrl19_sha256": stack / "ctrl19_holdout.npz",
             "response_bundle_sha256": stack / "response_target_bundle.npz"}
    hashes = {key: base.sha(path) for key, path in paths.items()}
    for key, actual in hashes.items():
        if actual != frozen["stack"][key]:
            raise RuntimeError(f"Pinned artifact hash mismatch: {paths[key]}: {actual} != {frozen['stack'][key]}")
    source_paths = {Path(__file__), args.freeze, Path(base.__file__)}
    source_paths.update(Path(inspect.getfile(obj)) for obj in
                        (base._load_data, base.PrivilegedTeacher, DirectMILStudent, _ridge_predict, pearson_delta))
    manifest = {"pinned_stack": hashes, "files": {str(p): base.sha(p) for p in source_paths},
                "ppi_union_sha256": base.sha(SOURCE / "sources/ppi_union.npz"),
                "github_sha": os.environ.get("GITHUB_SHA"), "github_run_id": run,
                "python": platform.python_version(), "numpy": np.__version__,
                "torch": torch.__version__, "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(device)}
    base.write_json(out / "manifest.json", manifest)
    data = base._load_data(stack_root=stack, scoring_path=base.BASE_ROOT / "global_control_scoring_truth.npz",
                          teacher_root=SOURCE / "teacher1500", max_cells=base.MAX_CELLS, device=device)
    manifest["loader_sources"] = data.diagnostics["source_sha256"]
    base.write_json(out / "manifest.json", manifest)
    base.write_json(out / "loader_diagnostics.json", data.diagnostics)
    family = {s: np.asarray(data.identity[s], np.float32) for s in ("fit", "tune", "hold")}
    ppi = base.ppi112_features(stack / "family64.npz", SOURCE / "sources/ppi_union.npz")
    feat = {s: np.concatenate((family[s], ppi[s]), 1).astype(np.float32) for s in family}
    np.savez_compressed(out / "features.npz", **{f"input_{s}": a for s, a in feat.items()},
                        **{f"perts_{s}": p for s, p in data.perts.items()})
    teacher, keys_np, teacher_meta = base.teacher_bank(data, device)
    teacher_meta["frozen_reference_fit_loo_coeff_rowcorr"] = frozen["teacher"]["teacher_fit_loo_coeff_rowcorr"]
    teacher_meta["difference_from_frozen_reference"] = teacher_meta["fit_loo_coeff_rowcorr"] - frozen["teacher"]["teacher_fit_loo_coeff_rowcorr"]
    teacher_meta["note"] = "Frozen teacher diagnostic may describe a different checkpoint; baseline score parity is authoritative."
    base.write_json(out / "teacher_metadata.json", teacher_meta)
    torch.save({"state_dict": {k: v.detach().cpu() for k, v in teacher.state_dict().items()},
                "metadata": teacher_meta}, out / "teacher.pt")
    np.save(out / "teacher_keys.npy", keys_np, allow_pickle=False)
    del teacher
    with np.load(stack / "ctrl19_holdout.npz", allow_pickle=False) as z:
        ctrl_fit = np.asarray(z["ctrl19_fit"], np.float32)
        pred_ctrl_fit = np.asarray(z["cluster_probability_fit"], np.float32) @ np.asarray(z["cluster_decoder"], np.float32)
    penalty = float(data.diagnostics["shift_selection"]["selected"]["penalty"])
    shift_fit_pred = _ridge_predict(ctrl_fit, data.shift_fit, pred_ctrl_fit, penalty)
    with np.load(data.scoring_path, allow_pickle=False) as z:
        truth_fit = np.asarray(z["global_delta_fit"], np.float32)
        if not np.array_equal(z["perts_fit"].astype(str), data.perts["fit"]):
            raise ValueError("FIT scoring axis mismatch")
    np.savez_compressed(out / "fit_shift.npz", predicted=shift_fit_pred, predicted_control=pred_ctrl_fit)
    shift_contract = {"penalty": penalty, "training": "actual FIT control -> observed FIT shift ridge",
                      "prediction": "cluster_probability_fit @ cluster_decoder -> same ridge",
                      "own_observed_shift_added_to_prediction": False, "upstream_fit_predictions_are_oof": False,
                      "limitation": "Upstream FIT predictions are in-sample; initial diagnostic only."}
    base.write_json(out / "shift_contract.json", shift_contract)
    keys = F.normalize(torch.as_tensor(keys_np, device=device), dim=1)
    fam = torch.as_tensor(family["fit"], device=device)
    fam_fit = F.normalize(fam, dim=1)
    memory = torch.as_tensor(np.asarray(data.coeff["fit"], np.float32), device=device)
    coeff = torch.as_tensor(data.coeff["fit"], device=device)
    x = torch.as_tensor(feat["fit"], device=device)
    decoder = torch.as_tensor(data.decoder, device=device)
    shift = torch.as_tensor(shift_fit_pred, device=device)
    truth = torch.as_tensor(truth_fit, device=device)
    results, predictions, gradient_diagnostics = {}, {}, {}
    for name, temperature, weight, gene_loss in ARMS:
        # Exact frozen parity initialization, optimizer, shuffle stream and eight-epoch budget.
        base.seed_all(base.SEED + 23)
        model = DirectMILStudent(176).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=base.LR, weight_decay=base.WD, fused=True)
        gen = torch.Generator(device=device); gen.manual_seed(base.SEED + 29)
        for epoch in range(1, 9):
            order = torch.randperm(len(x), generator=gen, device=device)
            for st in range(0, len(x), base.BATCH):
                idx = order[st:st + base.BATCH]
                ident = model(x[idx])
                logits = base.logits(ident, keys, fam[idx], fam, temperature=temperature,
                                     family_weight=weight, self_idx=idx)
                pred = base.readout(logits, memory)
                corr = (base.rowcorr_t(pred @ decoder.T + shift[idx], truth[idx]) if gene_loss
                        else base.rowcorr_t(pred, coeff[idx]))
                loss = F.mse_loss(pred, coeff[idx]) + .20 * (1 - corr.mean()) + (1 - F.cosine_similarity(ident, keys[idx], dim=1).mean())
                if name == "baseline" and epoch == 1 and st == 0:
                    terms = {"coefficient_MSE": F.mse_loss(pred, coeff[idx]),
                             "weighted_coefficient_correlation": .20 * (1 - corr.mean()),
                             "cosine_identity": 1 - F.cosine_similarity(ident, keys[idx], dim=1).mean(),
                             "weighted_gene_Pearson": .20 * (1 - base.rowcorr_t(pred @ decoder.T + shift[idx], truth[idx]).mean())}
                    gradient_diagnostics = {k: {"loss": float(v.detach().cpu()),
                        "gradient_norm_wrt_student_output": float(torch.autograd.grad(v, ident, retain_graph=True)[0].norm().cpu())}
                        for k, v in terms.items()}
                    base.write_json(out / "baseline_first_batch_gradients.json", gradient_diagnostics)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"{name} nonfinite loss at epoch {epoch}")
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), base.GRAD_CLIP); opt.step()
        torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "epochs": 8, "temperature": temperature, "family_weight": weight,
                    "gene_correlation_loss": gene_loss}, out / f"{name}.pt")
        model.eval()
        predictions[name] = {}
        with torch.no_grad():
            for split in ("tune", "hold"):
                q = F.normalize(model(torch.as_tensor(feat[split], device=device)), dim=1)
                fq = F.normalize(torch.as_tensor(family[split], device=device), dim=1)
                logits = (q @ keys.T) / .20 + 4.0 * (fq @ fam_fit.T)
                cp = (torch.softmax(logits, 1) @ memory).cpu().numpy().astype(np.float32)
                sp = data.shift_tune_pred if split == "tune" else data.shift_hold_pred
                gp = np.asarray(cp @ data.decoder.T + sp, np.float32)
                predictions[name][split] = (cp, gp)
                np.savez_compressed(out / f"{name}_{split}.npz", coefficients=cp, gene_delta=gp,
                                    perts=data.perts[split])
        results[name] = {"tune_PearsonDelta": float(pearson_delta(predictions[name]["tune"][1], data.truth_tune)),
                         "epochs": 8, "train_temperature": temperature, "train_family_weight": weight,
                         "correlation_loss": "gene" if gene_loss else "coefficient"}
        if name == "baseline":
            require_close(results[name]["tune_PearsonDelta"], frozen["metrics"]["step02_tune_PearsonDelta"], "TUNE baseline")
        print("TARGETED_ARM_TUNE", json.dumps({"arm": name, **results[name]}, sort_keys=True), flush=True)
    cp, gp = predictions["baseline"]["tune"]
    decoded, true_decoded = cp @ data.decoder.T, data.coeff["tune"] @ data.decoder.T
    diagnostics = {"pred_coeff_pred_shift": pearson_delta(gp, data.truth_tune),
                   "pred_coeff_no_shift": pearson_delta(decoded, data.truth_tune),
                   "pred_coeff_true_shift_ORACLE": pearson_delta(decoded + data.shift_tune_truth, data.truth_tune),
                   "true_coeff_pred_shift_ORACLE": pearson_delta(true_decoded + data.shift_tune_pred, data.truth_tune),
                   "true_coeff_true_shift_ORACLE": pearson_delta(true_decoded + data.shift_tune_truth, data.truth_tune),
                   "coefficient_Pearson": pearson_delta(cp, data.coeff["tune"]),
                   "predicted_shift_Pearson": pearson_delta(data.shift_tune_pred, data.shift_tune_truth),
                   "counts": {"fit": len(x), "tune": len(cp), "hold": len(data.perts["hold"]),
                              "genes": int(data.decoder.shape[0]), "coefficient_width": int(coeff.shape[1]),
                              "finite_tune_rows": int(np.isfinite(pearson_rows(gp, data.truth_tune)).sum())},
                   "oracle_scores_used_for_selection": False}
    ranking = sorted(results, key=lambda name: results[name]["tune_PearsonDelta"], reverse=True)
    decision = {"ranking": ranking, "selected": ranking[0], "results": results,
                "policy": "All three fixed final epochs; choose highest TUNE only; no retuning after HOLD.",
                "hold_truth_opened": False}
    base.write_json(out / "tune_diagnostics.json", diagnostics)
    base.write_json(out / "tune_freeze.json", decision)
    print("TARGETED_TUNE_FREEZE", json.dumps(decision, sort_keys=True), flush=True)
    # First access to the HOLD truth array is below this durable TUNE decision.
    with np.load(data.scoring_path, allow_pickle=False) as z:
        hold_truth = np.asarray(z["global_delta_hold"], np.float32)
        if not np.array_equal(z["perts_hold"].astype(str), data.perts["hold"]):
            raise ValueError("HOLD scoring axis mismatch")
    hold_rows = {name: pearson_rows(predictions[name]["hold"][1], hold_truth) for name in results}
    for name, rows in hold_rows.items():
        results[name]["hold_PearsonDelta"] = float(pearson_delta(predictions[name]["hold"][1], hold_truth))
        results[name]["hold_paired_vs_baseline"] = paired_bootstrap(rows, hold_rows["baseline"])
    np.savez_compressed(out / "hold_row_scores.npz", perts=data.perts["hold"], **hold_rows)
    baseline_error = results["baseline"]["hold_PearsonDelta"] - frozen["metrics"]["step02_hold_PearsonDelta"]
    summary = {"selected_before_hold": ranking[0], "ranking_before_hold": ranking, "results": results,
               "tune_diagnostics": diagnostics, "shift_contract": shift_contract,
               "baseline_first_batch_gradients": gradient_diagnostics,
               "teacher_fit_loo_coeff_rowcorr": teacher_meta["fit_loo_coeff_rowcorr"],
               "baseline_hold_parity_error": baseline_error, "parity_tolerance": TOL,
               "baseline_hold_parity_passed": bool(np.isfinite(baseline_error) and abs(baseline_error) <= TOL),
               "out": str(out), "hold_intervals": "Paired perturbation bootstrap; no model/seed uncertainty."}
    base.write_json(out / "summary.json", summary)
    print("TARGETED_FINAL", json.dumps(summary, sort_keys=True), flush=True)
    require_close(results["baseline"]["hold_PearsonDelta"], frozen["metrics"]["step02_hold_PearsonDelta"], "HOLD baseline")


if __name__ == "__main__":
    main()
