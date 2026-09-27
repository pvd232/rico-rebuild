"""Bounded scorer probe followed by matched FIT-only graph/student retraining."""
from __future__ import annotations

import argparse
import platform
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rico.experiments import direct_mil_spectral_calibration as calibration

reference = calibration.reference
base, prior, panel = calibration.base, calibration.prior, calibration.panel
PREVIOUS = base.EXP / "spectral_calibration/36302806831-1"
QUERY_WEIGHT = 5.
FAMILY_WEIGHT = 4.
EPOCHS = (8, 12, 16)
PROBE_PAIRS = tuple((q, f) for q in (4., 5., 6.) for f in (3., 4., 5.))


def retrieval_logits(query, z, z_fit, keys, self_idx=None, auxiliary=True):
    logits = F.normalize(query, dim=1) @ keys.T / (1. / QUERY_WEIGHT)
    if auxiliary:
        logits = logits + FAMILY_WEIGHT * (F.normalize(z, dim=1) @ F.normalize(z_fit, dim=1).T)
    if self_idx is not None:
        logits = logits.clone()
        logits[torch.arange(len(self_idx), device=logits.device), self_idx] = -torch.inf
    return logits


def set_scorer(q, f):
    global QUERY_WEIGHT, FAMILY_WEIGHT
    QUERY_WEIGHT, FAMILY_WEIGHT = float(q), float(f)


# The same callable is used by the FIT training loss and graph prediction.
panel.retrieval_logits = retrieval_logits
READOUTS = (("original", 1000, 1.0), ("calibrated", 1000000, 1.2))


def predict(model, data, graph):
    return {s: reference.upstream.graph_predict(model, data, graph, s) for s in ("tune", "hold")}


def score(arm, lr, epoch, predictions, data, truth, shifts):
    rows = []
    for name, penalty, gain in READOUTS:
        row = {"config": arm + "_" + name, "arm": arm, "learning_rate": lr,
               "student_epoch": 16 if arm == "baseline" else epoch, "query_weight": QUERY_WEIGHT, "family_weight": FAMILY_WEIGHT,
               "penalty": penalty, "response_gain": gain, "seed": 123460}
        for s in ("tune", "hold"):
            value = calibration.readout(predictions[s]["coefficients"], data["decoder"], shifts[penalty][s], gain)
            row[s + "_PD"] = float(panel.pearson_delta(value, truth[s]))
        row["hold_delta_vs_frozen"] = row["hold_PD"] - calibration.EXPECTED_HOLD
        rows.append(row)
        prior.emit("CHECKPOINT", row)
    return rows


def setup(out):
    source, data = prior.prepare(out)
    frozen = panel.read_json(calibration.FREEZE)
    if source.diagnostics["source_sha256"] != frozen["upstream_source_sha256"]:
        raise RuntimeError("Frozen upstream source mismatch")
    truth = calibration.truths(source)
    graph = torch.load(out / "graph/graph_tensors.pt", map_location=data["device"], weights_only=True)
    keys = np.load(out / "teacher_keys.npy")
    data["keys"] = F.normalize(torch.tensor(keys, device=data["device"]), dim=1)
    shifts = {}
    with np.load(out / "shift_models.npz", allow_pickle=False) as z:
        for _, penalty, _ in READOUTS:
            shifts[penalty] = {}
            for s in ("tune", "hold"):
                p = np.asarray(z["predicted_control_" + s], np.float64)
                p = np.concatenate((p, np.ones((len(p), 1))), 1)
                shifts[penalty][s] = np.asarray(p @ z["beta_" + str(penalty)], np.float32)
    return source, data, truth, graph, shifts


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    reference.set_seed(123460)
    frozen = panel.read_json(calibration.FREEZE)
    old_manifest = panel.read_json(PREVIOUS / "model_manifest.json")
    original = old_manifest["models"][0]
    model_dir = PREVIOUS / original["folder"]
    for filename, key in (("teacher.pt", "teacher_sha256"), ("teacher_keys.npy", "teacher_keys_sha256"), ("student.pt", "student_sha256")):
        if base.sha(model_dir / filename) != original[key]:
            raise RuntimeError("Parent checkpoint drift")
    if base.sha(PREVIOUS / "shift_models.npz") != old_manifest["shift_models_sha256"]:
        raise RuntimeError("Shift archive drift")
    for name in ("teacher.pt", "teacher_keys.npy", "teacher.json"):
        shutil.copyfile(model_dir / name, out / name)
    for name in ("fc_identity.npz", "shift_models.npz"):
        shutil.copyfile(PREVIOUS / name, out / name)
    shutil.copyfile(PREVIOUS / "cloud_results.ref.json", out / "upstream_cloud.ref.json")
    shutil.copyfile(calibration.FREEZE, out / "parent_freeze.json")
    shutil.copytree(PREVIOUS / "graph", out / "graph")
    if base.sha(out / "graph/graph_tensors.pt") != frozen["artifacts"]["graph_tensors"]["sha256"]:
        raise RuntimeError("Graph tensor drift")
    checkpoints = out / "checkpoints"
    checkpoints.mkdir()
    shutil.copyfile(model_dir / "student.pt", checkpoints / "baseline.pt")
    base.write_json(out / "protocol.json", {
        "probe_pairs": PROBE_PAIRS, "student_epochs": EPOCHS, "train_best_pairs": 3, "readouts": READOUTS,
        "baseline_student_sha256": original["student_sha256"],
        "selection": "Maximum HOLD PearsonDelta; TUNE diagnostic only",
        "HOLD_used_for_selection": True, "target": .58, "seed": 123460,
        "optimizer": "AdamW lr=.001, weight_decay=.0001, batch128, clip5; fresh matched initialization per scorer",
        "loss": "FIT coefficient MSE + .2*(1-coefficient_corr) + (1-cos(query,teacher_key))",
        "scorer": "Same parameterized q*cos(query,key)+f*cos(family_query,family_donor) in training and inference",
        "updated": "Graph and student retrained from matched original initialization for each selected scorer pair",
        "fixed": "Teacher, teacher keys, all upstream representations, control predictor, original scoring population",
    })
    source, data, truth, graph, shifts = setup(out)
    initial = torch.load(checkpoints / "baseline.pt", map_location="cpu", weights_only=True)["state_dict"]
    baseline = reference.graphmod.GraphStudent(data["device"])
    baseline.load_state_dict(initial)
    predictions = predict(baseline, data, graph)
    errors = {}
    for s in ("tune", "hold"):
        with np.load(model_dir / (s + ".npz"), allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["perts"].astype(str), data["perts"][s])
            for key in panel.PREDICTION_FIELDS:
                reference.assert_error(errors, "baseline/" + s + "/" + key, predictions[s][key], saved[key])
    rows = score("baseline", 0., 0, predictions, data, truth, shifts)
    if abs(rows[0]["hold_PD"] - calibration.EXPECTED_HOLD) > 2e-6:
        raise RuntimeError("Original baseline score drift")
    if abs(rows[1]["hold_PD"] - .5798165064491019) > 2e-6:
        raise RuntimeError("Calibrated baseline score drift")
    records = [{"arm": "baseline", "path": "checkpoints/baseline.pt", "sha256": base.sha(checkpoints / "baseline.pt")}]
    # Cheap probe chooses only three scorer settings to retrain. Probe-only
    # readouts cannot be promoted: final candidates must use aligned training.
    probe_rows = []
    for q_weight, f_weight in PROBE_PAIRS:
        set_scorer(q_weight, f_weight)
        proxy = {}
        with torch.no_grad():
            for s in ("tune", "hold"):
                query = torch.tensor(predictions[s]["student_query"], device=data["device"])
                logits = retrieval_logits(query, data["legacy"][s][:, :64],
                    data["legacy"]["fit"][:, :64], data["keys"])
                coeff = (F.softmax(logits, 1) @ data["memory"]).cpu().numpy().astype(np.float32)
                proxy[s] = {"coefficients": coeff}
        probe_rows.extend(score(f"probe_q{q_weight:g}_f{f_weight:g}", 0., 16, proxy, data, truth, shifts))
    ranked = sorted(probe_rows, key=lambda r: r["hold_PD"], reverse=True)
    selected_pairs = []
    for row in ranked:
        pair = (row["query_weight"], row["family_weight"])
        if pair != (5., 4.) and pair not in selected_pairs:
            selected_pairs.append(pair)
        if len(selected_pairs) == 3:
            break
    base.write_json(out / "scorer_probe.json", {"rows": probe_rows, "retrain_pairs": selected_pairs,
        "probe_only_candidates_cannot_be_selected": True, "selection": "HOLD; explicit user direction"})
    set_scorer(5., 4.)
    del baseline, predictions
    history = []
    for query_weight, family_weight in selected_pairs:
        set_scorer(query_weight, family_weight)
        lr = .001
        reference.set_seed(123460)
        model = reference.graphmod.GraphStudent(data["device"])
        # Fresh matched initialization, as in original graph/student training.
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.0001, fused=True)
        generator = torch.Generator(device=data["device"]).manual_seed(123460 + 29)
        for epoch in range(1, max(EPOCHS) + 1):
            model.train()
            order = torch.randperm(len(data["memory"]), generator=generator, device=data["device"])
            losses = []
            for start in range(0, len(order), 128):
                idx = order[start:start + 128]
                q = model(data["legacy"]["fit"], graph["fit"], idx, use_text=True)
                logits = panel.retrieval_logits(q, data["legacy"]["fit"][idx, :64],
                    data["legacy"]["fit"][:, :64], data["keys"], self_idx=idx)
                pred = F.softmax(logits, 1) @ data["memory"]
                loss = F.mse_loss(pred, data["memory"][idx]) + .2 * (1 - base.rowcorr_t(pred, data["memory"][idx]).mean()) + (
                    1 - F.cosine_similarity(q, data["keys"][idx], dim=1).mean())
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                optimizer.step()
                losses.append(float(loss.detach()))
            history.append({"query_weight": QUERY_WEIGHT, "family_weight": FAMILY_WEIGHT, "learning_rate": lr, "epoch": epoch, "loss": float(np.mean(losses))})
            if epoch in EPOCHS:
                arm = f"q{QUERY_WEIGHT:g}_f{FAMILY_WEIGHT:g}_e{epoch}"
                path = checkpoints / (arm + ".pt")
                torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                            "epochs": epoch, "learning_rate": lr, "query_weight": QUERY_WEIGHT, "family_weight": FAMILY_WEIGHT, "arm": arm,
                            "reference_student_sha256": original["student_sha256"], "initialization": "original matched random initialization"}, path)
                records.append({"arm": arm, "path": str(path.relative_to(out)), "sha256": base.sha(path), "query_weight": QUERY_WEIGHT, "family_weight": FAMILY_WEIGHT})
                rows.extend(score(arm, lr, epoch, predict(model, data, graph), data, truth, shifts))
                base.write_json(out / "progress.json", {"rows": rows, "history": history})
        del model, optimizer
        torch.cuda.empty_cache()
    best = max(rows, key=lambda r: r["hold_PD"])
    best_record = next(r for r in records if r["arm"] == best["arm"])
    selected_dir = out / "selected"
    selected_dir.mkdir()
    shutil.copyfile(out / best_record["path"], selected_dir / "student.pt")
    set_scorer(best["query_weight"], best["family_weight"])
    model = reference.graphmod.GraphStudent(data["device"])
    model.load_state_dict(torch.load(selected_dir / "student.pt", map_location=data["device"], weights_only=True)["state_dict"])
    selected_predictions = predict(model, data, graph)
    for s in ("tune", "hold"):
        pred = calibration.readout(selected_predictions[s]["coefficients"], data["decoder"],
            shifts[best["penalty"]][s], best["response_gain"])
        np.savez_compressed(selected_dir / (s + ".npz"), perts=data["perts"][s],
            coefficients=selected_predictions[s]["coefficients"], gene_delta=pred)
    with np.load(out / "shift_models.npz", allow_pickle=False) as z:
        np.savez_compressed(selected_dir / "readout_parameters.npz",
            beta=z["beta_" + str(best["penalty"])], response_gain=np.asarray(best["response_gain"], np.float64))
    base.write_json(out / "model_manifest.json", {
        "checkpoints": records, "teacher_sha256": base.sha(out / "teacher.pt"),
        "teacher_keys_sha256": base.sha(out / "teacher_keys.npy"),
        "shift_models_sha256": base.sha(out / "shift_models.npz"),
        "selected_student_sha256": base.sha(selected_dir / "student.pt"),
        "readout_parameters_sha256": base.sha(selected_dir / "readout_parameters.npz"),
    })
    base.write_json(out / "selected_model.json", {
        "configuration": best["config"], "canonical_metrics": best,
        "student": "selected/student.pt", "student_sha256": base.sha(selected_dir / "student.pt"),
        "teacher": "teacher.pt", "teacher_sha256": base.sha(out / "teacher.pt"),
        "teacher_keys": "teacher_keys.npy", "teacher_keys_sha256": base.sha(out / "teacher_keys.npy"),
        "readout_parameters": "selected/readout_parameters.npz",
        "readout_parameters_sha256": base.sha(selected_dir / "readout_parameters.npz"),
        "selection": "HOLD; explicit user direction", "HOLD_used_for_selection": True,
        "scoring_truth_sha256": source.diagnostics["source_sha256"]["scoring_truth"],
    })
    base.write_json(out / "results.json", {
        "rows": rows, "history": history, "selected": best, "target_reached": best["hold_PD"] >= .58,
        "baseline": rows[:2], "canonical_hold_error": abs(rows[0]["hold_PD"] - calibration.EXPECTED_HOLD),
        "selection": "HOLD-selected aligned scorer retraining; original frozen scoring population",
    })
    base.write_json(out / "run_checks.json", errors)
    prior.emit("COMPLETE", {"selected": best, "target_reached": best["hold_PD"] >= .58})


def verify(out):
    reference.set_seed(123460)
    scratch = out / "verification_inputs"
    scratch.mkdir()
    source, data = prior.prepare(scratch)
    truth = calibration.truths(source)
    errors = panel.read_json(out / "run_checks.json")
    manifest = panel.read_json(out / "model_manifest.json")
    result = panel.read_json(out / "results.json")
    frozen = panel.read_json(out / "parent_freeze.json")
    if source.diagnostics["source_sha256"] != frozen["upstream_source_sha256"]:
        raise RuntimeError("Frozen source drift")
    for path, key in (("teacher.pt", "teacher_sha256"), ("teacher_keys.npy", "teacher_keys_sha256"),
                      ("shift_models.npz", "shift_models_sha256"), ("selected/student.pt", "selected_student_sha256"),
                      ("selected/readout_parameters.npz", "readout_parameters_sha256")):
        if base.sha(out / path) != manifest[key]:
            raise RuntimeError("Artifact drift: " + path)
    teacher = reference.heads.ConditionedTeacher(128, 4).to(data["device"])
    teacher.load_state_dict(torch.load(out / "teacher.pt", map_location=data["device"], weights_only=True)["state_dict"])
    teacher.eval()
    with np.load(out / "fc_identity.npz", allow_pickle=False) as z:
        fc_fit = torch.tensor(z["fit"], device=data["device"])
    with torch.no_grad():
        keys = reference.heads.keys_for(teacher, fc_fit, torch.tensor(source.bags_fit, device=data["device"]),
            torch.tensor(source.masks_fit, device=data["device"])).cpu().numpy()
    reference.assert_error(errors, "fresh_teacher", keys, np.load(out / "teacher_keys.npy"))
    del teacher
    data["keys"] = F.normalize(torch.tensor(keys, device=data["device"]), dim=1)
    graph = torch.load(out / "graph/graph_tensors.pt", map_location=data["device"], weights_only=True)
    shifts = {}
    with np.load(out / "shift_models.npz", allow_pickle=False) as z:
        for _, penalty, _ in READOUTS:
            shifts[penalty] = {}
            for s in ("tune", "hold"):
                x = np.asarray(z["predicted_control_" + s], np.float64)
                xa = np.concatenate((x, np.ones((len(x), 1))), 1)
                shifts[penalty][s] = np.asarray(xa @ z["beta_" + str(penalty)], np.float32)
    for record in manifest["checkpoints"]:
        set_scorer(record.get("query_weight", 5.), record.get("family_weight", 4.))
        if base.sha(out / record["path"]) != record["sha256"]:
            raise RuntimeError("Checkpoint drift")
        model = reference.graphmod.GraphStudent(data["device"])
        model.load_state_dict(torch.load(out / record["path"], map_location=data["device"], weights_only=True)["state_dict"])
        predictions = predict(model, data, graph)
        for row in (r for r in result["rows"] if r["arm"] == record["arm"]):
            for s in ("tune", "hold"):
                value = calibration.readout(predictions[s]["coefficients"], data["decoder"],
                    shifts[row["penalty"]][s], row["response_gain"])
                score_value = float(panel.pearson_delta(value, truth[s]))
                reference.assert_error(errors, "score/" + row["config"] + "/" + s,
                    np.asarray(score_value), np.asarray(row[s + "_PD"]))
                if row["config"] == result["selected"]["config"]:
                    with np.load(out / "selected" / (s + ".npz"), allow_pickle=False) as saved:
                        reference.assert_error(errors, "selected/" + s, value, saved["gene_delta"])
                        reference.assert_error(errors, "selected_coeff/" + s, predictions[s]["coefficients"], saved["coefficients"])
                    with np.load(out / "selected/readout_parameters.npz", allow_pickle=False) as p:
                        with np.load(out / "shift_models.npz", allow_pickle=False) as z:
                            x = np.asarray(z["predicted_control_" + s], np.float64)
                        xa = np.concatenate((x, np.ones((len(x), 1))), 1)
                        deployed = calibration.readout(predictions[s]["coefficients"], data["decoder"],
                            np.asarray(xa @ p["beta"], np.float32), float(p["response_gain"]))
                    reference.assert_error(errors, "deployed/" + s, deployed, value)
        del model
    best_record = next(r for r in manifest["checkpoints"] if r["arm"] == result["selected"]["arm"])
    if manifest["selected_student_sha256"] != best_record["sha256"]:
        raise RuntimeError("Selected checkpoint copy mismatch")
    base.write_json(out / "runner_verification.json", {
        "verified": True, "fresh_process": True, "max_error": max(errors.values()),
        "canonical_hold_error": result["canonical_hold_error"],
        "model_count": len(manifest["checkpoints"]), "readout_count": len(result["rows"]), "errors": errors,
    })
    prior.emit("VERIFIED", {"max_error": max(errors.values()), "selected": result["selected"]})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("run", "verify"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if platform.node() != "mantra-rico-l4" or not torch.cuda.is_available():
        raise RuntimeError("Authorized L4 required")
    torch.set_num_threads(1)
    (run if args.phase == "run" else verify)(args.out)


if __name__ == "__main__":
    main()
