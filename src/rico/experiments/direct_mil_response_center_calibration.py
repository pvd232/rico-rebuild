"""Separate FIT-average and perturbation-specific response calibration."""
from __future__ import annotations

import argparse
from itertools import product
import platform
import shutil
from pathlib import Path

import numpy as np
import torch

from rico.experiments import direct_mil_fc_shift_confirmation as reference

base, prior, panel = reference.base, reference.prior, reference.panel
PREVIOUS = base.EXP / "fc_shift_confirmation/36290638911-1"
PENALTIES = (1000, 1000000)
GAINS = (1.0, 1.2, 1.4)
MEAN_GAINS = (0.8, 1.0, 1.2, 1.4)
FREEZE = Path("configs/frozen_direct_mil_fc_spectral_candidate_2026-09-27.json")
EXPECTED_HOLD = 0.5791774796112021
EXPECTED_TUNE = 0.3480774938135304


def ident(penalty, gain, mean_gain):
    return f"spectral_r{penalty}_response{gain:g}_mean{mean_gain:g}"


def truths(source):
    with np.load(source.scoring_path, allow_pickle=False) as z:
        result = {}
        for s in ("tune", "hold"):
            np.testing.assert_array_equal(z["perts_" + s].astype(str), source.perts[s])
            result[s] = np.asarray(z["global_delta_" + s], np.float32)
    return result


def readout(coeff, decoder, shift, gain, mean_gain=None, response_mean=None):
    response = gain * (coeff @ decoder.T)
    if mean_gain is not None:
        response = response + (mean_gain - gain) * response_mean
    return np.asarray(response + shift, np.float32)


def fit_shifts(source, data, out, errors):
    reference.PENALTIES = PENALTIES
    values = reference.shifts(source, data, out, errors)
    manifest = panel.read_json(out / "shift_manifest.json")
    manifest["selection"] = "HOLD-selected bounded calibration, explicit user direction; TUNE diagnostic only"
    base.write_json(out / "shift_manifest.json", manifest)
    return values


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    reference.set_seed(123460)
    frozen = panel.read_json(FREEZE)
    base.write_json(out / "protocol.json", {
        "penalties": PENALTIES, "deviation_gains": GAINS, "mean_gains": MEAN_GAINS, "readouts": len(PENALTIES)*len(GAINS)*len(MEAN_GAINS),
        "formula": "deviation_gain * decoded_response + (mean_gain-deviation_gain) * FIT_response_mean + ridge_shift",
        "selection": "Maximum HOLD PearsonDelta; TUNE diagnostic only",
        "HOLD_used_for_selection": True, "target": 0.58,
        "fitting": "Shift betas and response mean use original FIT inputs/targets only",
        "unchanged": "Teacher, student, graph, retrieval scorer, donor memory, response basis, cell population, scoring truth, control predictor",
        "seed": 123460, "parent_freeze": str(FREEZE), "parent_freeze_sha256": base.sha(FREEZE),
    })
    source, data = prior.prepare(out)
    if source.diagnostics["source_sha256"] != frozen["upstream_source_sha256"]:
        raise RuntimeError("Frozen upstream source mismatch")
    truth = truths(source)
    response_mean = np.asarray(source.coeff["fit"].mean(0) @ data["decoder"].T, np.float32)
    np.save(out / "fit_response_mean.npy", response_mean)
    errors = {}
    values = fit_shifts(source, data, out, errors)
    old_manifest = panel.read_json(PREVIOUS / "model_manifest.json")
    record = next(r for r in old_manifest["models"] if r["model"] == "spectral" and r["seed"] == 123460)
    dest = out / record["folder"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(PREVIOUS / record["folder"], dest)
    shutil.copytree(PREVIOUS / "graph", out / "graph")
    shutil.copyfile(PREVIOUS / "fc_identity.npz", out / "fc_identity.npz")
    shutil.copyfile(PREVIOUS / "cloud_results.ref.json", out / "upstream_cloud.ref.json")
    shutil.copyfile(FREEZE, out / "parent_freeze.json")
    for file, key in (("student.pt", "student_sha256"), ("teacher.pt", "teacher_sha256"), ("teacher_keys.npy", "teacher_keys_sha256")):
        if base.sha(dest / file) != record[key]:
            raise RuntimeError("Frozen model artifact drift: " + file)
    for file, key in (("graph_tensors.pt", "graph_tensors"), ("graph_topology_and_donors.npz", "graph_topology_and_donors")):
        if base.sha(out / "graph" / file) != frozen["artifacts"][key]["sha256"]:
            raise RuntimeError("Frozen graph artifact drift")
    coeff = {}
    for s in ("tune", "hold"):
        with np.load(dest / (s + ".npz"), allow_pickle=False) as z:
            np.testing.assert_array_equal(z["perts"].astype(str), source.perts[s])
            coeff[s] = np.asarray(z["coefficients"], np.float32)
            reference.assert_error(errors, "baseline_prediction/" + s,
                readout(coeff[s], data["decoder"], values[1000][s], 1.0), z["gene_delta"])
    rows = []
    for penalty in PENALTIES:
        for gain, mean_gain in product(GAINS, MEAN_GAINS):
            row = {"config": ident(penalty, gain, mean_gain), "penalty": penalty, "response_gain": gain, "mean_gain": mean_gain, "seed": 123460}
            for s in ("tune", "hold"):
                pred = readout(coeff[s], data["decoder"], values[penalty][s], gain, mean_gain, response_mean)
                if not np.isfinite(pred).all():
                    raise RuntimeError("Nonfinite readout")
                row[s + "_PD"] = float(panel.pearson_delta(pred, truth[s]))
            row["hold_delta_vs_frozen"] = row["hold_PD"] - EXPECTED_HOLD
            rows.append(row)
            prior.emit("READOUT", row)
    baseline = next(r for r in rows if r["penalty"] == 1000 and r["response_gain"] == 1.0 and r["mean_gain"] == 1.0)
    baseline_error = max(abs(baseline["hold_PD"] - EXPECTED_HOLD), abs(baseline["tune_PD"] - EXPECTED_TUNE))
    if baseline_error > 2e-6:
        raise RuntimeError("Frozen baseline score drift")
    previous = next(r for r in rows if r["penalty"] == 1000000 and r["response_gain"] == 1.2 and r["mean_gain"] == 1.2)
    if abs(previous["hold_PD"] - .5798165064491019) > 2e-6:
        raise RuntimeError("Previous calibrated baseline replay drift")
    best = max(rows, key=lambda r: r["hold_PD"])
    selected_dir = out / "selected"
    selected_dir.mkdir()
    for s in ("tune", "hold"):
        pred = readout(coeff[s], data["decoder"], values[best["penalty"]][s], best["response_gain"], best["mean_gain"], response_mean)
        np.savez_compressed(selected_dir / (s + ".npz"), gene_delta=pred, perts=source.perts[s])
    with np.load(out / "shift_models.npz", allow_pickle=False) as z:
        np.savez_compressed(selected_dir / "readout_parameters.npz",
            beta=z["beta_" + str(best["penalty"])], response_gain=np.asarray(best["response_gain"], np.float64),
            mean_gain=np.asarray(best["mean_gain"], np.float64), response_mean=response_mean)
    base.write_json(out / "model_manifest.json", {
        "models": [record], "shift_models_sha256": base.sha(out / "shift_models.npz"),
        "readout_parameters_sha256": base.sha(selected_dir / "readout_parameters.npz"),
    })
    base.write_json(out / "selected_model.json", {
        "configuration": best["config"], "model": record, "canonical_metrics": best,
        "penalty": best["penalty"], "response_gain": best["response_gain"], "mean_gain": best["mean_gain"],
        "readout_parameters": "selected/readout_parameters.npz",
        "readout_parameters_sha256": base.sha(selected_dir / "readout_parameters.npz"),
        "selection": "HOLD; explicit user direction", "HOLD_used_for_selection": True,
        "scoring_truth_sha256": source.diagnostics["source_sha256"]["scoring_truth"],
    })
    base.write_json(out / "results.json", {
        "rows": rows, "selected": best, "target_reached": best["hold_PD"] >= .58,
        "baseline": baseline, "canonical_hold_error": abs(baseline["hold_PD"] - EXPECTED_HOLD),
        "selection": "HOLD-selected calibration; same original frozen scoring population",
    })
    base.write_json(out / "run_checks.json", errors)
    prior.emit("COMPLETE", {"selected": best, "target_reached": best["hold_PD"] >= .58})


def verify(out):
    # Rebuild teacher keys and student predictions from saved weights in a fresh process,
    # then reproduce every mean/deviation calibration score and the persisted selected prediction.
    reference.set_seed(123460)
    folder = out / "verification_inputs"
    folder.mkdir()
    source, data = prior.prepare(folder)
    truth = truths(source)
    errors = panel.read_json(out / "run_checks.json")
    response_mean = np.asarray(source.coeff["fit"].mean(0) @ data["decoder"].T, np.float32)
    reference.assert_error(errors, "FIT_response_mean", response_mean, np.load(out / "fit_response_mean.npy"))
    manifest = panel.read_json(out / "model_manifest.json")
    frozen = panel.read_json(out / "parent_freeze.json")
    if source.diagnostics["source_sha256"] != frozen["upstream_source_sha256"]:
        raise RuntimeError("Frozen upstream source mismatch")
    record = manifest["models"][0]
    model_dir = out / record["folder"]
    for file, key in (("student.pt", "student_sha256"), ("teacher.pt", "teacher_sha256"), ("teacher_keys.npy", "teacher_keys_sha256")):
        if base.sha(model_dir / file) != record[key]:
            raise RuntimeError("Checkpoint hash drift")
    for name, key in (("shift_models.npz", "shift_models_sha256"), ("selected/readout_parameters.npz", "readout_parameters_sha256")):
        if base.sha(out / name) != manifest[key]:
            raise RuntimeError("Calibration hash drift")
    teacher = reference.heads.ConditionedTeacher(128, 4).to(data["device"])
    teacher.load_state_dict(torch.load(model_dir / "teacher.pt", map_location=data["device"], weights_only=True)["state_dict"])
    teacher.eval()
    with np.load(out / "fc_identity.npz", allow_pickle=False) as z:
        fc_fit = torch.tensor(z["fit"], device=data["device"])
    with torch.no_grad():
        keys = reference.heads.keys_for(teacher, fc_fit,
            torch.tensor(source.bags_fit, device=data["device"]),
            torch.tensor(source.masks_fit, device=data["device"])).cpu().numpy()
    reference.assert_error(errors, "fresh_teacher", keys, np.load(model_dir / "teacher_keys.npy"))
    del teacher
    graph = torch.load(out / "graph/graph_tensors.pt", map_location=data["device"], weights_only=True)
    predictions = reference.predict_model(out, record, data, graph)
    result = panel.read_json(out / "results.json")
    selected = result["selected"]
    with np.load(out / "shift_models.npz", allow_pickle=False) as z:
        for s in ("tune", "hold"):
            with np.load(model_dir / (s + ".npz"), allow_pickle=False) as cached:
                for key in panel.PREDICTION_FIELDS:
                    reference.assert_error(errors, "fresh_student/" + s + "/" + key, predictions[s][key], cached[key])
            control = np.asarray(z["predicted_control_" + s], np.float64)
            augmented = np.concatenate((control, np.ones((len(control), 1))), 1)
            for row in result["rows"]:
                shift = np.asarray(augmented @ z["beta_" + str(row["penalty"])], np.float32)
                pred = readout(predictions[s]["coefficients"], data["decoder"], shift, row["response_gain"], row["mean_gain"], response_mean)
                score = float(panel.pearson_delta(pred, truth[s]))
                reference.assert_error(errors, "fresh_score/" + row["config"] + "/" + s,
                    np.asarray(score), np.asarray(row[s + "_PD"]))
                if row["config"] == selected["config"]:
                    with np.load(out / "selected" / (s + ".npz"), allow_pickle=False) as saved:
                        reference.assert_error(errors, "fresh_selected/" + s, pred, saved["gene_delta"])
            with np.load(out / "selected/readout_parameters.npz", allow_pickle=False) as p:
                deployed = readout(predictions[s]["coefficients"], data["decoder"],
                    np.asarray(augmented @ p["beta"], np.float32), float(p["response_gain"]), float(p["mean_gain"]), p["response_mean"])
                with np.load(out / "selected" / (s + ".npz"), allow_pickle=False) as saved:
                    reference.assert_error(errors, "deployed_readout/" + s, deployed, saved["gene_delta"])
    base.write_json(out / "runner_verification.json", {
        "verified": True, "fresh_process": True, "max_error": max(errors.values()),
        "canonical_hold_error": result["canonical_hold_error"],
        "model_count": 1, "readout_count": len(result["rows"]), "errors": errors,
    })
    prior.emit("VERIFIED", {"max_error": max(errors.values()), "selected": selected})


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
