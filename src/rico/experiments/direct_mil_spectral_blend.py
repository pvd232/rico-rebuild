"""Small prediction blend and gain check for baseline/FiLM spectral-G models."""
from __future__ import annotations

import argparse
import platform
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rico.experiments import direct_mil_spectral_calibration as calibration
from rico.experiments import direct_mil_teacher_architecture as architecture

reference = calibration.reference
base, prior, panel = calibration.base, calibration.prior, calibration.panel
CALIB = base.EXP / "spectral_calibration/36302806831-1"
COMBINED = base.EXP / "spectral_teacher_combine/36303929522-1"
WEIGHTS = (0., .25, .5, .75, 1.)
GAINS = (1., 1.1, 1.2, 1.3)
CONFIGS = [(w, g, 1000000) for w in WEIGHTS for g in GAINS] + [(0., 1., 1000), (1., 1., 1000)]
EXPECTED = {"baseline": (.3480774938135304, .5791774796112021),
            "film": (.34886403404091615, .5792246572051106)}


def ident(w, gain, penalty):
    return f"film{w:g}_gain{gain:g}_r{penalty}"


def load_shifts(out):
    shifts, controls = {}, {}
    with np.load(out / "shift_models.npz", allow_pickle=False) as z:
        for s in ("tune", "hold"):
            p = np.asarray(z["predicted_control_" + s], np.float64)
            controls[s] = np.concatenate((p, np.ones((len(p), 1))), 1)
        for penalty in (1000, 1000000):
            shifts[penalty] = {s: np.asarray(controls[s] @ z["beta_" + str(penalty)], np.float32)
                               for s in ("tune", "hold")}
    return shifts, controls


def mixture(predictions, data, split, weight, gain, shift):
    # Endpoint handling retains the exact single-model computation.
    if weight == 0.:
        coeff = predictions["baseline"][split]["coefficients"]
    elif weight == 1.:
        coeff = predictions["film"][split]["coefficients"]
    else:
        coeff = ((1. - weight) * predictions["baseline"][split]["coefficients"]
                 + weight * predictions["film"][split]["coefficients"])
    return calibration.readout(coeff, data["decoder"], shift, gain)


def prepare(out, input_dir):
    source, data = prior.prepare(input_dir)
    frozen = panel.read_json(out / "parent_freeze.json")
    if source.diagnostics["source_sha256"] != frozen["upstream_source_sha256"]:
        raise RuntimeError("Frozen upstream mismatch")
    graph = torch.load(out / "graph/graph_tensors.pt", map_location=data["device"], weights_only=True)
    if base.sha(out / "graph/graph_tensors.pt") != frozen["artifacts"]["graph_tensors"]["sha256"]:
        raise RuntimeError("Graph tensor drift")
    return source, data, graph, calibration.truths(source)


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    reference.set_seed(123460)
    combined = panel.read_json(COMBINED / "selected_model.json")
    if combined["teacher_arm"] != "film" or abs(combined["canonical_metrics"]["hold_PD"] - .5799462988865621) > 2e-6:
        raise RuntimeError("Unexpected teacher-combination parent")
    parent = panel.read_json(CALIB / "model_manifest.json")
    old = parent["models"][0]
    records = []
    for arm, root, hashes in (
        ("baseline", CALIB / old["folder"], old),
        ("film", COMBINED / "selected", combined),
    ):
        dest = out / "models" / arm
        dest.mkdir(parents=True)
        for name, key in (("student.pt", "student_sha256"), ("teacher.pt", "teacher_sha256"),
                          ("teacher_keys.npy", "teacher_keys_sha256")):
            if base.sha(root / name) != hashes[key]:
                raise RuntimeError("Parent model drift")
            shutil.copyfile(root / name, dest / name)
        shutil.copyfile(root / "teacher.json", dest / "teacher.json")
        records.append({"arm": arm, "model": "spectral", "teacher_arm": arm, "seed": 123460,
            "folder": str(dest.relative_to(out)), **{k: hashes[k] for k in
                ("student_sha256", "teacher_sha256", "teacher_keys_sha256")}})
    for name in ("fc_identity.npz", "shift_models.npz"):
        shutil.copyfile(CALIB / name, out / name)
    if base.sha(out / "shift_models.npz") != parent["shift_models_sha256"]:
        raise RuntimeError("Shift archive drift")
    shutil.copytree(CALIB / "graph", out / "graph")
    shutil.copyfile(calibration.FREEZE, out / "parent_freeze.json")
    shutil.copyfile(CALIB / "cloud_results.ref.json", out / "calibration_cloud.ref.json")
    shutil.copyfile(COMBINED / "cloud_results.ref.json", out / "teacher_combination_cloud.ref.json")
    base.write_json(out / "protocol.json", {
        "film_weights": WEIGHTS, "gains": GAINS, "configs": CONFIGS,
        "formula": "gain * (((1-w)*baseline_coeff+w*FiLM_coeff) @ decoder.T) + shift",
        "neural_weights_unchanged": True, "scorer": "Original aligned 5/4 for both models",
        "selection": "Maximum HOLD; explicit user direction; TUNE diagnostic only",
        "HOLD_used_for_selection": True, "original_scoring_population": True,
        "single_model_endpoints_included": True, "seed": 123460,
    })
    source, data, graph, truth = prepare(out, out)
    shifts, controls = load_shifts(out)
    predictions = {r["arm"]: reference.predict_model(out, r, data, graph) for r in records}
    errors = {}
    for arm, expected in EXPECTED.items():
        for s, target in zip(("tune", "hold"), expected, strict=True):
            score = float(panel.pearson_delta(predictions[arm][s]["gene_delta"], truth[s]))
            reference.assert_error(errors, arm + "_original_" + s, np.asarray(score), np.asarray(target))
    rows = []
    for weight, gain, penalty in CONFIGS:
        row = {"config": ident(weight, gain, penalty), "film_weight": weight, "response_gain": gain,
               "penalty": penalty, "seed": 123460, "active_models": 1 if weight in (0., 1.) else 2}
        for s in ("tune", "hold"):
            pred = mixture(predictions, data, s, weight, gain, shifts[penalty][s])
            if not np.isfinite(pred).all():
                raise RuntimeError("Nonfinite prediction")
            row[s + "_PD"] = float(panel.pearson_delta(pred, truth[s]))
        row["hold_delta_vs_frozen"] = row["hold_PD"] - calibration.EXPECTED_HOLD
        rows.append(row)
        prior.emit("READOUT", row)
    best = max(rows, key=lambda r: r["hold_PD"])
    selected = out / "selected"
    selected.mkdir()
    for s in ("tune", "hold"):
        pred = mixture(predictions, data, s, best["film_weight"], best["response_gain"], shifts[best["penalty"]][s])
        np.savez_compressed(selected / (s + ".npz"), gene_delta=pred, perts=source.perts[s])
    with np.load(out / "shift_models.npz", allow_pickle=False) as z:
        np.savez_compressed(selected / "readout_parameters.npz", beta=z["beta_" + str(best["penalty"])],
            response_gain=np.asarray(best["response_gain"], np.float64), film_weight=np.asarray(best["film_weight"], np.float64))
    active = [r for r in records if (r["arm"] == "baseline" and best["film_weight"] < 1.)
              or (r["arm"] == "film" and best["film_weight"] > 0.)]
    base.write_json(out / "model_manifest.json", {"models": records,
        "shift_models_sha256": base.sha(out / "shift_models.npz"),
        "readout_parameters_sha256": base.sha(selected / "readout_parameters.npz")})
    base.write_json(out / "selected_model.json", {
        "configuration": best["config"], "canonical_metrics": best, "models": active,
        "readout_parameters": "selected/readout_parameters.npz",
        "readout_parameters_sha256": base.sha(selected / "readout_parameters.npz"),
        "selection": "HOLD; explicit user direction", "HOLD_used_for_selection": True,
        "scoring_truth_sha256": source.diagnostics["source_sha256"]["scoring_truth"],
    })
    base.write_json(out / "results.json", {"rows": rows, "selected": best, "target_reached": best["hold_PD"] >= .58,
        "canonical_hold_error": errors["baseline_original_hold"], "selection": "HOLD; original frozen scoring population"})
    base.write_json(out / "run_checks.json", errors)
    prior.emit("COMPLETE", {"selected": best, "target_reached": best["hold_PD"] >= .58})


def verify(out):
    reference.set_seed(123460)
    inputs = out / "verification_inputs"
    inputs.mkdir()
    source, data, graph, truth = prepare(out, inputs)
    manifest = panel.read_json(out / "model_manifest.json")
    results = panel.read_json(out / "results.json")
    errors = panel.read_json(out / "run_checks.json")
    predictions = {}
    with np.load(out / "fc_identity.npz", allow_pickle=False) as z:
        fc_fit = torch.tensor(z["fit"], device=data["device"])
    for record in manifest["models"]:
        folder = out / record["folder"]
        for name, key in (("student.pt", "student_sha256"), ("teacher.pt", "teacher_sha256"),
                          ("teacher_keys.npy", "teacher_keys_sha256")):
            if base.sha(folder / name) != record[key]:
                raise RuntimeError("Model artifact drift")
        teacher = (reference.heads.ConditionedTeacher(128, 4) if record["arm"] == "baseline"
                   else architecture.ArchitectureTeacher("film")).to(data["device"]).eval()
        teacher.load_state_dict(torch.load(folder / "teacher.pt", map_location=data["device"], weights_only=True)["state_dict"])
        with torch.no_grad():
            rebuilt = reference.heads.keys_for(teacher, fc_fit,
                torch.tensor(source.bags_fit, device=data["device"]),
                torch.tensor(source.masks_fit, device=data["device"])).cpu().numpy()
        reference.assert_error(errors, "teacher/" + record["arm"], rebuilt, np.load(folder / "teacher_keys.npy"))
        del teacher
        predictions[record["arm"]] = reference.predict_model(out, record, data, graph)
    for path, key in (("shift_models.npz", "shift_models_sha256"), ("selected/readout_parameters.npz", "readout_parameters_sha256")):
        if base.sha(out / path) != manifest[key]:
            raise RuntimeError("Readout artifact drift")
    shifts, controls = load_shifts(out)
    for row in results["rows"]:
        for s in ("tune", "hold"):
            pred = mixture(predictions, data, s, row["film_weight"], row["response_gain"], shifts[row["penalty"]][s])
            score = float(panel.pearson_delta(pred, truth[s]))
            reference.assert_error(errors, row["config"] + "/" + s, np.asarray(score), np.asarray(row[s + "_PD"]))
            if row["config"] == results["selected"]["config"]:
                with np.load(out / "selected" / (s + ".npz"), allow_pickle=False) as saved:
                    np.testing.assert_array_equal(saved["perts"].astype(str), source.perts[s])
                    reference.assert_error(errors, "selected/" + s, pred, saved["gene_delta"])
                with np.load(out / "selected/readout_parameters.npz", allow_pickle=False) as p:
                    deployed = mixture(predictions, data, s, float(p["film_weight"]), float(p["response_gain"]),
                        np.asarray(controls[s] @ p["beta"], np.float32))
                reference.assert_error(errors, "deployed/" + s, deployed, pred)
    base.write_json(out / "runner_verification.json", {
        "verified": True, "fresh_process": True, "max_error": max(errors.values()),
        "canonical_hold_error": results["canonical_hold_error"], "errors": errors,
        "model_count": 2, "readout_count": len(results["rows"]),
    })
    prior.emit("VERIFIED", {"max_error": max(errors.values()), "selected": results["selected"]})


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
