"""F+C predictor/shift 2x2, followed by matched teacher/student seed confirmation."""
from __future__ import annotations

import argparse
import platform
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rico.experiments import direct_mil_fc_graph_cell_ablation as upstream
from rico.experiments.clean_mil_ablation import _ridge_predict

heads, prior, base, panel, graphmod = upstream.heads, upstream.prior, upstream.base, upstream.panel, upstream.graphmod
PREVIOUS = base.EXP / "fc_graph_cell_ablation/36281523593-1"
SEEDS = (123460, 123461, 123462)
PENALTIES = (1000, 10000)
BASELINE = "plain_r1000"
CONFIGS = {
    "plain_r1000": ("plain", 1000),
    "plain_r10000": ("plain", 10000),
    "spectral_r1000": ("spectral", 1000),
    "spectral_r10000": ("spectral", 10000),
}
EXPECTED = {
    "plain": (upstream.FC_TUNE, upstream.FC_HOLD),
    "spectral": (.3480774938135304, .5791774796112021),
}


def set_seed(seed):
    heads.SEED = prior.SEED = base.SEED = seed
    base.seed_all(seed)


def assert_error(errors, name, actual, expected):
    error = float(np.max(np.abs(actual - expected)))
    errors[name] = error
    if error > 1e-6:
        raise RuntimeError(f"Replay drift {name}: {error}")


def fc_source(source, out):
    ctrl_path = prior.ROOT / "stack/ctrl19_holdout.npz"
    with np.load(ctrl_path, allow_pickle=False) as z:
        raw = {s: np.asarray(z["cluster_probability_" + s], np.float32) for s in panel.SPLITS}
        for s in panel.SPLITS:
            np.testing.assert_array_equal(z["perts_" + s].astype(str), source.perts[s])
    scaled, _, _ = heads.standardized(raw)
    identity = {s: np.concatenate((source.identity[s], scaled[s]), 1).astype(np.float32) for s in panel.SPLITS}
    with np.load(PREVIOUS / "fc_identity.npz", allow_pickle=False) as z:
        for s in panel.SPLITS:
            np.testing.assert_array_equal(identity[s], z[s])
    np.savez_compressed(out / "fc_identity.npz", **identity)
    return replace(source, identity=identity)


def shifts(source, data, out, errors):
    ctrl_path = prior.ROOT / "stack/ctrl19_holdout.npz"
    target_path = prior.ROOT / "stack/response_target_bundle.npz"
    with np.load(ctrl_path, allow_pickle=False) as z:
        train_x = np.asarray(z["ctrl19_fit"], np.float32)
        decoder = np.asarray(z["cluster_decoder"], np.float32)
        predicted = {s: np.asarray(z["cluster_probability_" + s], np.float32) @ decoder for s in ("tune", "hold")}
    with np.load(target_path, allow_pickle=False) as z:
        train_y = np.asarray(z["gene_shift_fit"], np.float32)
    x = np.asarray(train_x, np.float64)
    xa = np.concatenate((x, np.ones((len(x), 1))), 1)
    y = np.asarray(train_y, np.float64)
    arrays = {"predicted_control_" + s: value for s, value in predicted.items()}
    result = {}
    for penalty in PENALTIES:
        reg = np.eye(xa.shape[1]) * penalty
        reg[-1, -1] = 0.
        beta = np.linalg.solve(xa.T @ xa + reg, xa.T @ y)
        arrays["beta_" + str(penalty)] = beta
        result[penalty] = {}
        for s in ("tune", "hold"):
            p = np.asarray(predicted[s], np.float64)
            pa = np.concatenate((p, np.ones((len(p), 1))), 1)
            value = np.asarray(pa @ beta, np.float32)
            assert_error(errors, f"ridge/{penalty}/{s}", value, _ridge_predict(train_x, train_y, predicted[s], penalty))
            if penalty == 1000:
                assert_error(errors, "canonical_shift/" + s, value, data["shifts"][s])
            result[penalty][s] = value
            arrays[f"shift_{penalty}_{s}"] = value
    np.savez_compressed(out / "shift_models.npz", **arrays)
    base.write_json(out / "shift_manifest.json", {
        "cluster_predictor_changed": False,
        "penalties": PENALTIES,
        "fitting": "Existing observed FIT control20 -> existing FIT gene-shift targets; unpenalized intercept",
        "inference": "Frozen predicted cluster64 probabilities @ frozen cluster decoder, then fitted shift ridge",
        "selection": "Overall TUNE gene-space PearsonDelta; not HOLD or shift-only TUNE correlation",
        "ctrl19_sha256": base.sha(ctrl_path), "response_bundle_sha256": base.sha(target_path),
        "shift_models_sha256": base.sha(out / "shift_models.npz"),
    })
    return result


def folder_for(out, seed, model):
    return out / "models" / str(seed) / ("fc_baseline" if model == "plain" else "fc_graph_spectral")


def model_record(out, seed, model):
    folder = folder_for(out, seed, model)
    return {
        "seed": seed, "model": model, "folder": str(folder.relative_to(out)),
        "student_sha256": base.sha(folder / "student.pt"),
        "teacher_sha256": base.sha(folder / "teacher.pt"),
        "teacher_keys_sha256": base.sha(folder / "teacher_keys.npy"),
    }


def readouts(out, seed, configs, data, shift_values, errors):
    rows = []
    dest = out / "readouts" / str(seed)
    dest.mkdir(parents=True, exist_ok=True)
    for config in configs:
        model, penalty = CONFIGS[config]
        folder = folder_for(out, seed, model)
        for s in ("tune", "hold"):
            with np.load(folder / (s + ".npz"), allow_pickle=False) as z:
                np.testing.assert_array_equal(z["perts"].astype(str), data["perts"][s])
                prediction = np.asarray(z["coefficients"] @ data["decoder"].T + shift_values[penalty][s], np.float32)
                if penalty == 1000:
                    assert_error(errors, f"readout_baseline/{seed}/{model}/{s}", prediction, z["gene_delta"])
            if not np.isfinite(prediction).all():
                raise RuntimeError("Nonfinite readout")
            np.savez_compressed(dest / f"{config}_{s}.npz", gene_delta=prediction, perts=data["perts"][s])
            if s == "tune":
                tune = float(panel.pearson_delta(prediction, data["truth_tune"]))
        rows.append({"seed": seed, "config": config, "model": model, "penalty": penalty, "tune_PD": tune})
    return rows


def predict_model(out, record, data, graph):
    folder = out / record["folder"]
    keys = np.load(folder / "teacher_keys.npy")
    local = dict(data, keys=F.normalize(torch.tensor(keys, device=data["device"]), dim=1))
    if record["model"] == "plain":
        model = prior.DirectMILStudent(176).to(data["device"])
    else:
        model = graphmod.GraphStudent(data["device"])
    model.load_state_dict(torch.load(folder / "student.pt", map_location=data["device"], weights_only=True)["state_dict"])
    predictions = {
        s: panel.predict(model, "aligned_legacy", local, s) if record["model"] == "plain"
        else upstream.graph_predict(model, local, graph, s)
        for s in ("tune", "hold")
    }
    del model
    return predictions


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    set_seed(SEEDS[0])
    base.write_json(out / "protocol.json", {
        "screen": CONFIGS, "seeds": SEEDS, "teacher_epochs": 40, "student_epochs": 16,
        "screen_selection": "Highest canonical-seed TUNE; ties retain earlier simpler config",
        "confirmation": "Only screen winner versus plain_r1000 on two new paired teacher/student seeds; upstream fixed",
        "promotion": "Winner must improve mean TUNE and win TUNE in >=2/3 paired seeds; otherwise baseline",
        "checkpoint": "Always canonical seed 123460; never pick a seed on HOLD",
        "truth": "Original current-treated/current-controls frozen scoring truth; no population change",
        "prior_HOLD_seen": True, "new_HOLD_scoring": "Only after final TUNE selection",
        "unchanged": "Cluster control predictor, F+C teacher conditioning, response64, four heads, K1, aligned scorer",
    })
    source, data = prior.prepare(out)
    teacher_source = fc_source(source, out)
    errors = {}
    shift_values = shifts(source, data, out, errors)
    graph_dir = out / "graph"
    shutil.copytree(PREVIOUS / "graphs/spectral", graph_dir)
    graph = torch.load(graph_dir / "graph_tensors.pt", map_location=data["device"], weights_only=True)
    if base.sha(graph_dir / "graph_tensors.pt") != "b2ead4040510520aa258fbecb9892bca37f389dda7fcbbd91dca438ce111872c":
        raise RuntimeError("Spectral graph asset drift")
    shutil.copyfile(PREVIOUS / "cloud_results.ref.json", out / "upstream_cloud.ref.json")
    records = []
    for model, arm in (("plain", "fc_baseline"), ("spectral", "fc_graph_spectral")):
        dest = folder_for(out, SEEDS[0], model)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(PREVIOUS / arm, dest)
        previous = panel.read_json(dest / "result.json")
        if base.sha(dest / "student.pt") != previous["student_sha256"]:
            raise RuntimeError("Canonical checkpoint drift")
        record = model_record(out, SEEDS[0], model)
        predictions = predict_model(out, record, data, graph)
        for s, pred in predictions.items():
            with np.load(dest / (s + ".npz"), allow_pickle=False) as z:
                for key in panel.PREDICTION_FIELDS:
                    assert_error(errors, f"cached/{model}/{s}/{key}", pred[key], z[key])
        records.append(record)
    rows = readouts(out, SEEDS[0], CONFIGS, data, shift_values, errors)
    for row in rows:
        if row["penalty"] == 1000 and abs(row["tune_PD"] - EXPECTED[row["model"]][0]) > 2e-6:
            raise RuntimeError("Canonical TUNE score drift")
    candidate = max(rows, key=lambda row: row["tune_PD"])["config"]
    confirmed_configs = list(dict.fromkeys((BASELINE, candidate)))
    base.write_json(out / "screen_tune_freeze.json", {
        "selected": candidate, "rows": rows, "HOLD_opened_in_this_run": False,
        "prior_HOLD_seen": True, "confirmation_configs": confirmed_configs,
    })
    prior.emit("SCREEN_TUNE", {"candidate": candidate, "rows": rows})
    for seed in SEEDS[1:]:
        set_seed(seed)
        seed_out = out / "models" / str(seed)
        seed_out.mkdir(parents=True)
        keys, _ = heads.train_teacher("fc_baseline", source.bags_fit, teacher_source, seed_out,
                                      data["device"], lambda unused: heads.ConditionedTeacher(128, 4))
        prior.student("fc_baseline", keys, data, seed_out)
        records.append(model_record(out, seed, "plain"))
        if CONFIGS[candidate][0] == "spectral":
            local = dict(data, keys=F.normalize(torch.tensor(keys, device=data["device"]), dim=1))
            base.seed_all(seed + 23)
            initial = graphmod.GraphStudent(data["device"])
            state = {k: v.detach().cpu().clone() for k, v in initial.state_dict().items()}
            del initial
            upstream.graph_student("fc_graph_spectral", graph, local, seed_out, state)
            records.append(model_record(out, seed, "spectral"))
        rows.extend(readouts(out, seed, confirmed_configs, data, shift_values, errors))
        base.write_json(out / "progress.json", {"rows": rows, "models": records})
    means = {config: float(np.mean([r["tune_PD"] for r in rows if r["config"] == config]))
             for config in confirmed_configs}
    by = {(r["seed"], r["config"]): r for r in rows}
    wins = sum(by[(s, candidate)]["tune_PD"] > by[(s, BASELINE)]["tune_PD"] for s in SEEDS)
    selected = candidate if means[candidate] > means[BASELINE] and wins >= 2 else BASELINE
    freeze = {
        "screen_selected": candidate, "selected": selected, "confirmed_configs": confirmed_configs,
        "mean_tune": means, "candidate_TUNE_seed_wins": wins, "rows": rows,
        "HOLD_opened_in_this_run": False, "prior_HOLD_seen": True, "canonical_seed": SEEDS[0],
    }
    base.write_json(out / "tune_freeze.json", freeze)
    base.write_json(out / "model_manifest.json", {"models": records, "shift_models_sha256": base.sha(out / "shift_models.npz")})
    with np.load(source.scoring_path, allow_pickle=False) as z:
        np.testing.assert_array_equal(z["perts_hold"].astype(str), source.perts["hold"])
        truth = np.asarray(z["global_delta_hold"], np.float32)
    scores = {}
    for row in rows:
        with np.load(out / "readouts" / str(row["seed"]) / (row["config"] + "_hold.npz"), allow_pickle=False) as z:
            score = panel.pearson_rows(z["gene_delta"], truth)
            row["hold_PD"] = float(panel.pearson_delta(z["gene_delta"], truth))
        scores[(row["seed"], row["config"])] = score
        row["hold_delta_vs_paired_baseline"] = float((score - scores[(row["seed"], BASELINE)]).mean())
        prior.emit("FINAL_ARM", row)
    summary = []
    for config in confirmed_configs:
        members = [r for r in rows if r["config"] == config]
        summary.append({"config": config, "seeds": SEEDS,
                        **{metric + "_mean": float(np.mean([r[metric] for r in members])) for metric in ("tune_PD", "hold_PD")},
                        **{metric + "_sd": float(np.std([r[metric] for r in members], ddof=1)) for metric in ("tune_PD", "hold_PD")}})
    diff = np.stack([scores[(s, candidate)] - scores[(s, BASELINE)] for s in SEEDS])
    rng = np.random.default_rng(98721)
    boot = []
    for _ in range(2000):
        seed_idx = rng.integers(0, len(SEEDS), len(SEEDS))
        pert_idx = rng.integers(0, diff.shape[1], diff.shape[1])
        boot.append(float(diff[seed_idx][:, pert_idx].mean()))
    canonical_error = max(abs(by[(SEEDS[0], model + "_r1000")]["hold_PD"] - expected[1])
                          for model, expected in EXPECTED.items())
    if canonical_error > 2e-6:
        raise RuntimeError("Canonical HOLD drift")
    result = {
        "selected_on_TUNE": selected, "screen_selected": candidate, "rows": rows, "summary": summary,
        "paired_candidate_minus_baseline": {
            "mean_TUNE": means[candidate] - means[BASELINE], "mean_HOLD": float(diff.mean()),
            "HOLD_seed_deltas": diff.mean(1).tolist(),
            "crossed_seed_perturbation_bootstrap_ci95": np.quantile(boot, [.025, .975]).tolist(),
            "limitation": "Three seeds only; exploratory observed HOLD; upstream representations fixed",
        },
        "canonical_hold_error": canonical_error, "scope": "Two predictor inputs x two shift penalties, then selected-vs-baseline confirmation",
    }
    base.write_json(out / "results.json", result)
    selected_record = next(r for r in records if r["seed"] == SEEDS[0] and r["model"] == CONFIGS[selected][0])
    base.write_json(out / "selected_model.json", {
        "configuration": selected, "canonical_seed": SEEDS[0], "model": selected_record,
        "shift_penalty": CONFIGS[selected][1], "shift_models": "shift_models.npz",
        "canonical_metrics": by[(SEEDS[0], selected)],
        "mean_metrics": next(r for r in summary if r["config"] == selected),
        "architecture": {"teacher_identity": "Family64+Control64", "teacher_response": "SVD64", "heads": 4,
                         "student_input_dim": 176 if CONFIGS[selected][0] == "plain" else 240, "K": 1,
                         "cluster_control_predictor_changed": False, "graph": CONFIGS[selected][0] == "spectral"},
        "scoring_truth_sha256": source.diagnostics["source_sha256"]["scoring_truth"],
        "selection_scope": "This bounded confirmation only; F+C was chosen after earlier HOLD inspection",
    })
    base.write_json(out / "run_checks.json", errors)
    prior.emit("COMPLETE", {"selected": selected, "summary": summary})


def verify(out):
    set_seed(SEEDS[0])
    folder = out / "verification_inputs"
    folder.mkdir()
    source, data = prior.prepare(folder)
    with np.load(out / "fc_identity.npz", allow_pickle=False) as z:
        fc = {s: z[s] for s in panel.SPLITS}
    graph = torch.load(out / "graph/graph_tensors.pt", map_location=data["device"], weights_only=True)
    manifest = panel.read_json(out / "model_manifest.json")
    if base.sha(out / "shift_models.npz") != manifest["shift_models_sha256"]:
        raise RuntimeError("Shift model drift")
    errors = panel.read_json(out / "run_checks.json")
    result = panel.read_json(out / "results.json")
    with np.load(out / "shift_models.npz", allow_pickle=False) as z:
        reconstructed = {}
        for penalty in PENALTIES:
            for s in ("tune", "hold"):
                p = np.asarray(z["predicted_control_" + s], np.float64)
                pa = np.concatenate((p, np.ones((len(p), 1))), 1)
                value = np.asarray(pa @ z["beta_" + str(penalty)], np.float32)
                assert_error(errors, f"fresh_shift/{penalty}/{s}", value, z[f"shift_{penalty}_{s}"])
                reconstructed[(penalty, s)] = value
    for record in manifest["models"]:
        seed, model = record["seed"], record["model"]
        model_dir = out / record["folder"]
        for filename, key in (("teacher.pt", "teacher_sha256"), ("student.pt", "student_sha256"), ("teacher_keys.npy", "teacher_keys_sha256")):
            if base.sha(model_dir / filename) != record[key]:
                raise RuntimeError("Checkpoint hash drift")
        teacher = heads.ConditionedTeacher(128, 4).to(data["device"])
        teacher.load_state_dict(torch.load(model_dir / "teacher.pt", map_location=data["device"], weights_only=True)["state_dict"])
        teacher.eval()
        with torch.no_grad():
            keys = heads.keys_for(teacher, torch.tensor(fc["fit"], device=data["device"]),
                                  torch.tensor(source.bags_fit, device=data["device"]), torch.tensor(source.masks_fit, device=data["device"])).cpu().numpy()
        assert_error(errors, f"fresh_teacher/{seed}/{model}", keys, np.load(model_dir / "teacher_keys.npy"))
        del teacher
        preds = predict_model(out, record, data, graph)
        for s, pred in preds.items():
            with np.load(model_dir / (s + ".npz"), allow_pickle=False) as z:
                for key in panel.PREDICTION_FIELDS:
                    assert_error(errors, f"fresh_student/{seed}/{model}/{s}/{key}", pred[key], z[key])
            for row in result["rows"]:
                if row["seed"] == seed and row["model"] == model:
                    actual = np.asarray(pred["coefficients"] @ data["decoder"].T + reconstructed[(row["penalty"], s)], np.float32)
                    with np.load(out / "readouts" / str(seed) / (row["config"] + "_" + s + ".npz"), allow_pickle=False) as z:
                        assert_error(errors, f"fresh_readout/{seed}/{row['config']}/{s}", actual, z["gene_delta"])
        torch.cuda.empty_cache()
    base.write_json(out / "runner_verification.json", {
        "verified": True, "fresh_process": True, "max_error": max(errors.values()),
        "canonical_hold_error": result["canonical_hold_error"], "errors": errors,
        "model_count": len(manifest["models"]), "readout_count": len(result["rows"]),
    })
    prior.emit("VERIFIED", {"max_error": max(errors.values()), "models": len(manifest["models"])})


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
