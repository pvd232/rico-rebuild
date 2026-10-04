"""FIT-only readout reconstruction over the exact frozen Direct-MIL candidate.

Actions/L4 only. ``labels`` materializes the previously audited population
contract in a separate data-only process. ``run`` reads only FIT/TUNE targets
until every arm and its prediction hash is frozen. ``verify`` replays saved
readout states in a fresh process, without refitting or reading response truth.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import SpectralClustering

from rico.experiments.archive import direct_mil_gap as gap
from rico.experiments.archive import direct_mil_gap_frozen as frozen

panel, base = gap.panel, gap.base
SPLITS = ("fit", "tune", "hold")
PENALTIES = (0.1, 1., 10., 100., 1000., 10000., 100000.)
SEED = 123460
AUDIT = gap.ROOT / "36277634346-1"
MEANS_HASH = "086dd5f0e93b1db8d80b45d7402786ac66a58c97c1183959d3a045faec412cc0"
TRUTH_HASH = "c3ffea909d91b41188ae5dbe892e71fbc50119b97eb5d69ebc80e5d224f96780"
PRIMARY_BASELINE = 0.5841139580122524
PRIMARY_HISTORICAL = 0.6084864347447181
ARMS = (
    ("CURRENT", "current", False, False),
    ("current_control_shift_retuned", "retuned", False, False),
    ("direct_control_ridge", "direct", False, False),
    ("calibration_no_routes", "current", True, False),
    ("calibration_routes16", "current", True, True),
    ("direct_control_calibration_no_routes", "direct", True, False),
    ("direct_control_calibration_routes16", "direct", True, True),
)


def guard():
    if os.environ.get("GITHUB_ACTIONS") != "true" or platform.node() != "mantra-rico-l4-regular-2":
        raise RuntimeError("Requires GitHub Actions on mantra-rico-l4-regular-2")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy(order="K") for k in z.files}


def save(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def labels(out):
    """Materialize immutable benchmark labels; no model or score is computed."""
    guard()
    out.mkdir(parents=True, exist_ok=False)
    means_path = AUDIT / "reconstruction/reconstructed_means.npz"
    truth_path = AUDIT / "cause/counterfactual_truths.npz"
    assert base.sha(means_path) == MEANS_HASH
    assert base.sha(truth_path) == TRUTH_HASH
    z = load(means_path)
    names = z["perts"].astype(str)
    assert names[0] == "non-targeting"
    lookup = {p: i for i, p in enumerate(names)}
    assert len(lookup) == len(names)
    # Same float32 delta followed by float64 control exchange as verified audit.
    old_delta = z["historical"] - z["historical"][0]
    mixed = old_delta.astype(np.float64) + z["historical"][0] - z["current"][0]
    rows = []
    with np.load(gap.base.BASE_ROOT / "global_control_scoring_truth.npz", allow_pickle=False) as current:
        for split in SPLITS:
            perts = current["perts_" + split].astype(str)
            idx = np.array([lookup[p] for p in perts])
            if split == "hold":
                with np.load(truth_path, allow_pickle=False) as audit:
                    np.testing.assert_array_equal(mixed[idx], audit["historical_treated_current_controls"])
            path = out / (split + ".npz")
            save(path, perts=perts, gene_delta=mixed[idx], current_gene_delta=current["global_delta_" + split],
                 response_gene_ids=current["response_gene_ids"], treated_counts=z["old_counts"][idx],
                 control_count=z["current_counts"][0])
            rows.append({"split": split, "path": str(path), "sha256": base.sha(path), "rows": len(perts)})
    base.write_json(out / "manifest.json", {
        "contract": "historical_treated_current_controls_v1", "user_authorized": True,
        "label_materialization_only": True, "no_model_access_or_selection": True,
        "historical_treated_cells": 310385 - 10691, "current_control_cells": 10576,
        "source_means_sha256": MEANS_HASH, "source_counterfactual_sha256": TRUTH_HASH,
        "source_viper_revision": "daa91e19024e9444104241ec6727e6db22143ed056fbbb2fc92bb6bd6b881e69",
        "files": rows, "source_commit": os.environ["GITHUB_SHA"], "run_id": os.environ["GITHUB_RUN_ID"]})
    print("READOUT_LABELS_FROZEN", json.dumps(rows), flush=True)


def ridge_fit(x, y, penalty):
    """Unstandardized ridge with an unpenalized intercept, matching control path."""
    a = np.column_stack((x, np.ones(len(x)))).astype(np.float64)
    reg = np.eye(a.shape[1]) * penalty
    reg[-1, -1] = 0.
    return np.linalg.solve(a.T @ a + reg, a.T @ np.asarray(y, np.float64))


def ridge_apply(x, beta):
    a = np.column_stack((x, np.ones(len(x)))).astype(np.float64)
    return np.asarray(a @ beta, np.float32)


def signed(c):
    return np.concatenate((np.maximum(c, 0), np.maximum(-c, 0)), axis=1)


def route_fit(fit_targets, decoder):
    """16 coactivation groups of signed current programs; all learned rows FIT.

    The unrotated current response basis stays fixed. As in the old builder,
    a centered signed-program correlation graph becomes (1+corr)/2 affinity.
    We use its usage-only spectral clustering, with no archived rotation,
    family blend, mapping, or TUNE rows. These are empirical response groups,
    not externally annotated pathways. Decoder norms make occupancy invariant
    to reciprocal rescaling of a coefficient and its decoder column.
    """
    scale = np.maximum(np.linalg.norm(decoder.astype(np.float64), axis=0), 1e-12)
    usage = signed(fit_targets.astype(np.float64) * scale)
    centered = usage - usage.mean(0)
    norms = np.linalg.norm(centered, axis=0)
    active = norms > 1e-8
    assert active.sum() >= 16
    unit = centered[:, active] / norms[active]
    affinity = np.clip((unit.T @ unit + 1.) * .5, 0., 1.)
    affinity = (affinity + affinity.T) * .5
    np.fill_diagonal(affinity, 1.)
    active_labels = SpectralClustering(n_clusters=16, affinity="precomputed", assign_labels="kmeans",
        random_state=SEED, n_init=64, eigen_solver="arpack").fit_predict(affinity)
    assert len(np.unique(active_labels)) == 16
    # Canonical labels follow the minimum original signed-program index.
    active_indices = np.flatnonzero(active)
    order = sorted(range(16), key=lambda k: int(active_indices[active_labels == k].min()))
    remap = np.argsort(order)
    labels_all = np.full(len(norms), -1, dtype=np.int64)
    labels_all[active] = remap[active_labels]
    # A FIT-constant channel has no learnable coactivation. Route it by its
    # signed gene loading to the nearest active group's loading centroid.
    directions = np.concatenate((decoder.T / scale[:, None], -decoder.T / scale[:, None]))
    centers = np.stack([directions[labels_all == k].mean(0) for k in range(16)])
    centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-12)
    if (~active).any():
        labels_all[~active] = (directions[~active] @ centers.T).argmax(1)
    mapper = np.eye(16, dtype=np.float32)[labels_all]
    stats = {"fit_rows": len(fit_targets), "programs": fit_targets.shape[1],
        "signed_channels": len(norms), "active_channels": int(active.sum()),
        "inactive_loading_fallback_channels": int((~active).sum()),
        "group_sizes": np.bincount(labels_all, minlength=16).tolist(),
        "construction": "FIT-only signed-program correlation, usage-only spectral16, no rotation",
        "external_semantic_annotations": False, "TUNE_rows_used_for_grouping": 0,
        "HOLD_rows_used_for_grouping": 0}
    return {"mapper": mapper, "scale": scale, "labels": labels_all}, stats


def route_apply(coeff, state):
    u = signed(np.asarray(coeff, np.float64) * state["scale"])
    mass = u.sum(1, keepdims=True)
    out = np.asarray((u @ state["mapper"]) / np.maximum(mass, 1e-12), np.float32)
    assert np.isfinite(out).all() and out.min() >= 0
    np.testing.assert_allclose(out.sum(1)[mass[:, 0] > 1e-12], 1., atol=2e-7)
    return out


def features(coeff, ctrl, route):
    return np.concatenate(([coeff] + ([] if route is None else [route]) + [ctrl]), axis=1).astype(np.float32)


def apply_calibration(x, prediction, state):
    xt = torch.tensor(x, device="cuda")
    mean = torch.tensor(state["mean"], device="cuda")
    std = torch.tensor(state["std"], device="cuda")
    design = torch.cat(((xt - mean) / std, torch.ones((len(x), 1), device="cuda")), 1)
    correction = design @ torch.tensor(state["beta"], device="cuda")
    corrected = (torch.tensor(prediction, device="cuda") + .58 * correction).cpu().numpy()
    return np.asarray(corrected * state["slope"], np.float32)


def fit_calibration(x, prediction, truth):
    """Historical residual ridge/shrink/gene slopes, learned from FIT only."""
    xt = torch.tensor(x, device="cuda")
    mean = xt.mean(0, keepdim=True)
    std = xt.std(0, unbiased=False, keepdim=True).clamp_min(1e-6)
    design = torch.cat(((xt - mean) / std, torch.ones((len(x), 1), device="cuda")), 1)
    residual = torch.tensor(np.asarray(truth, np.float32) - prediction, device="cuda")
    gram = design.T @ design + 1400. * torch.eye(design.shape[1], device="cuda")
    beta = torch.cholesky_solve(design.T @ residual, torch.linalg.cholesky(gram))
    corrected = (torch.tensor(prediction, device="cuda") + .58 * (design @ beta)).cpu().numpy()
    y = np.asarray(truth, np.float32)
    slope = np.clip((np.sum(corrected * y, axis=0) + 10.) /
                    (np.sum(corrected ** 2, axis=0) + 10.), .75, 1.35).astype(np.float32)
    state = {"mean": mean.cpu().numpy(), "std": std.cpu().numpy(),
             "beta": beta.cpu().numpy(), "slope": slope}
    np.testing.assert_array_equal(apply_calibration(x, prediction, state), corrected * slope)
    return state


def run(args):
    guard()
    data = gap.context(args)
    gap.replay(argparse.Namespace(out=args.out / "baseline"), data)
    label_manifest = json.loads((args.out / "labels/manifest.json").read_text())
    for row in label_manifest["files"]:
        assert base.sha(Path(row["path"])) == row["sha256"]  # bytes only
    truth = {}
    for s in ("fit", "tune"):
        z = load(args.out / "labels" / (s + ".npz"))
        np.testing.assert_array_equal(z["perts"], data["perts"][s])
        truth[s] = z["gene_delta"]
    model, source = gap.load_model(SEED, data)
    predictions, retrieval = frozen.predict(model, data, .2, 4., data["memory"])
    coeff = {s: predictions[s]["coefficients"] for s in SPLITS}
    qcoeff = {s: predictions[s]["coefficients_q_only"] for s in SPLITS}
    with np.load(args.stack / "response_target_bundle.npz", allow_pickle=False) as z:
        targets = {s: z["coefficient_targets_" + s].copy() for s in ("fit", "tune")}
        target_shift = z["gene_shift_fit"].copy()
    with np.load(args.stack / "ctrl19_holdout.npz", allow_pickle=False) as z:
        observed_ctrl = {s: z["ctrl19_" + s].copy() for s in ("fit", "tune")}
        ctrl = {s: np.asarray(z["cluster_probability_" + s] @ z["cluster_decoder"], np.float32) for s in SPLITS}
    assert observed_ctrl["fit"].shape[1] == 20
    legacy = {s: data["legacy"][s][:, :64].cpu().numpy() for s in SPLITS}
    current_shift = {s: panel._ridge_predict(observed_ctrl["fit"], target_shift, ctrl[s], data["shift_penalty"]) for s in SPLITS}
    save(args.out / "models/current_shift.npz", beta=ridge_fit(observed_ctrl["fit"], target_shift, data["shift_penalty"]))
    save(args.out / "models/decoder.npz", decoder=data["decoder"])
    for s in SPLITS:
        save(args.out / "inputs" / (s + ".npz"), family64=legacy[s], current_control=ctrl[s])
    for s in ("tune", "hold"):
        np.testing.assert_array_equal(current_shift[s], data["shifts"][s])
        with np.load(source / (s + ".npz"), allow_pickle=False) as z:
            np.testing.assert_array_equal(coeff[s], z["coefficients"])
            np.testing.assert_array_equal(predictions[s]["gene_delta"], z["gene_delta"])
    controls = {"current": ctrl, "retuned": ctrl}
    ctrl_grid = []
    for penalty in PENALTIES:
        beta = ridge_fit(legacy["fit"], observed_ctrl["fit"], penalty)
        estimate = ridge_apply(legacy["tune"], beta)
        ctrl_grid.append({"penalty": penalty, "tune_control_MSE": float(np.mean((estimate - observed_ctrl["tune"]) ** 2))})
    ctrl_penalty = min(ctrl_grid, key=lambda r: r["tune_control_MSE"])["penalty"]
    control_beta = ridge_fit(legacy["fit"], observed_ctrl["fit"], ctrl_penalty)
    controls["direct"] = {s: ridge_apply(legacy[s], control_beta) for s in SPLITS}
    save(args.out / "models/control_predictor.npz", beta=control_beta)
    decoded = {s: np.asarray(coeff[s] @ data["decoder"].T, np.float32) for s in SPLITS}
    qdecoded = {s: np.asarray(qcoeff[s] @ data["decoder"].T, np.float32) for s in SPLITS}
    shifts, shift_grid, selected_shift = {"current": current_shift}, {}, {"current": data["shift_penalty"]}
    for kind in ("retuned", "direct"):
        grid = []
        for penalty in PENALTIES:
            beta = ridge_fit(observed_ctrl["fit"], target_shift, penalty)
            estimate = ridge_apply(controls[kind]["tune"], beta)
            grid.append({"penalty": penalty, "tune_PD": float(panel.pearson_delta(decoded["tune"] + estimate, truth["tune"]))})
        selected_shift[kind] = max(grid, key=lambda r: r["tune_PD"])["penalty"]
        beta = ridge_fit(observed_ctrl["fit"], target_shift, selected_shift[kind])
        shifts[kind] = {s: ridge_apply(controls[kind][s], beta) for s in SPLITS}
        save(args.out / "models" / (kind + "_shift.npz"), beta=beta)
        shift_grid[kind] = grid
    route_state, route_stats = route_fit(targets["fit"], data["decoder"])
    routes = {s: route_apply(coeff[s], route_state) for s in SPLITS}
    qroutes = {s: route_apply(qcoeff[s], route_state) for s in SPLITS}
    save(args.out / "models/routes16.npz", **route_state)
    base.write_json(args.out / "route_diagnostics.json", route_stats)
    base.write_json(args.out / "control_selection.json", {"control_grid": ctrl_grid, "selected_control_penalty": ctrl_penalty,
        "shift_grids": shift_grid, "selected_shift_penalties": selected_shift,
        "FIT_plus_TUNE_refit": False, "TUNE_HOLD_route_identical": True})
    collapse = frozen.collapse_statistics(model, data)
    alignment = float(np.mean(np.sum(predictions["fit"]["student_query"] * data["keys"].cpu().numpy(), axis=1)))
    shared = {"coefficient_row_correlation": {s: float(panel.pearson_rows(coeff[s], targets[s]).mean()) for s in ("fit", "tune")},
        "teacher_alignment_fit": alignment, "teacher_alignment_tune": None,
        "unavailable_diagnostics": {"teacher_alignment_tune": "Frozen current archive has FIT teacher keys only"},
        "collapse": collapse, "retrieval": retrieval,
        "FIT_prediction_scope": "self donor excluded; frozen student FIT identities are supervised, not out-of-fold",
        "checkpoint_sha256": gap.pinned.PINNED_BASELINES[SEED], "selected_epoch": 16,
        "source_commit": os.environ["GITHUB_SHA"], "github_run_id": os.environ["GITHUB_RUN_ID"],
        "input_artifact_hashes": data["hashes"], "population_manifest": label_manifest}
    records = []
    for name, kind, calibrate, route_on in ARMS:
        folder = args.out / "arms" / name
        folder.mkdir(parents=True)
        primary = {s: np.asarray(decoded[s] + shifts[kind][s], np.float32) for s in SPLITS}
        qprimary = {s: np.asarray(qdecoded[s] + shifts[kind][s], np.float32) for s in SPLITS}
        feature = {s: features(coeff[s], controls[kind][s], routes[s] if route_on else None) for s in SPLITS}
        qfeature = {s: features(qcoeff[s], controls[kind][s], qroutes[s] if route_on else None) for s in SPLITS}
        state = fit_calibration(feature["fit"], primary["fit"], truth["fit"]) if calibrate else None
        if state is not None:
            save(folder / "calibration.npz", **state)
        result = {s: apply_calibration(feature[s], primary[s], state) if calibrate else primary[s] for s in SPLITS}
        qresult = {s: apply_calibration(qfeature[s], qprimary[s], state) if calibrate else qprimary[s] for s in SPLITS}
        row = {**shared, "arm": name, "seed": SEED, "MIL_retrained": False,
            "changed_components": ([] if name == "CURRENT" else
                (["control_shift_penalty"] if kind == "retuned" else ["control_prediction_Family64_ridge", "control_shift_penalty"] if kind == "direct" else []) +
                (["FIT_residual_ridge", "FIT_gene_slopes"] if calibrate else []) + (["FIT_route16"] if route_on else [])),
            "control_kind": kind, "calibrated": calibrate, "routes16": route_on,
            "feature_dimension_including_intercept": feature["fit"].shape[1] + 1 if calibrate else None,
            "calibration_settings": {"ridge_alpha": 1400., "shrink": .58, "slope_ridge": 10., "slope_clip": [.75, 1.35]} if calibrate else None,
            "tune_PD": float(panel.pearson_delta(result["tune"], truth["tune"])),
            "fit_PD": float(panel.pearson_delta(result["fit"], truth["fit"])),
            "legality": {"FIT_used_for_fitting": name != "CURRENT", "TUNE_used_for_selection_only": True,
                "FIT_plus_TUNE_refit": False, "HOLD_response_truth_access_before_freeze": False,
                "scope": "New fitting process; immutable labels materialized separately and baseline replay is an explicit prior gate",
                "archived_learned_inputs_used": False, "upstream_strict_certified": True,
                "TUNE_HOLD_control_deployment_route_identical": True}}
        for s in SPLITS:
            save(folder / (s + ".npz"), perts=data["perts"][s], gene_delta=result[s],
                gene_delta_q_only=qresult[s], step02_gene_delta=primary[s], coefficients=coeff[s],
                control=controls[kind][s], route16=routes[s], feature=feature[s], query_feature=qfeature[s],
                query_step02_gene_delta=qprimary[s])
        row["hold_prediction_sha256"] = base.sha(folder / "hold.npz")
        row["calibration_sha256"] = base.sha(folder / "calibration.npz") if calibrate else None
        records.append(row)
        base.write_json(folder / "tune_result.json", row)
        print("CURRENT_READOUT_TUNE", json.dumps({k: row[k] for k in ("arm", "fit_PD", "tune_PD")}), flush=True)
    ranking = sorted(records, key=lambda r: r["tune_PD"], reverse=True)
    base.write_json(args.out / "tune_freeze.json", {"selected_arm": ranking[0]["arm"], "ranking": [r["arm"] for r in ranking],
        "selection_metric": "TUNE PearsonDelta, historical treated/current controls", "HOLD_access_for_new_arms": False,
        "hold_prediction_sha256": {r["arm"]: r["hold_prediction_sha256"] for r in records}})
    # Evaluation begins only after all model/prediction hashes and ranking exist.
    hold = load(args.out / "labels/hold.npz")
    np.testing.assert_array_equal(hold["perts"], data["perts"]["hold"])
    for row in records:
        pred = load(args.out / "arms" / row["arm"] / "hold.npz")
        score = float(panel.pearson_delta(pred["gene_delta"], hold["gene_delta"]))
        row.update(step02_hold_PD=float(panel.pearson_delta(pred["step02_gene_delta"], hold["gene_delta"])),
            step03_hold_PD=score, query_only_hold_PD=float(panel.pearson_delta(pred["gene_delta_q_only"], hold["gene_delta"])),
            original_current_truth_hold_PD=float(panel.pearson_delta(pred["gene_delta"], hold["current_gene_delta"])),
            delta_hold_vs_population_baseline=score - PRIMARY_BASELINE,
            recovered_fraction_on_chosen_population=(score - PRIMARY_BASELINE) / (PRIMARY_HISTORICAL - PRIMARY_BASELINE))
        if row["arm"] == "CURRENT":
            assert abs(score - PRIMARY_BASELINE) < 1e-12
            assert abs(row["original_current_truth_hold_PD"] - gap.CURRENT) < 1e-12
        print("CURRENT_READOUT_HOLD", json.dumps({k: row[k] for k in ("arm", "tune_PD", "step02_hold_PD", "step03_hold_PD", "original_current_truth_hold_PD", "delta_hold_vs_population_baseline")}), flush=True)
    base.write_json(args.out / "results.json", records)
    table = ["| Arm | TUNE PD | Step02 HOLD | Step03 HOLD | Delta vs baseline | Original-truth HOLD |", "|---|---:|---:|---:|---:|---:|"]
    for r in records:
        table.append(f"| {r['arm']} | {r['tune_PD']:.9f} | {r['step02_hold_PD']:.9f} | {r['step03_hold_PD']:.9f} | {r['delta_hold_vs_population_baseline']:+.9f} | {r['original_current_truth_hold_PD']:.9f} |")
    (args.out / "results.md").write_text("\n".join(table) + "\n")


def verify(out):
    """Fresh-process state replay, including route maps and query-only readout."""
    guard()
    records = json.loads((out / "results.json").read_text())
    route_state = load(out / "models/routes16.npz")
    decoder = load(out / "models/decoder.npz")["decoder"]
    control_beta = load(out / "models/control_predictor.npz")["beta"]
    errors = {}
    for row in records:
        folder = out / "arms" / row["arm"]
        state = load(folder / "calibration.npz") if row["calibrated"] else None
        assert base.sha(folder / "hold.npz") == row["hold_prediction_sha256"]
        for s in SPLITS:
            pred = load(folder / (s + ".npz"))
            inputs = load(out / "inputs" / (s + ".npz"))
            control = ridge_apply(inputs["family64"], control_beta) if row["control_kind"] == "direct" else inputs["current_control"]
            np.testing.assert_array_equal(control, pred["control"])
            shift_beta = load(out / "models" / (row["control_kind"] + "_shift.npz"))["beta"]
            step02 = np.asarray(pred["coefficients"] @ decoder.T + ridge_apply(control, shift_beta), np.float32)
            np.testing.assert_array_equal(step02, pred["step02_gene_delta"])
            route = route_apply(pred["coefficients"], route_state)
            np.testing.assert_array_equal(route, pred["route16"])
            x = features(pred["coefficients"], pred["control"], route if row["routes16"] else None)
            np.testing.assert_array_equal(x, pred["feature"])
            actual = apply_calibration(x, pred["step02_gene_delta"], state) if state else pred["step02_gene_delta"]
            qactual = apply_calibration(pred["query_feature"], pred["query_step02_gene_delta"], state) if state else pred["query_step02_gene_delta"]
            error = max(float(np.max(np.abs(actual - pred["gene_delta"]))), float(np.max(np.abs(qactual - pred["gene_delta_q_only"]))))
            errors[row["arm"] + "/" + s] = error
            assert error == 0., (row["arm"], s, error)
    base.write_json(out / "runner_verification.json", {"verified": True, "max_absolute_error": max(errors.values()),
        "per_arm_split_errors": errors, "scope": "Fresh-process route/design/calibration replay; MIL root separately replayed with exact hashes",
        "source_commit": os.environ["GITHUB_SHA"], "run_id": os.environ["GITHUB_RUN_ID"],
        "host": platform.node(), "torch": torch.__version__, "numpy": np.__version__, "gpu": torch.cuda.get_device_name(0)})
    print("CURRENT_READOUT_VERIFIED", max(errors.values()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("labels", "run", "verify"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.phase == "labels":
        labels(args.out / "labels")
    elif args.phase == "run":
        run(args)
    else:
        verify(args.out)
