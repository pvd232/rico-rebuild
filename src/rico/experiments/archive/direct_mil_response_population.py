"""Population-only response A/Bs; controls, descriptors and teacher stay frozen.

All numerical execution is restricted to Actions on the dedicated NVIDIA L4.
The data-only preparation process separates FIT/TUNE population changes from
HOLD evaluation. The fitting process freezes every prediction and TUNE ranking
before opening HOLD labels. Verification runs in a separate process.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from rico.config import ResponseProgramBankConfig
from rico.domain.response_programs import _fit_response_programs
from rico.experiments.archive import direct_mil_current_readout as readout
from rico.experiments.archive import direct_mil_gap as gap
from rico.experiments.archive import direct_mil_gap_frozen as frozen
from rico.experiments.archive import direct_mil_gap_learning as learning
from rico.hashing import typed_array_sha256

panel, base = gap.panel, gap.base
SPLITS = ("fit", "tune", "hold")
SEED = 123460
ROOT = gap.ROOT / "36280677658-1"
CONFIG = Path("configs/frozen_direct_mil_current_readout_candidate_2026-09-26.json")
METADATA = Path("archive/reports/direct_mil_gap/response_population/source_metadata")
BASELINE = 0.5851968170946921
TARGET = 0.6084864347447181
# name, coefficient basis, donor population, training-target population, retrain
ARMS = (
    ("CURRENT", "current", "current", "current", False),
    ("donors_restored_frozen_student", "current", "restored", "current", False),
    ("targets_restored", "current", "current", "restored", True),
    ("donors_restored_retrained", "current", "restored", "current", True),
    ("donors_targets_restored", "current", "restored", "restored", True),
    ("rebuilt_basis_frozen_student", "rebuilt", "restored", "restored", False),
    ("rebuilt_basis_retrained", "rebuilt", "restored", "restored", True),
)


def write(path, obj):
    base.write_json(path, obj)


def prepare(out):
    """Materialize FIT/TUNE mean changes; no model or scores in this process."""
    readout.guard()
    out.mkdir(parents=True, exist_ok=False)
    config = panel.read_json(CONFIG)
    assert config["selected_arm"] == "current_control_shift_retuned"
    assert config["gene_shift"]["ridge_alpha"] == 10000.0
    means_path = readout.AUDIT / "reconstruction/reconstructed_means.npz"
    assert base.sha(means_path) == readout.MEANS_HASH
    means = readout.load(means_path)
    lookup = {str(p): i for i, p in enumerate(means["perts"])}
    rows = []
    for source in config["population_manifest"]["files"]:
        s = source["split"]
        p = ROOT / "labels" / (s + ".npz")
        assert base.sha(p) == source["sha256"]
        dest = out / "labels" / p.name
        dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(p, dest)
        # HOLD is copied and hashed as opaque bytes, never used for construction.
        if s == "hold":
            continue
        z = readout.load(p)
        ix = np.array([lookup[str(p)] for p in z["perts"]])
        delta = means["historical"][ix].astype(np.float64) - means["current"][ix]
        target = out / "population" / (s + ".npz")
        readout.save(
            target,
            perts=z["perts"],
            response_gene_ids=z["response_gene_ids"],
            treated_mean_change=delta,
            historical_counts=means["old_counts"][ix],
            current_counts=means["current_counts"][ix],
        )
        rows.append(
            {
                "split": s,
                "historical_cells": int(means["old_counts"][ix].sum()),
                "current_cells": int(means["current_counts"][ix].sum()),
                "changed_perturbations": int(
                    np.count_nonzero(
                        means["old_counts"][ix] != means["current_counts"][ix]
                    )
                ),
                "path": str(target),
                "sha256": base.sha(target),
            }
        )
    for name, expected in (
        (
            "response_program_bank.json",
            "e06fcb9b8d2aad5c7ba8ffe0d9cc19dac6057725aff6569592a68ab2c9b7a9e7",
        ),
        (
            "response_coordinates.json",
            "faa83d52efb8def520d5c3920fd20d108d02c241199773af0f5514abb1c2d37d",
        ),
    ):
        assert base.sha(METADATA / name) == expected
        dest = out / "source_metadata" / name
        dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(METADATA / name, dest)
    write(
        out / "population_manifest.json",
        {
            "contract": config["population_contract"],
            "source_means_sha256": readout.MEANS_HASH,
            "data_only_process": True,
            "matched_control_means": "unchanged",
            "control_predictor": "unchanged",
            "gene_shift_ridge": "unchanged alpha10000",
            "rows": rows,
            "source_commit": os.environ["GITHUB_SHA"],
            "github_run_id": os.environ["GITHUB_RUN_ID"],
        },
    )
    print("POPULATION_PREPARED", json.dumps(rows), flush=True)


def load_current(args):
    data = gap.context(args)
    config = panel.read_json(CONFIG)
    shift_path = ROOT / "models/retuned_shift.npz"
    assert base.sha(shift_path) == config["model_artifacts"]["gene_shift"]["sha256"]
    beta = readout.load(shift_path)["beta"]
    shifts = {}
    for s in SPLITS:
        p = ROOT / "inputs" / (s + ".npz")
        assert base.sha(p) == config["frozen_control_prediction_artifacts"][s]["sha256"]
        x = readout.load(p)
        shifts[s] = readout.ridge_apply(x["current_control"], beta)
    truth = {}
    for s in ("fit", "tune"):
        p = args.out / "labels" / (s + ".npz")
        source = next(
            r for r in config["population_manifest"]["files"] if r["split"] == s
        )
        assert base.sha(p) == source["sha256"]
        z = readout.load(p)
        np.testing.assert_array_equal(z["perts"], data["perts"][s])
        truth[s] = z["gene_delta"]
    current = {
        **data,
        "shifts": shifts,
        "truth_tune": truth["tune"],
        "teacher_tune": None,
    }
    return data, current, truth


def projector(decoder):
    """Exact centered ridge formula used by the current cell-coordinate stage."""
    w = torch.tensor(decoder, device="cuda", dtype=torch.float32)
    b = w - w.mean(0, keepdim=True)
    eye = torch.eye(w.shape[1], device="cuda")
    return b @ torch.linalg.solve(b.T @ b + 0.001 * eye, eye)


def project(values, encoding):
    return (
        (torch.tensor(values, device="cuda", dtype=torch.float32) @ encoding)
        .cpu()
        .numpy()
    )


def build_targets(args, current, truth):
    """Refit only the response construction; never alter a control reference."""
    meta = panel.read_json(args.out / "source_metadata/response_program_bank.json")
    coordinate = panel.read_json(args.out / "source_metadata/response_coordinates.json")
    assert meta["refit_scope"] == "fit_only" and meta["refit_row_count"] == 1427
    assert (
        typed_array_sha256(current["decoder"])
        == meta["programs_sha256"]
        == coordinate["decoder_sha256"]
    )
    assert coordinate["diagnostics"]["encoding_ridge"] == 0.001
    cfg = ResponseProgramBankConfig(
        refit_scope="fit_only",
        component_count=210,
        coefficient_threshold=0.15,
        dictionary_ridge=0.001,
    )
    assert all(
        getattr(cfg, k) == meta["solver"][k]
        for k in ("component_count", "coefficient_threshold", "dictionary_ridge")
    )
    old, residual, restored_residual, changes = {}, {}, {}, {}
    with np.load(args.stack / "response_target_bundle.npz", allow_pickle=False) as z:
        for s in ("fit", "tune"):
            old[s] = z["coefficient_targets_" + s].copy()
            residual[s] = z["matched_delta_" + s].copy()
            p = readout.load(args.out / "population" / (s + ".npz"))
            np.testing.assert_array_equal(p["perts"], z["perts_" + s])
            np.testing.assert_array_equal(
                p["response_gene_ids"], z["response_gene_ids"]
            )
            changes[s] = p["treated_mean_change"]
            restored_residual[s] = np.asarray(
                residual[s].astype(np.float64) + changes[s], np.float32
            )
            # The matched-control-to-global-control target must remain identical.
            np.testing.assert_allclose(
                restored_residual[s] + z["gene_shift_" + s], truth[s], rtol=0, atol=2e-6
            )
    encoding = projector(current["decoder"])
    projection_errors = {}
    for s in old:
        projected = project(residual[s], encoding)
        projection_errors[s] = float(abs(projected - old[s]).max())
        np.testing.assert_allclose(projected, old[s], rtol=5e-5, atol=5e-5)
    # Anchor the unchanged population to the exact archived coefficient means.
    # Projection is linear: E[(x + delta)P] = E[xP] + delta P.
    restored = {
        s: np.asarray(old[s] + project(changes[s], encoding), np.float32) for s in old
    }
    # Verify the *same* builder on the current population before rebuilding it.
    reference_fit = _fit_response_programs(residual["fit"], cfg, device="cuda")
    a, b = reference_fit.programs, current["decoder"]
    similarity = (
        a.T
        @ b
        / np.maximum(
            np.linalg.norm(a, axis=0)[:, None] * np.linalg.norm(b, axis=0)[None, :],
            1e-30,
        )
    )
    ix, iy = linear_sum_assignment(-abs(similarity))
    aligned = np.empty_like(a)
    aligned[:, iy] = a[:, ix] * np.sign(similarity[ix, iy])[None, :]
    relative = float(np.linalg.norm(aligned - b) / np.linalg.norm(b))
    parity = {
        "coefficient_projection_max_abs_error": projection_errors,
        "current_builder_decoder_bit_exact": bool(np.array_equal(a, b)),
        "current_builder_sign_permutation_aligned_relative_error": relative,
        "minimum_matched_program_cosine": float(abs(similarity[ix, iy]).min()),
        "allowed_relative_decoder_error": 0.001,
    }
    write(args.out / "response_builder_parity.json", parity)
    assert relative < 0.001, (
        "Current response builder not reproduced; do not run population arms"
    )
    fitted = _fit_response_programs(restored_residual["fit"], cfg, device="cuda")
    new_encoding = projector(fitted.programs)
    rebuilt = {s: project(restored_residual[s], new_encoding) for s in old}
    arrays = {
        "decoder_current": b,
        "decoder_rebuilt": fitted.programs,
        "singular_values_rebuilt": fitted.singular_values,
        "projection_current": encoding.cpu().numpy(),
        "projection_rebuilt": new_encoding.cpu().numpy(),
    }
    for s in old:
        arrays.update(
            {
                f"current_{s}": old[s],
                f"restored_{s}": restored[s],
                f"rebuilt_{s}": rebuilt[s],
                f"matched_current_{s}": residual[s],
                f"matched_restored_{s}": restored_residual[s],
            }
        )
    readout.save(args.out / "response_targets.npz", **arrays)
    write(
        args.out / "response_build.json",
        {
            "config": cfg.model_dump(mode="json"),
            "encoding_ridge": 0.001,
            "encoding_centered_over_genes": True,
            "SVD_training_rows": 1427,
            "TUNE_used_in_SVD": False,
            "HOLD_used": False,
            "mean_projection_equivalence": "Linear cell-coordinate projection commutes with perturbation averaging; archived means anchor current-basis arms to eliminate rounding-only baseline changes",
            "current_source_programs_sha256": meta["programs_sha256"],
            "rebuilt_decoder_array_sha256": typed_array_sha256(fitted.programs),
            "target_file_sha256": base.sha(args.out / "response_targets.npz"),
            "restored_FIT_reconstruction_rmse": float(
                fitted.reconstruction_rmse.mean()
            ),
            "coefficient_change_rms": {
                s: float(np.sqrt(np.mean((restored[s] - old[s]) ** 2))) for s in old
            },
        },
    )
    print("RESPONSE_BUILD", json.dumps(parity), flush=True)
    return arrays


def arm_data(current, arrays, spec):
    _, basis, donors, target, _ = spec
    memory_prefix = "rebuilt" if basis == "rebuilt" else donors
    target_prefix = "rebuilt" if basis == "rebuilt" else target
    data = {
        **current,
        "memory": torch.tensor(arrays[memory_prefix + "_fit"], device="cuda"),
        "decoder": arrays["decoder_" + basis],
        "targets": {
            s: torch.tensor(arrays[target_prefix + "_" + s], device="cuda")
            for s in ("fit", "tune")
        },
    }
    return data


def numeric_terms(values):
    return {
        k: (float(v) if bool(torch.isfinite(v)) else None)
        for k, v in zip(
            ("total", "coefficient_MSE", "coefficient_corr_loss", "identity_loss"),
            values,
        )
    }


def train(data, name):
    """Exact canonical constructor, batches, loss, optimizer and 16-epoch budget."""
    model = gap.pinned.initialize("baseline", SEED, data["device"])
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=base.LR, weight_decay=base.WD, fused=True
    )
    rng = torch.Generator(device="cuda").manual_seed(SEED + 29)
    history = []
    for epoch in range(1, 17):
        model.train()
        order = torch.randperm(len(data["memory"]), generator=rng, device="cuda")
        for start in range(0, len(order), base.BATCH):
            values = learning.terms(
                model, data, "fit", {}, order[start : start + base.BATCH]
            )
            if not torch.isfinite(values[0]):
                raise RuntimeError("Nonfinite FIT loss")
            optimizer.zero_grad(set_to_none=True)
            values[0].backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), base.GRAD_CLIP, error_if_nonfinite=True
            )
            optimizer.step()
        model.eval()
        with torch.no_grad():
            record = {
                "epoch": epoch,
                **{
                    s: numeric_terms(learning.terms(model, data, s, {}))
                    for s in ("fit", "tune")
                },
            }
        history.append(record)
        print("POPULATION_EPOCH", json.dumps({"arm": name, **record}), flush=True)
    return model, history


def predict(model, data):
    pred, stats = frozen.predict(model, data, 0.2, 4.0, data["memory"])
    for s in SPLITS:
        for suffix in ("", "_q_only"):
            pred[s]["gene_delta" + suffix] = np.asarray(
                pred[s]["coefficients" + suffix] @ data["decoder"].T
                + data["shifts"][s],
                np.float32,
            )
    return pred, stats


def run(args):
    readout.guard()
    original, current, truth = load_current(args)
    gap.replay(argparse.Namespace(out=args.out / "baseline_original"), original)
    immutable, _ = gap.load_model(SEED, current)
    baseline, _ = predict(immutable, current)
    for s in SPLITS:
        saved = readout.load(ROOT / "arms/current_control_shift_retuned" / (s + ".npz"))
        for k in ("coefficients", "gene_delta", "gene_delta_q_only"):
            np.testing.assert_array_equal(baseline[s][k], saved[k])
    arrays = build_targets(args, current, truth)
    # A no-change training-loop verification never replaces the immutable root.
    model, reference_history = train(
        arm_data(current, arrays, ARMS[0]), "TRAINING_PARITY_ONLY"
    )
    error = max(
        float((v - immutable.state_dict()[k]).abs().max())
        for k, v in model.state_dict().items()
    )
    write(
        args.out / "training_parity.json",
        {
            "max_parameter_error": error,
            "replaces_baseline": False,
            "history": reference_history,
        },
    )
    assert error <= 1e-7, "Training loop differs from frozen candidate; stop"
    manifest = {
        **current["hashes"],
        str(CONFIG): base.sha(CONFIG),
        str(Path(__file__)): base.sha(Path(__file__)),
        str(args.out / "response_targets.npz"): base.sha(
            args.out / "response_targets.npz"
        ),
        str(ROOT / "models/retuned_shift.npz"): base.sha(
            ROOT / "models/retuned_shift.npz"
        ),
    }
    for p in sorted(
        [
            *(args.out / "population").glob("*.npz"),
            *(args.out / "labels").glob("*.npz"),
            *(args.out / "source_metadata").glob("*.json"),
        ]
    ):
        manifest[str(p)] = base.sha(p)
    write(
        args.out / "input_manifest.json",
        {
            "files_sha256": manifest,
            "readout_viper_revision": panel.read_json(CONFIG)["snapshot"]["revision"],
            "MIL_viper_root": panel.read_json(gap.FREEZE)["checkpoint"],
        },
    )
    records = []
    for spec in ARMS:
        name, basis, donors, targets, retrain = spec
        data = arm_data(current, arrays, spec)
        model, history = train(data, name) if retrain else (immutable, [])
        folder = args.out / "arms" / name
        folder.mkdir(parents=True)
        if retrain:
            torch.save(
                {
                    "state_dict": {
                        k: v.detach().cpu() for k, v in model.state_dict().items()
                    },
                    "spec": spec,
                    "epoch": 16,
                },
                folder / "model.pt",
            )
        else:
            shutil.copyfile(
                gap.pinned.ORIGINAL / "runs/aligned_legacy/123460/16/model.pt",
                folder / "model.pt",
            )
        predictions, stats = predict(model, data)
        for s in SPLITS:
            readout.save(folder / (s + ".npz"), **predictions[s])
        with torch.no_grad():
            loss = {
                s: numeric_terms(learning.terms(model, data, s, {}))
                for s in ("fit", "tune")
            }
        restore_prefix = "rebuilt" if basis == "rebuilt" else "restored"
        changes = [] if donors == "current" else ["FIT_donor_response_population"]
        if retrain and targets == "restored":
            changes += ["FIT_supervision_response_population"]
        if retrain and donors == "restored":
            changes += ["train_time_donor_response_population"]
        if basis == "rebuilt":
            changes += ["FIT_response_SVD_basis_and_decoder"]
        row = {
            "arm": name,
            "spec": list(spec),
            "changed_components": changes,
            "retrained": retrain,
            "seed": SEED,
            "selected_epoch": 16,
            "checkpoint_policy": "fixed original TUNE-selected epoch16; no new duration search",
            "tune_PD": float(
                panel.pearson_delta(predictions["tune"]["gene_delta"], truth["tune"])
            ),
            "fit_PD": float(
                panel.pearson_delta(predictions["fit"]["gene_delta"], truth["fit"])
            ),
            "coefficient_row_correlation": {
                s: float(
                    panel.pearson_rows(
                        predictions[s]["coefficients"], data["targets"][s].cpu().numpy()
                    ).mean()
                )
                for s in ("fit", "tune")
            },
            "restored_population_coefficient_row_correlation": {
                s: float(
                    panel.pearson_rows(
                        predictions[s]["coefficients"], arrays[restore_prefix + "_" + s]
                    ).mean()
                )
                for s in ("fit", "tune")
            },
            "teacher_alignment_fit": float(
                F.cosine_similarity(
                    torch.tensor(predictions["fit"]["student_query"], device="cuda"),
                    data["keys"],
                    dim=1,
                ).mean()
            ),
            "teacher_alignment_tune": None,
            "unavailable_diagnostics": {
                "teacher_alignment_tune": "Frozen source contains FIT teacher keys only; TUNE identity loss and total loss are consequently unavailable"
            },
            "loss_terms": loss,
            "history": history,
            "collapse": frozen.collapse_statistics(model, data),
            "retrieval": stats,
            "checkpoint_sha256": base.sha(folder / "model.pt"),
            "hold_prediction_sha256": base.sha(folder / "hold.npz"),
            "source_commit": os.environ["GITHUB_SHA"],
            "github_run_id": os.environ["GITHUB_RUN_ID"],
            "input_artifact_hashes": manifest,
            "response_targets_sha256": base.sha(args.out / "response_targets.npz"),
            "population_contract": "historical_treated_current_controls_v1",
            "frozen_components": [
                "Family64",
                "PPI112",
                "teacher_keys",
                "ctrl19",
                "control_cluster_predictor",
                "matched_control_means",
                "gene_shift_ridge_alpha10000",
                "scorer",
                "loss_weights",
                "epoch16",
            ],
            "FIT_prediction_scope": "self donor excluded; identities supervised, not out-of-fold",
            "legality": {
                "FIT_used_for_fitting": name != "CURRENT",
                "TUNE_used_for_selection_only": True,
                "FIT_plus_TUNE_refit": False,
                "HOLD_response_truth_access_before_freeze": False,
                "baseline_replay_is_prior_exception": True,
                "archived_learned_inputs_used": False,
                "TUNE_HOLD_control_deployment_route_identical": True,
            },
        }
        records.append(row)
        write(folder / "tune_result.json", row)
        print(
            "POPULATION_TUNE",
            json.dumps(
                {k: row[k] for k in ("arm", "tune_PD", "coefficient_row_correlation")}
            ),
            flush=True,
        )
    ranking = sorted(records, key=lambda r: r["tune_PD"], reverse=True)
    write(
        args.out / "tune_freeze.json",
        {
            "selected_arm": ranking[0]["arm"],
            "ranking": [r["arm"] for r in ranking],
            "selection_metric": "TUNE PearsonDelta",
            "all_predictions_frozen": True,
            "HOLD_truth_opened_for_new_arms": False,
            "hold_prediction_sha256": {
                r["arm"]: r["hold_prediction_sha256"] for r in records
            },
        },
    )
    # Only now may HOLD response arrays enter the fitting/evaluation worker.
    z = readout.load(args.out / "labels/hold.npz")
    np.testing.assert_array_equal(z["perts"], current["perts"]["hold"])
    for r in records:
        p = readout.load(args.out / "arms" / r["arm"] / "hold.npz")
        score = float(panel.pearson_delta(p["gene_delta"], z["gene_delta"]))
        original_score = float(
            panel.pearson_delta(p["gene_delta"], z["current_gene_delta"])
        )
        r.update(
            step02_hold_PD=score,
            step03_hold_PD=score,
            step03_mode="no added calibration",
            query_only_hold_PD=float(
                panel.pearson_delta(p["gene_delta_q_only"], z["gene_delta"])
            ),
            original_current_truth_hold_PD=original_score,
            delta_hold_vs_adopted_baseline=score - BASELINE,
            recovered_fraction_remaining=(score - BASELINE) / (TARGET - BASELINE),
            delta_hold_vs_original_0574751=original_score - gap.CURRENT,
            selected_by_TUNE=r["arm"] == ranking[0]["arm"],
        )
        if r["arm"] == "CURRENT":
            assert abs(score - BASELINE) < 1e-12
        print(
            "POPULATION_HOLD",
            json.dumps(
                {
                    k: r[k]
                    for k in (
                        "arm",
                        "tune_PD",
                        "step02_hold_PD",
                        "delta_hold_vs_adopted_baseline",
                        "selected_by_TUNE",
                    )
                }
            ),
            flush=True,
        )
    write(args.out / "results.json", records)
    by = {r["arm"]: r for r in records}
    write(
        args.out / "interactions.json",
        {
            metric: by["donors_targets_restored"][metric]
            - by["targets_restored"][metric]
            - by["donors_restored_retrained"][metric]
            + by["CURRENT"][metric]
            for metric in ("tune_PD", "step03_hold_PD")
        },
    )
    table = [
        "| Arm | Retrained | TUNE PD | Step02 HOLD | Step03 HOLD | Gain vs 0.585197 | Remaining gap recovered | Original-truth HOLD |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in records:
        table.append(
            f"| {r['arm']} | {r['retrained']} | {r['tune_PD']:.9f} | {r['step02_hold_PD']:.9f} | {r['step03_hold_PD']:.9f} | {r['delta_hold_vs_adopted_baseline']:+.9f} | {100 * r['recovered_fraction_remaining']:.2f}% | {r['original_current_truth_hold_PD']:.9f} |"
        )
    (args.out / "results.md").write_text("\n".join(table) + "\n")


def verify(args):
    readout.guard()
    _, current, _ = load_current(args)
    arrays = readout.load(args.out / "response_targets.npz")
    assert (
        base.sha(args.out / "response_targets.npz")
        == panel.read_json(args.out / "response_build.json")["target_file_sha256"]
    )
    records = panel.read_json(args.out / "results.json")
    errors = {}
    for r in records:
        data = arm_data(current, arrays, r["spec"])
        folder = args.out / "arms" / r["arm"]
        assert base.sha(folder / "model.pt") == r["checkpoint_sha256"]
        assert base.sha(folder / "hold.npz") == r["hold_prediction_sha256"]
        model = gap.pinned.initialize("baseline", SEED, data["device"])
        model.load_state_dict(
            torch.load(folder / "model.pt", map_location="cuda", weights_only=False)[
                "state_dict"
            ],
            strict=True,
        )
        model.eval()
        pred, _ = predict(model, data)
        for s in SPLITS:
            saved = readout.load(folder / (s + ".npz"))
            for k in (
                "coefficients",
                "coefficients_q_only",
                "student_query",
                "identity_z",
                "gene_delta",
                "gene_delta_q_only",
            ):
                e = float(abs(pred[s][k] - saved[k]).max())
                errors[f"{r['arm']}/{s}/{k}"] = e
                np.testing.assert_array_equal(pred[s][k], saved[k])
    write(
        args.out / "runner_verification.json",
        {
            "verified": True,
            "max_absolute_error": max(errors.values()),
            "errors": errors,
            "original_baseline_replay": "all three seeds; max error0",
            "source_commit": os.environ["GITHUB_SHA"],
            "github_run_id": os.environ["GITHUB_RUN_ID"],
        },
    )
    print("POPULATION_VERIFIED", max(errors.values()), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("prepare", "run", "verify"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.phase == "prepare":
        prepare(args.out)
    elif args.phase == "run":
        run(args)
    else:
        verify(args)


if __name__ == "__main__":
    main()
