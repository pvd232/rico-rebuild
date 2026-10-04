"""Bounded three-seed confirmation, conditional identity ablation, and freeze.

Only student initialization and minibatch order vary. Teacher, input features,
response coordinates, graph construction, shift model, epochs and scorer stay
fixed. No HOLD truth is accessed until the final TUNE selection is written.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rico.domain.archive import direct_mil as domain_module
from rico.domain.archive.direct_mil import DirectMILStudent
from rico.eval import metrics as metrics_module
from rico.eval.metrics import pearson_delta, pearson_rows
from rico.experiments.archive import clean_mil_behavior_distill as shift_module
from rico.experiments.archive import direct_mil_1500_clean_recovery as base
from rico.experiments.archive import direct_mil_graph_probe as graph_module
from rico.experiments.archive.clean_mil_behavior_distill import _ridge_predict
from rico.experiments.archive.direct_mil_graph_probe import (
    GraphStudent,
    build_query_graph,
)

SPLITS = ("fit", "tune", "hold")
SEEDS = (123460, 123461, 123462)
BASE_ARMS = ("baseline", "graph", "graph_text")
EPOCHS = 8
SOURCE = base.EXP / "direct_mil_1500_clean_recovery"
CACHE = base.EXP / "targeted_architecture_audit/36146908076-1"
ORIGINAL = base.EXP / "new_l4_verification/36152587044-2"
TEXT = base.EXP / "genept_text_probe/36149256095-1/text_preprocessing.npz"


def config_name(arm, identity_weight=1.0):
    return arm if identity_weight == 1.0 else f"{arm}_identity_{identity_weight:g}"


def initialize(arm, seed, device):
    """Match original 176-input initialization without changing base.SEED."""
    if arm == "baseline":
        base.seed_all(seed + 23)
        return DirectMILStudent(176).to(device)
    model = GraphStudent(device)
    base.seed_all(seed + 23)
    original = DirectMILStudent(176).to(device)
    state = original.state_dict()
    weight = state["body.0.weight"]
    state["body.0.weight"] = torch.cat(
        (weight, torch.zeros((len(weight), 64), device=device)), 1
    )
    model.student.load_state_dict(state, strict=True)
    return model


def identity(model, arm, data, split, idx):
    if arm == "baseline":
        return model(data["x"][split][idx])
    return model(
        data["x"][split], data["graph"][split], idx, use_text=arm == "graph_text"
    )


@torch.no_grad()
def predict(model, arm, data, split):
    model.eval()
    idx = torch.arange(len(data["x"][split]), device=data["device"])
    query = F.normalize(identity(model, arm, data, split, idx), dim=1)
    logits = query @ data["keys"].T / 0.20 + 4.0 * (
        data["family"][split] @ data["family"]["fit"].T
    )
    coeff = (F.softmax(logits, 1) @ data["memory"]).cpu().numpy().astype(np.float32)
    gene = np.asarray(coeff @ data["decoder"].T + data["shifts"][split], np.float32)
    if not np.isfinite(gene).all():
        raise RuntimeError("Nonfinite gene predictions")
    return {"coefficients": coeff, "gene_delta": gene, "perts": data["perts"][split]}


def prepare(args, output):
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("This panel requires the authorized L4 CUDA runner")
    base.seed_all(SEEDS[0])
    frozen = json.loads(args.freeze.read_text())
    diagnostics = json.loads((args.cache / "loader_diagnostics.json").read_text())
    paths = [
        args.freeze,
        args.reference,
        Path(__file__),
        args.ppi,
        args.catalog,
        args.text_cache,
    ]
    paths.extend(
        Path(m.__file__)
        for m in (base, graph_module, shift_module, domain_module, metrics_module)
    )
    paths.extend(
        args.stack / p
        for p in ("family64.npz", "response_target_bundle.npz", "ctrl19_holdout.npz")
    )
    paths.extend(
        args.cache / p
        for p in (
            "features.npz",
            "teacher_keys.npy",
            "baseline.pt",
            "loader_diagnostics.json",
        )
    )
    paths.extend(args.original / "graph" / f"{a}.pt" for a in ("graph", "graph_text"))
    paths.extend(
        args.original / "graph" / f"{a}_tune.npz" for a in ("graph", "graph_text")
    )
    scoring = base.BASE_ROOT / "global_control_scoring_truth.npz"
    paths.append(scoring)
    hashes = {str(p): base.sha(p) for p in paths}
    for name, key in (
        ("family64.npz", "family64_sha256"),
        ("response_target_bundle.npz", "response_bundle_sha256"),
        ("ctrl19_holdout.npz", "ctrl19_sha256"),
    ):
        if hashes[str(args.stack / name)] != frozen["stack"][key]:
            raise RuntimeError(f"Frozen stack hash mismatch: {name}")
    with np.load(args.cache / "features.npz", allow_pickle=False) as z:
        feat = {s: np.asarray(z[f"input_{s}"], np.float32) for s in SPLITS}
        perts = {s: z[f"perts_{s}"].astype(str) for s in SPLITS}
    with np.load(args.stack / "response_target_bundle.npz", allow_pickle=False) as z:
        coeff = np.asarray(z["coefficient_targets_fit"], np.float32)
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
    # NPZ access is lazy: the HOLD array is deliberately not opened here.
    with np.load(scoring, allow_pickle=False) as z:
        truth_tune = np.asarray(z["global_delta_tune"], np.float32)
        np.testing.assert_array_equal(z["perts_tune"].astype(str), perts["tune"])
    graph, graph_audit = build_query_graph(
        feat,
        perts,
        coeff,
        args.stack / "family64.npz",
        args.ppi,
        args.catalog,
        args.text_cache,
        output,
        device,
    )
    x = {s: torch.as_tensor(feat[s], device=device) for s in SPLITS}
    family = {s: F.normalize(x[s][:, :64], dim=1) for s in SPLITS}
    keys = F.normalize(
        torch.as_tensor(
            np.load(args.cache / "teacher_keys.npy", allow_pickle=False), device=device
        ),
        dim=1,
    )
    return {
        "device": device,
        "x": x,
        "family": family,
        "keys": keys,
        "memory": torch.as_tensor(coeff, device=device),
        "decoder": decoder,
        "shifts": shifts,
        "perts": perts,
        "graph": graph,
        "truth_tune": truth_tune,
        "scoring": scoring,
        "hashes": hashes,
        "graph_audit": graph_audit,
        "shift_penalty": penalty,
    }


def save_predictions(
    model, arm, seed, weight, data, out, checkpoint, history=None, cached=False
):
    name = config_name(arm, weight)
    folder = out / "runs" / name / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / "model.pt"
    if checkpoint is not None:
        shutil.copyfile(checkpoint, dest)
    else:
        torch.save(
            {
                "state_dict": {
                    k: v.detach().cpu() for k, v in model.state_dict().items()
                },
                "arm": arm,
                "seed": seed,
                "identity_weight": weight,
                "epochs": EPOCHS,
                "history": history,
            },
            dest,
        )
    scores = {}
    for split in ("tune", "hold"):
        prediction = predict(model, arm, data, split)
        np.savez_compressed(folder / f"{split}.npz", **prediction)
        if split == "tune":
            scores["tune_PearsonDelta"] = float(
                pearson_delta(prediction["gene_delta"], data["truth_tune"])
            )
    row = {
        "arm": arm,
        "configuration": name,
        "seed": seed,
        "identity_weight": weight,
        "checkpoint": str(dest),
        "checkpoint_sha256": base.sha(dest),
        "reused_checkpoint": cached,
        **scores,
        "final_training": history[-1] if history else None,
    }
    base.write_json(folder / "result.json", row)
    print("PANEL_TUNE", json.dumps(row), flush=True)
    return row


def original_controls(args, data):
    reference = json.loads(args.reference.read_text())["graph"]["results"]
    results = {}
    for arm in BASE_ARMS:
        checkpoint = (
            args.cache / "baseline.pt"
            if arm == "baseline"
            else args.original / "graph" / f"{arm}.pt"
        )
        model = initialize(arm, SEEDS[0], data["device"])
        model.load_state_dict(
            torch.load(checkpoint, map_location=data["device"], weights_only=False)[
                "state_dict"
            ],
            strict=True,
        )
        pred = predict(model, arm, data, "tune")
        score = float(pearson_delta(pred["gene_delta"], data["truth_tune"]))
        error = abs(score - reference[arm]["tune_PearsonDelta"])
        if error > 1e-7:
            raise RuntimeError(
                f"Original TUNE score replay failed: {arm} error={error}"
            )
        parity = {"tune_score_absolute_error": error}
        if arm != "baseline":
            with np.load(
                args.original / "graph" / f"{arm}_tune.npz", allow_pickle=False
            ) as z:
                np.testing.assert_array_equal(
                    z["perts"].astype(str), data["perts"]["tune"]
                )
                array_error = float(
                    np.max(np.abs(pred["gene_delta"] - z["gene_delta"]))
                )
                if array_error > 1e-6:
                    raise RuntimeError(
                        f"Original graph TUNE prediction replay failed: {arm} {array_error}"
                    )
                parity["tune_prediction_max_absolute_error"] = array_error
        row = save_predictions(
            model, arm, SEEDS[0], 1.0, data, args.out, checkpoint, cached=True
        )
        row["reference_parity"] = parity
        results[arm] = {str(SEEDS[0]): row}
        del model
    return results


def train(arm, seed, weight, data, out):
    model = initialize(arm, seed, data["device"])
    opt = torch.optim.AdamW(
        model.parameters(), lr=base.LR, weight_decay=base.WD, fused=True
    )
    generator = torch.Generator(device=data["device"]).manual_seed(seed + 29)
    history = []
    graph_task_gradient_seen = False
    started = time.monotonic()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = torch.randperm(
            len(data["x"]["fit"]), generator=generator, device=data["device"]
        )
        losses = []
        for start in range(0, len(order), base.BATCH):
            idx = order[start : start + base.BATCH]
            ident = identity(model, arm, data, "fit", idx)
            logits = base.logits(
                ident,
                data["keys"],
                data["x"]["fit"][idx, :64],
                data["x"]["fit"][:, :64],
                temperature=0.06,
                family_weight=0.0,
                self_idx=idx,
            )
            prediction = base.readout(logits, data["memory"])
            mse = F.mse_loss(prediction, data["memory"][idx])
            corr = 1 - base.rowcorr_t(prediction, data["memory"][idx]).mean()
            cos = F.cosine_similarity(ident, data["keys"][idx], dim=1).mean()
            loss = mse + 0.20 * corr
            # Preserve the original arithmetic when lambda=1; other lambdas
            # change only the explicit identity penalty.
            if arm == "baseline":
                loss = loss + (1 - cos)
            else:
                loss = loss + 1 - cos if weight == 1.0 else loss + weight * (1 - cos)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss: {arm} seed={seed} weight={weight}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if arm != "baseline" and not graph_task_gradient_seen:
                graph_task_gradient_seen = bool(
                    torch.count_nonzero(model.msg.weight.grad).item()
                )
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), base.GRAD_CLIP, error_if_nonfinite=True
            )
            opt.step()
            losses.append(float(loss.detach().cpu()))
        row = {"epoch": epoch, "loss": float(np.mean(losses))}
        if arm != "baseline":
            row.update(
                alpha=float(torch.sigmoid(model.alpha_logit).detach().cpu()),
                message_update_norm=float(
                    (model.msg.weight - torch.eye(64, device=data["device"]))
                    .norm()
                    .detach()
                    .cpu()
                ),
                text_weight_norm=float(
                    model.text_projection.weight.norm().detach().cpu()
                ),
                graph_task_gradient_seen=graph_task_gradient_seen,
            )
        history.append(row)
    if arm != "baseline" and not graph_task_gradient_seen:
        raise RuntimeError("Graph message parameters received no task gradient")
    if arm == "graph_text" and history[-1]["text_weight_norm"] <= 0:
        raise RuntimeError("Text projection did not learn")
    history[-1]["training_seconds"] = time.monotonic() - started
    result = save_predictions(
        model, arm, seed, weight, data, out, None, history=history
    )
    del model, opt
    return result


def aggregate(results, metric):
    output = {}
    for name, rows in results.items():
        values = np.asarray([rows[str(seed)][metric] for seed in SEEDS], np.float64)
        baseline = np.asarray(
            [results["baseline"][str(seed)][metric] for seed in SEEDS], np.float64
        )
        delta = values - baseline
        output[name] = {
            "mean": float(values.mean()),
            "sample_sd": float(values.std(ddof=1)),
            "min": float(values.min()),
            "max": float(values.max()),
            "paired_delta_vs_baseline": float(delta.mean()),
            "paired_delta_sample_sd": float(delta.std(ddof=1)),
            "paired_seed_wins": int((delta > 0).sum()),
            "n_seeds": len(SEEDS),
        }
    return output


def paired_uncertainty(candidate, baseline):
    """Crossed resampling: preserve model and perturbation pairing in each draw."""
    diff = np.asarray(candidate, np.float64) - np.asarray(baseline, np.float64)
    valid = np.isfinite(diff).all(0)
    diff = diff[:, valid]
    if not diff.size:
        raise RuntimeError("No finite paired perturbations")
    rng = np.random.default_rng(SEEDS[0])
    count = 2000
    seed_index = rng.integers(len(SEEDS), size=(count, len(SEEDS)))
    pert_index = rng.integers(diff.shape[1], size=(count, diff.shape[1]))
    crossed = diff[seed_index[:, :, None], pert_index[:, None, :]].mean((1, 2))
    perturbation = diff.mean(0)[pert_index].mean(1)
    seed_only = diff.mean(1)[seed_index].mean(1)
    return {
        "mean_paired_delta": float(diff.mean()),
        "ci95_crossed_seed_and_perturbation": np.quantile(
            crossed, [0.025, 0.975]
        ).tolist(),
        "ci95_perturbations_given_three_seeds": np.quantile(
            perturbation, [0.025, 0.975]
        ).tolist(),
        "ci95_seeds_given_fixed_perturbations": np.quantile(
            seed_only, [0.025, 0.975]
        ).tolist(),
        "n_seeds": len(SEEDS),
        "n_perturbations": int(diff.shape[1]),
        "excluded_perturbations": int((~valid).sum()),
        "bootstrap_draws": count,
        "caveat": "Only three student seeds; teacher and split fixed. These intervals are descriptive, omit model-selection uncertainty, and do not make repeatedly observed HOLD an independent test.",
    }


def verify(args):
    selected = json.loads((args.out / "selected.json").read_text())
    manifest = json.loads((args.out / "manifest.json").read_text())
    for path, expected in manifest["files_sha256"].items():
        if base.sha(Path(path)) != expected:
            raise RuntimeError("Input or script changed since selection: " + path)
    checkpoint = args.out / selected["checkpoint"]
    if base.sha(checkpoint) != selected["checkpoint_sha256"]:
        raise RuntimeError("Selected checkpoint changed")
    data = prepare(args, args.out / "verification_graph")
    model = initialize(selected["arm"], selected["seed"], data["device"])
    model.load_state_dict(
        torch.load(checkpoint, map_location=data["device"], weights_only=False)[
            "state_dict"
        ],
        strict=True,
    )
    errors = {}
    for split in ("tune", "hold"):
        actual = predict(model, selected["arm"], data, split)
        with np.load(args.out / f"selected_{split}.npz", allow_pickle=False) as saved:
            np.testing.assert_array_equal(actual["perts"], saved["perts"].astype(str))
            for field in ("coefficients", "gene_delta"):
                error = float(np.max(np.abs(actual[field] - saved[field])))
                errors[f"{split}_{field}"] = error
                if error > 1e-6:
                    raise RuntimeError(
                        f"Fresh-process selected prediction replay failed: {split}/{field} {error}"
                    )
    receipt = {
        "verified": True,
        "prediction_tolerance": 1e-6,
        "max_absolute_errors": errors,
        "selected_checkpoint_sha256": selected["checkpoint_sha256"],
        "host": platform.node(),
        "github_sha": os.environ.get("GITHUB_SHA"),
        "run_id": os.environ.get("GITHUB_RUN_ID"),
    }
    base.write_json(args.out / "runner_verification.json", receipt)
    print("PANEL_SELECTED_VERIFIED", json.dumps(receipt), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--original", type=Path, default=ORIGINAL)
    parser.add_argument("--text-cache", type=Path, default=TEXT)
    parser.add_argument("--stack", type=Path, default=SOURCE / "stack")
    parser.add_argument("--ppi", type=Path, default=SOURCE / "sources/ppi_spectral.npz")
    parser.add_argument(
        "--catalog",
        type=Path,
        default=base.PROD / "inputs/regenerated/gene_catalog.json",
    )
    parser.add_argument(
        "--freeze",
        type=Path,
        default=Path("configs/frozen_direct_mil_1500_clean_2026-09-25.json"),
    )
    parser.add_argument(
        "--reference",
        type=Path,
        default=Path("archive/reports/direct_mil_press_graph_reference.json"),
    )
    args = parser.parse_args()
    if args.verify:
        verify(args)
        return
    args.out.mkdir(parents=True, exist_ok=False)
    # Commit the decision rule before data loading or model fitting.
    policy = {
        "seeds": list(SEEDS),
        "new_seeds": list(SEEDS[1:]),
        "canonical_freeze_seed": SEEDS[0],
        "epochs": EPOCHS,
        "stage1": list(BASE_ARMS),
        "graph_gate": "Graph variant with greatest mean TUNE must exceed baseline mean TUNE and beat matched baseline in at least 2/3 seeds; otherwise retain baseline and skip ablation.",
        "stage2": "If gate passes, train selected graph variant at identity weights 0.1 and 0.0 on all three seeds from fresh initialization; reuse lambda=1 controls.",
        "final_selection": "Greatest mean TUNE across baseline, both confirmed graph lambda=1 arms and selected graph lambda=0.1/0 arms; tie goes to earlier baseline/lambda=1 arm. If graph gate fails baseline is mandatory.",
        "budget": {"stage1_new_fits": 6, "stage2_max_new_fits": 6, "max_new_fits": 12},
        "hold_truth_opened": False,
        "student_training_temperature": 0.06,
        "student_training_family_weight": 0.0,
        "inference_temperature": 0.20,
        "inference_family_weight": 4.0,
        "loss": "coefficient_MSE + 0.2*(1-coefficient_corr) + identity_weight*(1-cos_identity)",
        "teacher_memory_decoder_shift_and_input_features_fixed": True,
        "no_checkpoint_selection": "Always epoch 8; choose configuration on mean TUNE, never choose seed on TUNE or HOLD.",
    }
    base.write_json(args.out / "predeclared_policy.json", policy)
    data = prepare(args, args.out / "graph_assets")
    manifest = {
        "files_sha256": data["hashes"],
        "github_sha": os.environ.get("GITHUB_SHA"),
        "run_id": os.environ.get("GITHUB_RUN_ID"),
        "host": platform.node(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(data["device"]),
        "shift_penalty": data["shift_penalty"],
        "graph_diagnostics": data["graph_audit"],
        "policy_sha256": base.sha(args.out / "predeclared_policy.json"),
    }
    base.write_json(args.out / "manifest.json", manifest)
    results = original_controls(args, data)
    for seed in SEEDS[1:]:
        for arm in BASE_ARMS:
            results[arm][str(seed)] = train(arm, seed, 1.0, data, args.out)
    stage1 = aggregate(results, "tune_PearsonDelta")
    winner = max(("graph", "graph_text"), key=lambda arm: stage1[arm]["mean"])
    passed = (
        stage1[winner]["paired_delta_vs_baseline"] > 0
        and stage1[winner]["paired_seed_wins"] >= 2
    )
    gate = {
        "passed": passed,
        "selected_graph_variant": winner,
        "tune": stage1,
        "hold_truth_opened": False,
    }
    base.write_json(args.out / "stage1_gate.json", gate)
    print("PANEL_GRAPH_GATE", json.dumps(gate), flush=True)
    if passed:
        for weight in (0.1, 0.0):
            name = config_name(winner, weight)
            results[name] = {
                str(seed): train(winner, seed, weight, data, args.out) for seed in SEEDS
            }
    aggregate_tune = aggregate(results, "tune_PearsonDelta")
    ranking = sorted(
        aggregate_tune, key=lambda name: aggregate_tune[name]["mean"], reverse=True
    )
    chosen = ranking[0] if passed else "baseline"
    freeze = {
        "selected": chosen,
        "ranking": ranking,
        "graph_gate": gate,
        "tune": aggregate_tune,
        "results": results,
        "hold_truth_opened": False,
        "canonical_seed": SEEDS[0],
    }
    base.write_json(args.out / "tune_freeze.json", freeze)
    row = results[chosen][str(SEEDS[0])]
    shutil.copyfile(row["checkpoint"], args.out / "selected.pt")
    folder = Path(row["checkpoint"]).parent
    for split in ("tune", "hold"):
        shutil.copyfile(folder / f"{split}.npz", args.out / f"selected_{split}.npz")
    selected = {
        "configuration": chosen,
        "arm": row["arm"],
        "identity_weight": row["identity_weight"],
        "seed": SEEDS[0],
        "epochs": EPOCHS,
        "checkpoint": "selected.pt",
        "checkpoint_absolute": str(args.out / "selected.pt"),
        "checkpoint_sha256": base.sha(args.out / "selected.pt"),
        "source_checkpoint": str(Path(row["checkpoint"]).relative_to(args.out)),
        "mean_tune_PearsonDelta": aggregate_tune[chosen]["mean"],
        "canonical_seed_tune_PearsonDelta": row["tune_PearsonDelta"],
        "selection_rule": "Mean TUNE across three seeds, subject to predeclared graph gate; fixed canonical seed.",
        "tune_freeze_sha256": base.sha(args.out / "tune_freeze.json"),
        "manifest_sha256": base.sha(args.out / "manifest.json"),
        "hold_truth_opened": False,
        "inference": {
            "temperature": 0.20,
            "family_weight": 4.0,
            "all_fit_donors": True,
        },
    }
    base.write_json(args.out / "selected.json", selected)
    print("PANEL_TUNE_FREEZE", json.dumps(selected), flush=True)

    with np.load(data["scoring"], allow_pickle=False) as z:
        truth_hold = np.asarray(z["global_delta_hold"], np.float32)
        np.testing.assert_array_equal(
            z["perts_hold"].astype(str), data["perts"]["hold"]
        )
    row_scores = {}
    for name, seed_rows in results.items():
        values = []
        for seed in SEEDS:
            row = seed_rows[str(seed)]
            folder = Path(row["checkpoint"]).parent
            with np.load(folder / "hold.npz", allow_pickle=False) as z:
                pred = np.asarray(z["gene_delta"], np.float32)
                np.testing.assert_array_equal(
                    z["perts"].astype(str), data["perts"]["hold"]
                )
            row["hold_PearsonDelta"] = float(pearson_delta(pred, truth_hold))
            values.append(pearson_rows(pred, truth_hold))
            base.write_json(folder / "result.json", row)
        row_scores[name] = np.stack(values)
    aggregate_hold = aggregate(results, "hold_PearsonDelta")
    uncertainty = {
        name: paired_uncertainty(values, row_scores["baseline"])
        for name, values in row_scores.items()
    }
    if "graph_text" in row_scores:
        uncertainty["graph_text_vs_graph"] = paired_uncertainty(
            row_scores["graph_text"], row_scores["graph"]
        )
    for weight in (0.1, 0.0):
        name = config_name(winner, weight)
        if name in row_scores:
            uncertainty[name + "_vs_identity_1"] = paired_uncertainty(
                row_scores[name], row_scores[winner]
            )
    np.savez_compressed(
        args.out / "hold_row_scores.npz",
        perts=data["perts"]["hold"],
        seeds=np.array(SEEDS),
        **row_scores,
    )
    summary = {
        "selected_before_hold": chosen,
        "canonical_seed": SEEDS[0],
        "graph_gate": gate,
        "new_fits": 12 if passed else 6,
        "results": results,
        "aggregate_tune": aggregate_tune,
        "aggregate_hold": aggregate_hold,
        "hold_paired_uncertainty": uncertainty,
        "selected_canonical_seed": results[chosen][str(SEEDS[0])],
        "selection_file_sha256": base.sha(args.out / "selected.json"),
        "scope": "Student-seed robustness only; teacher, split and all upstream transforms fixed. HOLD is a repeatedly observed development set; no independent-test claim.",
        "out": str(args.out),
    }
    base.write_json(args.out / "summary.json", summary)
    print(
        "PANEL_FINAL",
        json.dumps(
            {
                "selected": chosen,
                "new_fits": summary["new_fits"],
                "aggregate_tune": aggregate_tune,
                "aggregate_hold": aggregate_hold,
                "canonical_seed": summary["selected_canonical_seed"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
