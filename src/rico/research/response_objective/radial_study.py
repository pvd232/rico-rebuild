"""Run checkpoint interventions before gated donor-gradient and amplitude trials.

The original coefficient-study trainer remains unchanged. Reference trajectories
must exactly reproduce Stage 4 before this experiment can interpret interventions.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from rico.domain.asymmetric_calibrated import calibrated_weights
from rico.domain.asymmetric_hopfield import views
from rico.domain.hopfield.model import HopfieldEncoder, configure_reproducible_torch
from rico.research.architecture_sweep.io import publish, read, sha, write

from .objectives import LossWeights, loss_terms, row_correlation, weighted_loss
from .radial_geometry import (
    flatten_gradients,
    gradient_components,
    mixture_metrics,
    mse_components,
    routed_objective,
)
from .study import array_sha, choose_policy, forward_trace, load_data, observe, predict
from .teacher_geometry import entropy, teacher

SEEDS = (123457, 123458, 123459)
ANCHORS = (30, 60, 120)
EPOCHS = 180
KEY = "observed_effect_svd64"


def make_model(seed: int) -> tuple[HopfieldEncoder, torch.optim.Optimizer]:
    """Recreate the exact Stage 4 network and fused AdamW optimizer."""
    configure_reproducible_torch(seed, torch.device("cuda"), fast_cuda=False)
    model = HopfieldEncoder(192, 384, 128).cuda()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.0002, weight_decay=0.001, fused=True
    )
    return model, optimizer


def parameters_vector(model: HopfieldEncoder) -> Tensor:
    """Return a detached parameter vector in named-parameter traversal order."""
    return torch.cat([value.detach().flatten() for value in model.parameters()])


def routed_state(
    model: HopfieldEncoder,
    data: dict[str, Any],
    reference: Tensor,
    split: str,
    policy: dict[str, Any],
    weight: float,
    route: str,
    graph_path: Path | None = None,
) -> tuple[Tensor, dict[str, Any], Tensor, Tensor]:
    """Observe the ordinary loss ledger and the separately declared routed derivative."""
    if split != "fit" and route != "full":
        raise ValueError("Gradient interventions are FIT-only")
    weights = LossWeights(matched_gene_mse=weight)
    full, record, original_gradient, similarity, _ = observe(
        model, data, data["keys"][KEY], split, reference, policy, graph_path, weights
    )
    repeated, nodes = forward_trace(model, data, data["keys"][KEY], split)
    torch.testing.assert_close(repeated.detach(), similarity, rtol=0, atol=0)
    terms, boundaries, _ = loss_terms(repeated, reference, data, split, policy)
    prediction = boundaries["predicted_matched_delta"]
    parameters = tuple(model.parameters())
    target = data["matched_" + split]
    vectors = gradient_components(prediction, target, parameters)
    candidate = weighted_loss(terms, weights)
    applied, routing = routed_objective(
        candidate, terms["matched_gene_mse"], prediction, target, weight, route, vectors
    )
    if route in ("full", "kl_only"):
        applied = full
    gradient = flatten_gradients(
        torch.autograd.grad(applied, parameters, retain_graph=True)
    ).detach()
    expected = original_gradient
    if route == "no_radial":
        expected = expected - weight * vectors["radial"]
    elif route == "mse_norm_matched":
        expected = (
            expected + weight * (routing["MSE_gradient_scale"] - 1.0) * vectors["full"]
        )
    error = float((gradient - expected).norm())
    bound = float(original_gradient.norm()) + weight * sum(
        float(v.norm()) for v in vectors.values()
    )
    if error > 2e-5 * bound + 1e-7:
        raise ValueError("Routed derivative disagrees with its registered vector field")
    routing["gradient_accounting_error"] = error
    routing["component_parameter_norms"] = {
        name: float(value.norm()) for name, value in vectors.items()
    }
    routing["actual_parameter_gradient_norm"] = float(gradient.norm())
    routing["radial_angular_parameter_dot"] = float(
        vectors["radial"] @ vectors["angular"]
    )
    parts = mse_components(prediction, target)
    activations = {
        name: value
        for name, value in nodes.items()
        if not name.startswith("parameter.")
    }
    routing["activation_component_norms"] = {}
    for name in ("mean", "radial", "angular"):
        pulled = torch.autograd.grad(
            prediction,
            tuple(activations.values()),
            grad_outputs=parts[name],
            retain_graph=True,
            allow_unused=True,
        )
        routing["activation_component_norms"][name] = {
            key: None if value is None else float(value.norm())
            for key, value in zip(activations, pulled, strict=True)
        }
    record["routing"] = routing
    record["mixture"] = {
        name: float(value.float().mean())
        for name, value in mixture_metrics(
            boundaries["probability"], data["values"], target
        ).items()
    }
    return applied, record, gradient, similarity


@torch.no_grad()
def evaluate(
    model: HopfieldEncoder, data: dict[str, Any], split: str, policy: dict[str, Any]
) -> dict[str, Tensor]:
    """Evaluate fixed-policy and training-softmax donor choices, excluding FIT self rows."""
    query = model(views(data["family_" + split]))
    keys = model(views(data["family_fit"], data["keys"][KEY]))
    similarity = query @ keys.T
    if split == "fit":
        similarity.fill_diagonal_(-1e9)
    probability = (similarity / 0.041).log_softmax(1).exp()
    deployed = calibrated_weights(similarity, policy)
    result = mixture_metrics(deployed, data["values"], data["matched_" + split])
    result["global_PD"] = row_correlation(
        deployed @ data["values"] + data["shift_" + split], data["truth_" + split]
    )
    result["training_PD"] = mixture_metrics(
        probability, data["values"], data["matched_" + split]
    )["matched_PD"]
    result["probability"] = deployed
    return result


def snapshot(
    model: HopfieldEncoder, optimizer: torch.optim.Optimizer, epoch: int, path: Path
) -> None:
    """Persist the paired pre-update model and optimizer state with an atomic rename."""
    payload = {
        "state_dict": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
    }
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def train_arm(
    out: Path,
    data: dict[str, Any],
    refs: dict[str, Tensor],
    arm: str,
    seed: int,
    weight: float,
) -> dict[str, Any]:
    """Train one fixed 180-update trajectory and select solely on global TUNE PD."""
    folder = out / arm / str(seed)
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "trajectory").mkdir()
    model, optimizer = make_model(seed)
    initial = array_sha(parameters_vector(model).cpu().numpy())
    fixed = data["policies"][str(seed)]
    best: dict[str, Any] = {"tune_PD": -float("inf")}
    best_state = {}
    started = time.monotonic()
    with (folder / "epochs.jsonl").open("w") as stream:
        for epoch in range(EPOCHS + 1):
            optimizer.zero_grad(set_to_none=True)
            loss, fit_record, gradient, _ = routed_state(
                model,
                data,
                refs["fit"],
                "fit",
                fixed,
                weight,
                arm,
                folder / "fit_graph.json" if epoch == 0 else None,
            )
            tune_loss, tune_record, tune_gradient, similarity = routed_state(
                model,
                data,
                refs["tune"],
                "tune",
                fixed,
                weight,
                "full",
                folder / "tune_graph.json" if epoch == 0 else None,
            )
            if any(p.grad is not None for p in model.parameters()):
                raise ValueError("Observation accumulated an optimizer gradient")
            if epoch == 1 or (epoch > 0 and epoch % 10 == 0):
                policy = choose_policy(similarity, data, epoch)
                if policy["tune_PD"] > best["tune_PD"]:
                    best = policy
                    best_state = {
                        k: v.detach().cpu().clone()
                        for k, v in model.state_dict().items()
                    }
            record = {"epoch": epoch, "fit": fit_record, "tune": tune_record}
            record["FIT_applied_TUNE_full_gradient_cosine"] = float(
                gradient
                @ tune_gradient
                / (gradient.norm() * tune_gradient.norm()).clamp_min(1e-30)
            )
            del tune_loss, tune_gradient, similarity
            if epoch == 0 or epoch == 1 or epoch % 10 == 0:
                snapshot(
                    model, optimizer, epoch, folder / "trajectory" / f"{epoch:03d}.pt"
                )
            if epoch in (0, *ANCHORS, EPOCHS):
                for split in ("fit", "tune"):
                    metrics = evaluate(model, data, split, fixed)
                    np.savez_compressed(
                        folder / f"mixture_{split}_{epoch}.npz",
                        allow_pickle=False,
                        **{k: v.cpu().numpy() for k, v in metrics.items()},
                    )
            if epoch < EPOCHS:
                before = parameters_vector(model).clone()
                loss.backward()
                actual = torch.cat(
                    [p.grad.flatten() for p in model.parameters() if p.grad is not None]
                )
                torch.testing.assert_close(actual, gradient, rtol=1e-5, atol=1e-7)
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                if not bool(torch.isfinite(norm)) or not bool(torch.isfinite(loss)):
                    raise ValueError("Nonfinite optimizer update")
                optimizer.step()
                record["next_update"] = {
                    "raw_gradient_norm": float(norm),
                    "parameter_change_norm": float(
                        (parameters_vector(model) - before).norm()
                    ),
                }
            stream.write(json.dumps(record, allow_nan=False) + "\n")
            stream.flush()
            if epoch % 30 == 0:
                print(
                    "RADIAL_EPOCH",
                    arm,
                    seed,
                    epoch,
                    fit_record["total_loss"],
                    tune_record["metrics"]["deployment_global_PD"],
                    flush=True,
                )
            del loss, gradient
    checkpoint = {
        "state_dict": best_state,
        "policy": best,
        "seed": seed,
        "key_source": KEY,
        "route": arm,
        "MSE_weight": weight,
    }
    torch.save(checkpoint, folder / "checkpoint.pt")
    model.load_state_dict(best_state)
    np.savez_compressed(
        folder / "predictions.npz",
        allow_pickle=False,
        **{
            split: predict(model, data, data["keys"][KEY], split, best).cpu().numpy()
            for split in ("tune", "hold")
        },
    )
    row = {
        "arm": arm,
        "seed": seed,
        "policy": best,
        "seconds": time.monotonic() - started,
        "initial_parameters_sha256": initial,
        "checkpoint_sha256": sha(folder / "checkpoint.pt"),
        "predictions_sha256": sha(folder / "predictions.npz"),
        "epochs_sha256": sha(folder / "epochs.jsonl"),
    }
    write(folder / "complete.json", row)
    del model, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    return row


def fork_update(
    anchor: dict[str, Any],
    data: dict[str, Any],
    reference: Tensor,
    seed: int,
    weight: float,
    route: str,
    policy: dict[str, Any],
    lr_scale: float = 1.0,
) -> tuple[HopfieldEncoder, dict[str, Any]]:
    """Apply one FIT update from an isolated copy of the exact model and AdamW state."""
    model, optimizer = make_model(seed)
    model.load_state_dict(anchor["state_dict"])
    optimizer.load_state_dict(copy.deepcopy(anchor["optimizer"]))
    for group in optimizer.param_groups:
        group["lr"] *= lr_scale
    optimizer.zero_grad(set_to_none=True)
    before = parameters_vector(model).clone()
    loss, record, gradient, _ = routed_state(
        model, data, reference, "fit", policy, weight, route
    )
    loss.backward()
    actual = torch.cat(
        [p.grad.flatten() for p in model.parameters() if p.grad is not None]
    )
    torch.testing.assert_close(actual, gradient, rtol=1e-5, atol=1e-7)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    optimizer.step()
    record["actual_update_norm"] = float((parameters_vector(model) - before).norm())
    record["clip_input_norm"] = float(norm)
    record["lr_scale"] = lr_scale
    return model, record


def local_panel(
    out: Path, data: dict[str, Any], refs: dict[str, Tensor], weight: float
) -> dict[str, Any]:
    """Test radial removal against both gradient- and actual-update-norm controls."""
    folder = out / "forks"
    folder.mkdir()
    cuts = torch.quantile(
        data["truth_fit"].norm(dim=1), torch.tensor([0.25, 0.5, 0.75], device="cuda")
    )
    bins = {
        s: torch.bucketize(data["truth_" + s].norm(dim=1), cuts)
        for s in ("fit", "tune")
    }
    records = []
    for parent_arm in ("kl_only", "full"):
        for seed in SEEDS:
            policy = data["policies"][str(seed)]
            for epoch in ANCHORS:
                path = out / parent_arm / str(seed) / "trajectory" / f"{epoch:03d}.pt"
                anchor = torch.load(path, map_location="cpu", weights_only=True)
                original_hash = sha(path)
                baseline, _ = make_model(seed)
                baseline.load_state_dict(anchor["state_dict"])
                before = {
                    s: evaluate(baseline, data, s, policy) for s in ("fit", "tune")
                }
                variants = {}
                updates = {}
                for route in ("full", "no_radial", "mse_norm_matched"):
                    model, record = fork_update(
                        anchor, data, refs["fit"], seed, weight, route, policy
                    )
                    variants[route] = model
                    updates[route] = record
                full_norm = updates["full"]["actual_update_norm"]
                blocked_norm = updates["no_radial"]["actual_update_norm"]
                if full_norm <= 0:
                    raise ValueError("Full objective produced no optimizer update")
                matched, matched_record = fork_update(
                    anchor,
                    data,
                    refs["fit"],
                    seed,
                    weight,
                    "full",
                    policy,
                    blocked_norm / full_norm,
                )
                variants["update_norm_matched"] = matched
                updates["update_norm_matched"] = matched_record
                if abs(matched_record["actual_update_norm"] - blocked_norm) > max(
                    1e-6, blocked_norm * 1e-4
                ):
                    raise ValueError("Actual-update norm control did not match")
                for route, model in variants.items():
                    item = {
                        "parent": parent_arm,
                        "seed": seed,
                        "epoch": epoch,
                        "route": route,
                        "anchor_sha256": original_hash,
                        "update": updates[route],
                        "splits": {},
                    }
                    changes = {}
                    for split in ("fit", "tune"):
                        after = evaluate(model, data, split, policy)
                        delta = after["probability"] - before[split]["probability"]
                        top = delta.abs().topk(8, dim=1).indices
                        changes[split + "_donors"] = top.cpu().numpy()
                        changes[split + "_weight_change"] = (
                            delta.gather(1, top).cpu().numpy()
                        )
                        changes[split + "_weight_L1"] = delta.abs().sum(1).cpu().numpy()
                        scores = {}
                        for metric in after:
                            if metric in ("probability", "zero_radius"):
                                continue
                            difference = after[metric] - before[split][metric]
                            changes[split + "_" + metric] = difference.cpu().numpy()
                            scores[metric] = {
                                "all": float(difference.mean()),
                                "weak": float(difference[bins[split] == 0].mean()),
                                "strong": float(difference[bins[split] == 3].mean()),
                            }
                        item["splits"][split] = scores
                    name = f"{parent_arm}_{seed}_{epoch}_{route}"
                    np.savez_compressed(folder / (name + ".npz"), **changes)
                    torch.save(model.state_dict(), folder / (name + ".pt"))
                    item["checkpoint_sha256"] = sha(folder / (name + ".pt"))
                    records.append(item)
                    write(folder / "progress.json", records)
                if sha(path) != original_hash:
                    raise ValueError("Intervention changed its immutable anchor")
                del baseline, variants, updates, before, model, matched
                gc.collect()
                torch.cuda.empty_cache()
    contrasts = {}
    for control in ("full", "mse_norm_matched", "update_norm_matched"):
        by_seed = []
        for seed in SEEDS:
            paired = []
            for parent in ("kl_only", "full"):
                for epoch in ANCHORS:
                    subset = {
                        r["route"]: r
                        for r in records
                        if r["seed"] == seed
                        and r["parent"] == parent
                        and r["epoch"] == epoch
                    }
                    blocked = subset["no_radial"]["splits"]["tune"]["matched_PD"][
                        "strong"
                    ]
                    comparison = subset[control]["splits"]["tune"]["matched_PD"][
                        "strong"
                    ]
                    paired.append(blocked - comparison)
            by_seed.append(float(np.mean(paired)))
        contrasts[control] = {
            "by_seed": by_seed,
            "mean": float(np.mean(by_seed)),
            "positive_seeds": sum(x > 1e-7 for x in by_seed),
        }
    gate = all(
        v["mean"] > 1e-7 and v["positive_seeds"] >= 2 for v in contrasts.values()
    )
    result = {
        "forks": len(records),
        "records": records,
        "contrasts": contrasts,
        "gate_passed": gate,
        "gate_uses": "TUNE strongest FIT-defined global-response quartile; actual matched PD",
        "HOLD_used": False,
    }
    write(out / "local_gate.json", result)
    print("RADIAL_LOCAL_GATE", json.dumps(contrasts), "PASS", gate, flush=True)
    return result


def audit_validation(data: dict[str, Any], out: Path) -> None:
    """Check the author-native 82 names without reading or reallocating HOLD responses."""
    source = Path("provenance/response_objective/validation82/native_splits.json")
    expected = "6490a6658cbd407c28bf7a781904a21f5b3ebf5a41b7a44e0621ce4441e7224b"
    if sha(source) != expected:
        raise ValueError("Released TxPert split manifest changed")
    raw = read(source)["val"]
    names = [name.removesuffix("+ctrl") for name in raw]
    if len(names) != 82 or len(set(names)) != 82:
        raise ValueError("Validation membership is not 82 distinct perturbations")
    overlap = {
        s: sorted(set(names) & set(data["ids_" + s])) for s in ("fit", "tune", "hold")
    }
    missing = sorted(set(names) - set().union(*(set(v) for v in overlap.values())))
    status = (
        "blocked_HOLD_overlap" if overlap["hold"] else "ready_for_independent_refit"
    )
    if missing:
        status = "blocked_missing_identifiers"
    write(
        out / "validation82_audit.json",
        {
            "source_commit": "3e1d8ac5f55e10a7a6fe807ea16d49b26fc1f7e6",
            "source_path": "reports/paper_reproduction/native_reference/native_splits.json",
            "source_sha256": expected,
            "validation": names,
            "overlap": overlap,
            "counts": {s: len(v) for s, v in overlap.items()},
            "missing": missing,
            "selection_only": status,
            "expanded_fit": status,
            "original_HOLD_reassigned": False,
        },
    )
    shutil.copy2(source, out / "native_splits.json")
    print(
        "VALIDATION82_AUDIT",
        status,
        {s: len(v) for s, v in overlap.items()},
        flush=True,
    )


def run(parent: Path, out: Path) -> None:
    """Reproduce two controls, test local interventions, then execute the passing gate."""
    parent_spec = read(parent / "spec.json")
    verified = read(parent / "verified.json")
    if sha(parent / "summary.json") != verified["summary_sha256"]:
        raise ValueError("Stage 4 reference is not authenticated")
    data = load_data(parent)
    for features in data.get("query_family_by_arm", {}).values():
        torch.testing.assert_close(features, data["family_fit"], rtol=0, atol=0)
    data.pop("query_family_by_arm", None)
    if data.get("fold_donor_by_arm"):
        raise ValueError("This intervention requires the common fixed donor bank")
    out.mkdir(parents=True, exist_ok=False)
    for name in (
        "data.pt",
        "scoring_source.json",
        "teacher_contract.json",
        "loss_contract.json",
    ):
        shutil.copy2(parent / name, out / name)
    weight = float(parent_spec["weights_by_arm"]["kl_plus_mse_1p0"]["matched_gene_mse"])
    write(
        out / "spec.json",
        {
            "schema": "rico.radial-intervention.v1",
            "run_id": os.environ["GITHUB_RUN_ID"],
            "code_commit": os.environ["GITHUB_SHA"],
            "parent_run": "36203989308",
            "dataset_sha256": sha(out / "data.pt"),
            "epochs": EPOCHS,
            "seeds": list(SEEDS),
            "MSE_weight": weight,
            "anchors": list(ANCHORS),
            "key_source": KEY,
            "routing": "Projection of the gene-space MSE cotangent, not a new scalar loss",
            "gate": "no_radial TUNE strong matched-PD beats each of full, MSE-gradient-norm control and actual-update-norm control by mean >1e-7 and in >=2/3 seeds",
            "conditional_training_arms": ["no_radial", "mse_norm_matched"],
            "amplitude_branch": "requires demonstrated trajectory-level mechanism; separate next stage",
        },
    )
    audit_validation(data, out)
    from .objectives import donor_reference

    reference = donor_reference(data["coefficient_fit"], data["coefficient_fit"], True)
    refs, contract = teacher(data, "decoded_effect_pearson", entropy(reference))
    if contract != read(parent / "teacher_contract.json"):
        raise ValueError("Teacher definition changed")
    rows = []
    for arm, source_arm in (("kl_only", "kl_only"), ("full", "kl_plus_mse_1p0")):
        for seed in SEEDS:
            row = train_arm(
                out, data, refs, arm, seed, 0.0 if arm == "kl_only" else weight
            )
            old = torch.load(
                parent / source_arm / str(seed) / "checkpoint.pt",
                map_location="cpu",
                weights_only=True,
            )
            new = torch.load(
                out / arm / str(seed) / "checkpoint.pt",
                map_location="cpu",
                weights_only=True,
            )
            if old["policy"] != new["policy"] or any(
                not torch.equal(v, new["state_dict"][k])
                for k, v in old["state_dict"].items()
            ):
                raise ValueError(
                    "Reference trajectory failed exact parent checkpoint parity"
                )
            with (
                np.load(
                    parent / source_arm / str(seed) / "predictions.npz"
                ) as old_predictions,
                np.load(out / arm / str(seed) / "predictions.npz") as new_predictions,
            ):
                for split in ("tune", "hold"):
                    np.testing.assert_array_equal(
                        old_predictions[split], new_predictions[split]
                    )
            row["parent_predictions_exact"] = True
            row["parent_weights_policy_exact"] = True
            rows.append(row)
            write(out / "progress.json", rows)
    gate = local_panel(out, data, refs, weight)
    if gate["gate_passed"]:
        for arm in ("no_radial", "mse_norm_matched"):
            for seed in SEEDS:
                rows.append(train_arm(out, data, refs, arm, seed, weight))
                write(out / "progress.json", rows)
    write(out / "selection_frozen.json", {"rows": rows, "HOLD_labels_read": False})
    scoring = read(out / "scoring_source.json")
    if sha(scoring["scoring_path"]) != scoring["scoring_sha256"]:
        raise ValueError("HOLD scoring source changed")
    with np.load(scoring["scoring_path"], allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["perts_hold"], data["ids_hold"])
        truth = archive["global_delta_hold"].copy()
    from .ranking_reversal import correlation

    for row in rows:
        folder = out / row["arm"] / str(row["seed"])
        with np.load(folder / "predictions.npz") as predictions:
            row["hold_PD"] = float(correlation(predictions["hold"], truth).mean())
            row["tune_PD"] = float(
                correlation(
                    predictions["tune"], data["truth_tune"].cpu().numpy()
                ).mean()
            )
    aggregate = []
    for arm in dict.fromkeys(r["arm"] for r in rows):
        group = [r for r in rows if r["arm"] == arm]
        aggregate.append(
            {
                "arm": arm,
                "mean_tune_PD": float(np.mean([r["tune_PD"] for r in group])),
                "canonical_hold_PD": group[0]["hold_PD"],
                "mean_hold_PD": float(np.mean([r["hold_PD"] for r in group])),
                "selected_epochs": [r["policy"]["epoch"] for r in group],
            }
        )
    summary = {
        "fits": len(rows),
        "rows": rows,
        "aggregate": aggregate,
        "local_gate_passed": gate["gate_passed"],
        "conditional_training_executed": gate["gate_passed"],
    }
    write(out / "summary.json", summary)
    shutil.copytree(
        Path(__file__).parent,
        out / "code",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    shutil.copytree("docs/experiments/response_objective", out / "journal")
    print("RADIAL_SCORED", json.dumps(aggregate), flush=True)


def verify(out: Path) -> None:
    """Replay trained predictions and one-step forks before publishing evidence."""
    data = load_data(out)
    summary = read(out / "summary.json")
    checks = []
    for row in summary["rows"]:
        folder = out / row["arm"] / str(row["seed"])
        for name, field in (
            ("checkpoint.pt", "checkpoint_sha256"),
            ("predictions.npz", "predictions_sha256"),
            ("epochs.jsonl", "epochs_sha256"),
        ):
            if sha(folder / name) != row[field]:
                raise ValueError("Recorded fit changed")
        with (folder / "epochs.jsonl").open() as stream:
            if [json.loads(line)["epoch"] for line in stream] != list(
                range(EPOCHS + 1)
            ):
                raise ValueError("Incomplete trajectory ledger")
        model, _ = make_model(row["seed"])
        checkpoint = torch.load(
            folder / "checkpoint.pt", map_location="cpu", weights_only=True
        )
        model.load_state_dict(checkpoint["state_dict"])
        with np.load(folder / "predictions.npz") as stored:
            for split in ("tune", "hold"):
                actual = (
                    predict(model, data, data["keys"][KEY], split, checkpoint["policy"])
                    .cpu()
                    .numpy()
                )
                np.testing.assert_array_equal(actual, stored[split])
        checks.append({"arm": row["arm"], "seed": row["seed"], "replay_max_abs": 0.0})
    from .objectives import donor_reference

    legacy = donor_reference(data["coefficient_fit"], data["coefficient_fit"], True)
    refs, _ = teacher(data, "decoded_effect_pearson", entropy(legacy))
    spec = read(out / "spec.json")
    forks = read(out / "local_gate.json")["records"]
    for item in forks:
        anchor_path = (
            out
            / item["parent"]
            / str(item["seed"])
            / "trajectory"
            / f"{item['epoch']:03d}.pt"
        )
        if sha(anchor_path) != item["anchor_sha256"]:
            raise ValueError("Fork anchor changed")
        anchor = torch.load(anchor_path, map_location="cpu", weights_only=True)
        route = "full" if item["route"] == "update_norm_matched" else item["route"]
        model, _ = fork_update(
            anchor,
            data,
            refs["fit"],
            item["seed"],
            spec["MSE_weight"],
            route,
            data["policies"][str(item["seed"])],
            item["update"]["lr_scale"],
        )
        name = f"{item['parent']}_{item['seed']}_{item['epoch']}_{item['route']}"
        saved_path = out / "forks" / (name + ".pt")
        if sha(saved_path) != item["checkpoint_sha256"]:
            raise ValueError("Fork output changed")
        saved = torch.load(saved_path, map_location="cpu", weights_only=True)
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value.cpu(), saved[key], rtol=0, atol=0)
    write(
        out / "verified.json",
        {
            "fresh_process": True,
            "prediction_matrices": 2 * len(checks),
            "fork_replays": len(forks),
            "records": checks,
            "summary_sha256": sha(out / "summary.json"),
        },
    )
    ref = publish(
        out, "experiments/response_objective/radial_intervention/" + spec["run_id"]
    )
    print("RADIAL_PINNED", json.dumps(ref["snapshot"]), flush=True)


def main() -> None:
    """Execute only on the explicitly authorized original self-hosted L4 runner."""
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("run", "verify"))
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("RUNNER_NAME") != "mantra-rico-l4":
        raise RuntimeError("Original mantra-rico-l4 runner required")
    if args.phase == "run":
        if args.parent is None:
            parser.error("--parent is required")
        run(args.parent, args.out)
    else:
        verify(args.out)


if __name__ == "__main__":
    main()
