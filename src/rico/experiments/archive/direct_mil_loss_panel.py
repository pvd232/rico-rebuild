"""Trace a fixed-budget Direct-MIL objective without changing frozen inputs.

The experiment reports every raw and weighted FIT loss after each full-FIT
optimizer update. TUNE coefficient losses are observational and cannot update
parameters. Frozen teacher targets exist only for FIT, so TUNE teacher loss and
full total are unavailable rather than silently replaced by zero. HOLD labels
are opened only after each run has frozen its TUNE selection and passed replay.
Subsequent candidate decisions remain restricted to FIT and TUNE evidence.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rico.experiments.archive import direct_mil_intervention_panel as prior
from rico.experiments.archive import direct_mil_loss_model as architecture

base, panel = prior.base, prior.panel
CHECKPOINTS = (8, 16, 32, 64)
TRACES = (0, 8, 32, 64)
TOLERANCE = 1e-5
SCORE_TOLERANCE = 1e-6
RAW_TERMS = (
    "coefficient_MSE",
    "coefficient_corr_loss",
    "projected_gene_corr_loss",
    "teacher_identity",
)


def require(condition: bool, message: str) -> None:
    """Stop before publication when an experiment invariant fails."""
    if not condition:
        raise RuntimeError(message)


def write_json(path: Path, value: Any) -> None:
    """Atomically persist a JSON receipt so a failed run remains resumable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def scalar(value: torch.Tensor | float) -> float:
    """Transfer only a finite diagnostic scalar from the GPU."""
    result = float(value.detach()) if isinstance(value, torch.Tensor) else float(value)
    require(bool(np.isfinite(result)), "Nonfinite scalar metric")
    return result


def config(args: argparse.Namespace) -> dict[str, Any]:
    """Describe all choices that must match when resuming or replaying a fit."""
    return {
        "variant": args.variant,
        "arm": args.arm,
        "seed": args.seed,
        "steps": args.steps,
        "checkpoint_steps": [s for s in CHECKPOINTS if s <= args.steps],
        "trace_steps": [s for s in TRACES if s <= args.steps],
        "chunk_size": args.chunk_size,
        "loss_weights": {
            "mse": args.mse_weight,
            "corr": args.corr_weight,
            "teacher": args.teacher_weight,
        },
        "correlation_space": args.correlation_space,
        "optimizer": {
            "name": "AdamW",
            "lr": base.LR,
            "weight_decay": base.WD,
            "gradient_clip": base.GRAD_CLIP,
        },
        "training_unit": "one exact full-FIT update with complete query and donor gradients",
        "observer_timing": "step 0 before updates; subsequent scalar/trace metrics after the named update",
        "TUNE_teacher_identity": "unavailable: pinned teacher targets contain only FIT perturbations",
        "selection": "maximum TUNE gene PearsonDelta among declared checkpoints; earliest step breaks ties",
        "HOLD": "previously observed development set; opened after this run TUNE freeze and replay",
        "FIT_correction_caveat": "Predicted controls; frozen shift ridge fitted on these FIT labels",
        "production_promotion": False,
    }


def initialize(data: dict[str, Any], seed: int) -> architecture.Model:
    """Recreate the same initialized parameters for every objective candidate."""
    base.seed_all(seed + 23)
    return architecture.Model(
        {k: int(v.shape[1]) for k, v in data["blocks"].items()}, hidden=128, layers=4
    ).to(data["device"])


def prepare(args: argparse.Namespace) -> dict[str, Any]:
    """Load hash-pinned priors and FIT/TUNE targets, leaving HOLD labels unopened."""
    data = prior.prepare(args, verification=(args.out / "ag_normalizers.npz").exists())
    with np.load(args.stack / "response_target_bundle.npz", allow_pickle=False) as bundle:
        np.testing.assert_array_equal(bundle["perts_tune"].astype(str), data["perts"]["tune"])
        tune = np.asarray(bundle["coefficient_targets_tune"], np.float32)
    require(
        tune.shape == (len(data["perts"]["tune"]), data["memory"].shape[1]),
        "TUNE coefficient axes changed",
    )
    require(bool(np.isfinite(tune).all()), "Nonfinite TUNE coefficients")
    data["targets"] = {"fit": data["memory"], "tune": torch.as_tensor(tune, device=data["device"])}
    data["teacher_targets"] = {"fit": data["keys"]}
    data["truth_tensors"] = {
        s: torch.as_tensor(data["truth_" + s], dtype=torch.float64, device=data["device"])
        for s in ("fit", "tune")
    }
    data["shift_tensors"] = {
        s: torch.as_tensor(value, device=data["device"]) for s, value in data["shifts"].items()
    }
    data["decoder_gpu"] = data["decoder_t"]
    data["shifts_gpu"] = data["shift_tensors"]
    data["truth_gpu"] = data["truth_tensors"]
    for module in (architecture,):
        module_file = module.__file__
        assert isinstance(module_file, str)
        module_path = Path(module_file)
        data["hashes"][str(module_path)] = base.sha(module_path)
    data["hashes"][str(Path(__file__))] = base.sha(Path(__file__))
    if args.decision:
        data["hashes"][str(args.decision)] = base.sha(args.decision)
    data["hashes"][str(args.out / "ag_normalizers.npz")] = base.sha(args.out / "ag_normalizers.npz")
    return data


def benchmark_rows(prediction: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    """Match the canonical NumPy PearsonDelta denominator on GPU in float64."""
    left = prediction.double() - prediction.double().mean(1, keepdim=True)
    right = truth.double() - truth.double().mean(1, keepdim=True)
    return (left * right).sum(1) / (left.norm(dim=1) * right.norm(dim=1) + 1e-8)


@torch.no_grad()
def evaluate(
    model: architecture.Model,
    data: dict[str, Any],
    args: argparse.Namespace,
    weights: architecture.LossWeights,
    include_hold: bool = False,
) -> tuple[dict[str, Any], dict[str, dict[str, torch.Tensor]]]:
    """Evaluate all splits with one shared context and identically encoded FIT donors.

    Held-out queries retrieve only FIT donors. FIT evaluation masks the exact
    query-to-donor diagonal, matching training rather than permitting self-copy.
    All feature blocks, graph operators, donor memory, and decoded predictions
    stay on the GPU; only scalar metrics leave it between checkpoints.
    """
    model.eval()
    context = model.context(data["blocks"], data["masks"], data["edges"])
    # FIT chunks match the optimizer forward pass, including its final short batch.
    query_groups = [data["indices"][s] for s in ("fit", "tune")]
    if include_hold:
        # Separate HOLD chunks preserve the FIT/TUNE inference batch shapes when
        # the frozen checkpoint is later scored on previously unopened labels.
        query_groups.append(data["indices"]["hold"])
    identity = torch.empty(data["n_nodes"], model.hidden, device=data["device"])
    for rows in query_groups:
        identity[rows] = torch.cat(
            [
                model.encode(context, data["edges"], data["controls"], chunk, args.arm)
                for chunk in rows.split(args.chunk_size)
            ]
        )
    fit_identity = identity[data["indices"]["fit"]]
    metrics, outputs = {}, {}
    for split in ("fit", "tune", "hold") if include_hold else ("fit", "tune"):
        selected = data["indices"][split]
        if split != "hold":
            total, raw, extra = architecture.objective_terms(
                model, identity[selected], fit_identity, data, split, weights
            )
            raw_values = {name: scalar(raw[name]) if name in raw else None for name in RAW_TERMS}
            weighted: dict[str, float | None] = {}
            for name, factor in weights.as_dict().items():
                value = raw_values[name]
                weighted[name] = None if value is None else value * factor
            subtotal = sum(value for value in weighted.values() if value is not None)
            response_subtotal = sum(
                value
                for name, value in weighted.items()
                if name != "teacher_identity" and value is not None
            )
            require(
                abs(scalar(total) - subtotal) <= TOLERANCE,
                "Weighted loss sum does not reconstruct total",
            )
            coefficients, query, donor_weights = (
                extra["coefficients"],
                extra["query"],
                extra["weights"],
            )
            row = {
                "raw": raw_values,
                "weighted": weighted,
                "available_subtotal": scalar(total),
                "response_subtotal": response_subtotal,
                "total": scalar(total) if raw_values["teacher_identity"] is not None else None,
                "coefficient_RMSE": scalar(raw["coefficient_MSE"]) ** 0.5,
                "coefficient_row_correlation": 1.0 - scalar(raw["coefficient_corr_loss"]),
                "projected_gene_row_correlation": 1.0 - scalar(raw["projected_gene_corr_loss"]),
                "teacher_cosine": None
                if raw_values["teacher_identity"] is None
                else 1.0 - raw_values["teacher_identity"],
            }
        else:
            query = model.query(identity[selected], data["controls"][selected])
            donor_weights = panel.retrieval_logits(
                query, identity[selected], fit_identity, data["keys"]
            ).softmax(1)
            coefficients = donor_weights @ data["memory"]
            row = {}
        decoded = coefficients @ data["decoder_t"].T + data["shift_tensors"][split]
        require(bool(torch.isfinite(decoded).all()), "Nonfinite decoded predictions")
        if split in data["truth_tensors"]:
            row["gene_PearsonDelta"] = scalar(
                benchmark_rows(decoded, data["truth_tensors"][split]).mean()
            )
        row["donor_entropy"] = scalar(
            -(donor_weights * donor_weights.clamp_min(1e-30).log()).sum(1).mean()
        )
        row["maximum_donor_weight_mean"] = scalar(donor_weights.max(1).values.mean())
        metrics[split] = row
        outputs[split] = {
            "identity_z": identity[selected],
            "student_query": query,
            "coefficients": coefficients,
            "gene_delta": decoded,
        }
    return metrics, outputs


def compare(
    left: dict[str, dict[str, torch.Tensor]], right: dict[str, dict[str, torch.Tensor]]
) -> dict[str, float]:
    """Measure every prediction-field replay deviation without weakening tolerance."""
    require(set(left) == set(right), "Replay split schema changed")
    return {
        split + "/" + name: scalar((value - right[split][name]).abs().max())
        for split, fields in left.items()
        for name, value in fields.items()
    }


def numerical_gate(
    model: architecture.Model,
    data: dict[str, Any],
    args: argparse.Namespace,
    weights: architecture.LossWeights,
) -> dict[str, Any]:
    """Require repeat and fresh-model reload stability without changing random states."""
    _, reference = evaluate(model, data, args, weights)
    _, repeated = evaluate(model, data, args, weights)
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        replica = architecture.Model(
            {k: int(v.shape[1]) for k, v in data["blocks"].items()}, hidden=128, layers=4
        ).to(data["device"])
    replica.load_state_dict(model.state_dict(), strict=True)
    _, reloaded = evaluate(replica, data, args, weights)
    errors = {"repeat": compare(reference, repeated), "new_instance": compare(reference, reloaded)}
    numpy_errors = {}
    for split in ("fit", "tune"):
        prediction = reference[split]["gene_delta"]
        numpy_score = panel.pearson_delta(prediction.cpu().numpy(), data["truth_" + split])
        numpy_errors[split] = abs(
            scalar(benchmark_rows(prediction, data["truth_tensors"][split]).mean()) - numpy_score
        )
    receipt = {
        "max_absolute_errors": errors,
        "tolerance": TOLERANCE,
        "canonical_metric_absolute_errors": numpy_errors,
        "score_tolerance": SCORE_TOLERANCE,
        "passed": all(e <= TOLERANCE for fields in errors.values() for e in fields.values())
        and all(e <= SCORE_TOLERANCE for e in numpy_errors.values()),
    }
    write_json(args.out / "numerical_gate.json", receipt)
    require(receipt["passed"], "Numerical gate failed before training")
    return receipt


def qualification_gate(data: dict[str, Any], args: argparse.Namespace) -> None:
    """Qualify real trained weights and time one discarded full-FIT optimizer update.

    Archived weights are used only as a demanding numerical fixture. Their old
    unverified replay receipt is not promoted, and none initialize a new fit.
    """
    weights = architecture.LossWeights(
        args.mse_weight, args.corr_weight, args.teacher_weight, args.correlation_space
    )
    model = initialize(data, args.seed)
    receipt: dict[str, Any] = {
        "initial": numerical_gate(model, data, args, weights),
        "passed": False,
        "stage": "archived_trained",
    }
    write_json(args.out / "qualification_gate.json", receipt)
    folder = args.predecessor / "runs" / "early" / str(prior.SEED) / "8"
    previous = panel.read_json(folder / "result.json")
    checkpoint = folder / "model.pt"
    require(
        base.sha(checkpoint) == previous["checkpoint_sha256"],
        "Archived numerical fixture checkpoint changed",
    )
    payload = torch.load(checkpoint, map_location=data["device"], weights_only=False)
    require(
        payload["arm"] == "early" and payload["step"] == 8 and payload["seed"] == prior.SEED,
        "Archived numerical fixture identity differs",
    )
    for name, digest in payload["source_hashes"].items():
        actual = data["hashes"][name] if name in data["hashes"] else base.sha(Path(name))
        require(actual == digest, "Archived numerical fixture provenance changed: " + name)
    model.load_state_dict(payload["state_dict"], strict=True)
    receipt["archived_trained"] = numerical_gate(model, data, args, weights)
    receipt["archived_fixture"] = {
        "path": str(checkpoint),
        "sha256": base.sha(checkpoint),
        "old_replay_accepted": False,
        "purpose": "trained-state numerical fixture only",
    }
    receipt["stage"] = "discarded_first_update"
    write_json(args.out / "qualification_gate.json", receipt)
    del model, payload
    model = initialize(data, args.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=base.LR, weight_decay=base.WD, fused=True)
    torch.cuda.reset_peak_memory_stats(data["device"])
    torch.cuda.synchronize(data["device"])
    started = time.monotonic()
    update = architecture.exact_train_step(
        model, data, args.arm, optimizer, args.chunk_size, weights
    )
    torch.cuda.synchronize(data["device"])
    receipt["discarded_first_update"] = {
        "elapsed_seconds": time.monotonic() - started,
        "peak_GPU_GiB": torch.cuda.max_memory_allocated(data["device"]) / 2**30,
        "optimizer_metrics": update,
        "used_to_initialize_training": False,
    }
    receipt["stage"] = "after_discarded_update"
    write_json(args.out / "qualification_gate.json", receipt)
    receipt["after_discarded_update"] = numerical_gate(model, data, args, weights)
    receipt["source_hashes"] = data["hashes"]
    receipt["github_sha"] = os.environ.get("GITHUB_SHA")
    receipt["passed"] = True
    receipt["stage"] = "completed"
    write_json(args.out / "qualification_gate.json", receipt)
    print("LOSS_QUALIFIED", json.dumps(receipt["discarded_first_update"]), flush=True)


def save_checkpoint(
    model: architecture.Model,
    optimizer: torch.optim.Optimizer,
    data: dict[str, Any],
    args: argparse.Namespace,
    step: int,
    history: list[dict[str, Any]],
    outputs: dict[str, dict[str, torch.Tensor]],
    initial_sha: str,
) -> dict[str, Any]:
    """Atomically save resumable state and frozen prediction bytes for one checkpoint."""
    folder = args.out / "checkpoints" / str(step)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "model.pt"
    temporary = folder / "model.pt.tmp"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "history": history,
            "step": step,
            "config": config(args),
            "source_hashes": data["hashes"],
            "initial_state_sha256": initial_sha,
            "github_sha": os.environ.get("GITHUB_SHA"),
            "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all(),
        },
        temporary,
    )
    temporary.replace(path)
    for split, fields in outputs.items():
        np.savez_compressed(
            folder / (split + ".npz"),
            perts=data["perts"][split],
            identity_z=fields["identity_z"].detach().cpu().numpy(),
            student_query=fields["student_query"].detach().cpu().numpy(),
            coefficients=fields["coefficients"].detach().cpu().numpy(),
            gene_delta=fields["gene_delta"].detach().cpu().numpy(),
        )
    result = {
        "step": step,
        "checkpoint": str(path),
        "checkpoint_sha256": base.sha(path),
        "TUNE_PearsonDelta": history[-1]["evaluation"]["tune"]["gene_PearsonDelta"],
    }
    write_json(folder / "result.json", result)
    return result


def restore(
    model: architecture.Model,
    optimizer: torch.optim.Optimizer,
    data: dict[str, Any],
    args: argparse.Namespace,
    initial_sha: str,
) -> tuple[int, list[dict[str, Any]], dict[str, Any]]:
    """Resume only a complete checkpoint with identical data, source, and policy."""
    completed = {
        str(step): panel.read_json(args.out / "checkpoints" / str(step) / "result.json")
        for step in CHECKPOINTS
        if (args.out / "checkpoints" / str(step) / "result.json").exists()
    }
    if not completed:
        return 0, [], {}
    require(args.resume, "Existing completed checkpoints require --resume")
    step = max(map(int, completed))
    result = completed[str(step)]
    path = Path(result["checkpoint"])
    require(base.sha(path) == result["checkpoint_sha256"], "Resume checkpoint hash changed")
    payload = torch.load(path, map_location=data["device"], weights_only=False)
    require(
        payload["config"] == config(args) and payload["source_hashes"] == data["hashes"],
        "Resume source/input/policy mismatch",
    )
    require(
        payload["initial_state_sha256"] == initial_sha and payload["step"] == step,
        "Resume initialization/step mismatch",
    )
    model.load_state_dict(payload["state_dict"], strict=True)
    optimizer.load_state_dict(payload["optimizer"])
    torch.set_rng_state(payload["cpu_rng"].cpu())
    torch.cuda.set_rng_state_all([state.cpu() for state in payload["cuda_rng"]])
    return step, payload["history"], completed


def train(args: argparse.Namespace) -> None:
    """Run one reviewed objective candidate, observing TUNE without using its gradients."""
    args.out.mkdir(parents=True, exist_ok=True)
    policy_path = args.out / "policy.json"
    if policy_path.exists():
        require(panel.read_json(policy_path) == config(args), "Existing run policy changed")
    else:
        write_json(policy_path, config(args))
    if args.variant != "baseline":
        require(
            args.decision is not None,
            "A sequential candidate requires a written diagnostic decision",
        )
        decision = panel.read_json(args.decision)
        require(
            decision["variant"] == args.variant
            and decision["loss_weights"] == config(args)["loss_weights"],
            "Decision does not authorize candidate",
        )
        require(
            decision["HOLD_used_for_decision"] is False, "Candidate decision may use only FIT/TUNE"
        )
        require(
            decision["correlation_space"] == args.correlation_space,
            "Decision correlation space differs",
        )
        baseline = Path(decision["baseline_run"])
        require(
            base.sha(baseline / "tune_freeze.json") == decision["baseline_tune_freeze_sha256"],
            "Decision baseline changed",
        )
        require(
            bool(decision["rationale"].strip()),
            "Candidate requires a recorded diagnostic rationale",
        )
    data = prepare(args)
    weights = architecture.LossWeights(
        args.mse_weight, args.corr_weight, args.teacher_weight, args.correlation_space
    )
    model = initialize(data, args.seed)
    initial_sha = prior.tensor_state_digest(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=base.LR, weight_decay=base.WD, fused=True)
    step, history, results = restore(model, optimizer, data, args, initial_sha)
    numerical_gate(model, data, args, weights)
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats(data["device"])
    for current in range(step, args.steps + 1):
        if current == step and history:
            continue
        update = (
            architecture.exact_train_step(
                model, data, args.arm, optimizer, args.chunk_size, weights
            )
            if current
            else None
        )
        evaluation, outputs = evaluate(model, data, args, weights)
        row = {
            "step": current,
            "evaluation": evaluation,
            "optimizer_update": update,
            "run_id": os.environ.get("GITHUB_RUN_ID"),
            "github_sha": os.environ.get("GITHUB_SHA"),
            "seed": args.seed,
            "variant": args.variant,
            "observer_timing": "post_update" if current else "initial",
            "effective_weights": weights.as_dict(),
            "arm": args.arm,
            "dimensions": {
                "FIT": len(data["indices"]["fit"]),
                "TUNE": len(data["indices"]["tune"]),
                "coefficients": data["memory"].shape[1],
                "genes": data["decoder_t"].shape[0],
            },
            "elapsed_seconds_this_invocation": time.monotonic() - started,
            "peak_GPU_GiB": torch.cuda.max_memory_allocated(data["device"]) / 2**30,
        }
        history.append(row)
        write_json(args.out / "history.json", history)
        if current in TRACES:
            diagnostics = {
                s: architecture.trace_gradients(
                    model, data, args.arm, args.chunk_size, weights, split=s
                )
                for s in (("fit", "tune") if current in (0, 64) else ("fit",))
            }
            write_json(args.out / "traces" / (str(current) + ".json"), diagnostics)
        if current in CHECKPOINTS:
            results[str(current)] = save_checkpoint(
                model, optimizer, data, args, current, history, outputs, initial_sha
            )
        print(
            "LOSS_STEP",
            json.dumps({"variant": args.variant, "step": current, "evaluation": evaluation}),
            flush=True,
        )
    chosen = max(results, key=lambda key: (results[key]["TUNE_PearsonDelta"], -int(key)))
    freeze = {
        "variant": args.variant,
        "step": int(chosen),
        "selected": results[chosen],
        "HOLD_truth_opened": False,
        "initial_state_sha256": initial_sha,
        "config": config(args),
    }
    write_json(args.out / "tune_freeze.json", freeze)
    write_json(
        args.out / "summary.json",
        {
            "selection": freeze,
            "all_checkpoints": results,
            "terminal": history[-1],
            "production_promotion": False,
        },
    )
    manifest(args, data)


def manifest(args: argparse.Namespace, data: dict[str, Any]) -> None:
    """Bind persisted outputs, exact code, frozen inputs, and execution identity."""
    excluded = {"manifest.json", "runner_verification.json", "cloud_results.ref.json"}
    outputs = {
        str(path): base.sha(path)
        for path in args.out.rglob("*")
        if path.is_file() and path.name not in excluded and path.suffix != ".tmp"
    }
    write_json(
        args.out / "manifest.json",
        {
            "files_sha256": data["hashes"],
            "outputs_sha256": outputs,
            "github_sha": os.environ.get("GITHUB_SHA"),
            "run_id": os.environ.get("GITHUB_RUN_ID"),
            "host": platform.node(),
            "gpu": torch.cuda.get_device_name(),
            "config": config(args),
        },
    )


def verify(args: argparse.Namespace) -> None:
    """Replay selected saved outputs in a fresh process under unchanged tolerances."""
    record = panel.read_json(args.out / "manifest.json")
    for name, digest in {**record["files_sha256"], **record["outputs_sha256"]}.items():
        require(base.sha(Path(name)) == digest, "Replay provenance hash changed: " + name)
    data = prepare(args)
    require(data["hashes"] == record["files_sha256"], "Replay input/source schema changed")
    freeze = panel.read_json(args.out / "tune_freeze.json")
    model = initialize(data, args.seed)
    path = Path(freeze["selected"]["checkpoint"])
    payload = torch.load(path, map_location=data["device"], weights_only=False)
    require(payload["config"] == config(args), "Replay policy changed")
    model.load_state_dict(payload["state_dict"], strict=True)
    weights = architecture.LossWeights(
        args.mse_weight, args.corr_weight, args.teacher_weight, args.correlation_space
    )
    has_hold = (args.out / "hold_result.json").exists()
    metrics, outputs = evaluate(model, data, args, weights, include_hold=has_hold)
    saved = {}
    for split in ("fit", "tune", "hold") if has_hold else ("fit", "tune"):
        with np.load(path.parent / (split + ".npz"), allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive["perts"].astype(str), data["perts"][split])
            saved[split] = {
                k: torch.as_tensor(archive[k], device=data["device"]) for k in outputs[split]
            }
    errors = compare(saved, outputs)
    score_error = abs(
        metrics["tune"]["gene_PearsonDelta"] - freeze["selected"]["TUNE_PearsonDelta"]
    )
    verified = (
        all(value <= TOLERANCE for value in errors.values()) and score_error <= SCORE_TOLERANCE
    )
    write_json(
        args.out / "runner_verification.json",
        {
            "verified": verified,
            "max_absolute_errors": errors,
            "TUNE_PearsonDelta_error": score_error,
            "tolerance": TOLERANCE,
            "score_tolerance": SCORE_TOLERANCE,
            "github_sha": os.environ.get("GITHUB_SHA"),
            "host": platform.node(),
        },
    )
    require(verified, "Fresh-process checkpoint replay failed")
    print("LOSS_VERIFIED", json.dumps(errors), flush=True)


def score_hold(args: argparse.Namespace) -> None:
    """Score the TUNE-frozen checkpoint after independent replay, without reselection."""
    receipt = panel.read_json(args.out / "runner_verification.json")
    require(receipt["verified"] is True, "HOLD scoring requires successful independent replay")
    freeze_path = args.out / "tune_freeze.json"
    freeze = panel.read_json(freeze_path)
    require(freeze["HOLD_truth_opened"] is False, "Invalid original TUNE selection receipt")
    require(freeze["config"] == config(args), "HOLD policy changed after selection")
    data = prepare(args)
    record = panel.read_json(args.out / "manifest.json")
    require(data["hashes"] == record["files_sha256"], "HOLD input/source changed")
    require(
        base.sha(freeze_path) == record["outputs_sha256"][str(freeze_path)],
        "TUNE selection changed",
    )
    path = Path(freeze["selected"]["checkpoint"])
    require(
        base.sha(path) == freeze["selected"]["checkpoint_sha256"], "Selected checkpoint changed"
    )
    payload = torch.load(path, map_location=data["device"], weights_only=False)
    require(
        payload["source_hashes"] == data["hashes"] and payload["config"] == config(args),
        "HOLD checkpoint provenance changed",
    )
    model = initialize(data, args.seed)
    model.load_state_dict(payload["state_dict"], strict=True)
    weights = architecture.LossWeights(
        args.mse_weight, args.corr_weight, args.teacher_weight, args.correlation_space
    )
    # This is the only training-stage entry point that materializes HOLD labels.
    with np.load(data["scoring"], allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["perts_hold"].astype(str), data["perts"]["hold"])
        truth = np.asarray(archive["global_delta_hold"], np.float32)
    data["truth_tensors"]["hold"] = torch.as_tensor(
        truth, dtype=torch.float64, device=data["device"]
    )
    metrics, outputs = evaluate(model, data, args, weights, include_hold=True)
    fields = {k: value.cpu().numpy() for k, value in outputs["hold"].items()}
    np.savez_compressed(
        path.parent / "hold.npz",
        perts=data["perts"]["hold"],
        identity_z=fields["identity_z"],
        student_query=fields["student_query"],
        coefficients=fields["coefficients"],
        gene_delta=fields["gene_delta"],
    )
    row_scores = panel.pearson_rows(fields["gene_delta"], truth)
    require(
        abs(float(row_scores.mean()) - metrics["hold"]["gene_PearsonDelta"]) <= SCORE_TOLERANCE,
        "HOLD GPU/NumPy metric mismatch",
    )
    np.savez_compressed(
        args.out / "hold_row_scores.npz", perts=data["perts"]["hold"], scores=row_scores
    )
    result = {
        "selected_step": freeze["step"],
        "variant": args.variant,
        "TUNE_freeze_sha256": base.sha(freeze_path),
        "HOLD_PearsonDelta": float(row_scores.mean()),
        "scope": "previously observed development HOLD; no independent-test claim",
        "reselection": False,
    }
    write_json(args.out / "hold_result.json", result)
    summary = panel.read_json(args.out / "summary.json")
    summary["HOLD"] = result
    write_json(args.out / "summary.json", summary)
    manifest(args, data)
    print("LOSS_HOLD", json.dumps(result), flush=True)


def arguments() -> argparse.Namespace:
    """Parse the fixed-budget stage interface and reject undeclared checkpoint budgets."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--original", type=Path, default=prior.frozen.control.ORIGINAL)
    parser.add_argument("--cache", type=Path, default=panel.CACHE)
    parser.add_argument("--stack", type=Path, default=panel.SOURCE / "stack")
    parser.add_argument(
        "--freeze", type=Path, default=Path("configs/frozen_direct_mil_1500_clean_2026-09-25.json")
    )
    parser.add_argument(
        "--assets", type=Path, default=prior.frozen.control.ORIGINAL / "assets/assets.npz"
    )
    parser.add_argument(
        "--asset-metadata",
        type=Path,
        default=prior.frozen.control.ORIGINAL / "assets/metadata.json",
    )
    parser.add_argument(
        "--deg", type=Path, default=base.EXP / "sparse_hetero_inputs/deg_assets.npz"
    )
    parser.add_argument(
        "--deg-metadata", type=Path, default=base.EXP / "sparse_hetero_inputs/metadata.json"
    )
    parser.add_argument(
        "--predecessor", type=Path, default=base.EXP / "intervention_panel/36191366962-1"
    )
    parser.add_argument("--chunk-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=123460)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--arm", choices=("early", "late"), default="early")
    parser.add_argument(
        "--correlation-space", choices=("coefficient", "projected_gene"), default="coefficient"
    )
    parser.add_argument("--variant", default="baseline")
    parser.add_argument("--mse-weight", type=float, default=1.0)
    parser.add_argument("--corr-weight", type=float, default=0.2)
    parser.add_argument("--teacher-weight", type=float, default=1.0)
    parser.add_argument("--decision", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--gate-only", action="store_true")
    parser.add_argument("--score-hold", action="store_true")
    args = parser.parse_args()
    require(
        args.steps in CHECKPOINTS and args.chunk_size > 0, "Use declared positive training budget"
    )
    return args


def main() -> None:
    """Execute training or an independent checkpoint replay, never both implicitly."""
    args = arguments()
    if args.gate_only:
        args.out.mkdir(parents=True, exist_ok=True)
        data = prepare(args)
        qualification_gate(data, args)
    elif args.verify:
        verify(args)
    elif args.score_hold:
        score_hold(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
