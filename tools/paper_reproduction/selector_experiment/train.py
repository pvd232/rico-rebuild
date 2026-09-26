"""Execute the predeclared selector factorial after the current fidelity run.

All configuration and checkpoint selection use validation only. Native test is
scored for every arm only after the complete validation decision is persisted.
One atomic last.pt owns model, best model, optimizer, scheduler and all RNGs.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tools.paper_reproduction.native_data import save_json, sha
from tools.paper_reproduction.selector_experiment.diagnostics import (
    PRIMARY,
    conditioning_report,
    evaluate,
    frozen_replay,
    predict,
    score_predictions,
)
from tools.paper_reproduction.selector_experiment.model import ARMS, SelectorModel
from tools.paper_reproduction.v1_fidelity.data import prepare
from tools.paper_reproduction.v1_fidelity.model import ModelConfig


def seed_all(seed: int) -> None:
    """Seed common initialization and dropout without touching selector-only streams."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def atomic_save(path: Path, state: dict[str, Any]) -> None:
    """Commit a complete checkpoint before exposing derived history or best files."""
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def rng_state(model: SelectorModel, order_rng: torch.Generator) -> dict[str, Any]:
    """Capture separate minibatch and selector streams plus dropout/runtime RNGs."""
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all(),
        "order": order_rng.get_state(),
        "selector": model.selector_rng.get_state(),
    }


def restore_rng(
    saved: dict[str, Any], model: SelectorModel, order_rng: torch.Generator
) -> None:
    """Restore streams only after all model and optimizer initialization completes."""
    random.setstate(saved["python"])
    np.random.set_state(saved["numpy"])
    torch.set_rng_state(saved["torch"].cpu())
    torch.cuda.set_rng_state_all([s.cpu() for s in saved["cuda"]])
    order_rng.set_state(saved["order"].cpu())
    model.selector_rng.set_state(saved["selector"].cpu())


def source_identity(data: dict[str, Any], root: Path) -> dict[str, Any]:
    """Bind code, cache bytes and raw-source manifests without claiming author parity."""
    paths = [
        Path(__file__),
        Path(__file__).with_name("model.py"),
        Path(__file__).with_name("diagnostics.py"),
        Path("tools/paper_reproduction/v1_fidelity/model.py"),
        Path("tools/paper_reproduction/v1_fidelity/data.py"),
        Path("tools/paper_reproduction/native_data.py"),
        Path("tools/paper_reproduction/train_campaign.py"),
        Path("reports/paper_reproduction/selector_experiment/PROTOCOL.md"),
    ]
    return {
        "code_sha256": {str(p): sha(p) for p in paths},
        "cache_sha256": sha(root / "adapert_v1_native_data.pt"),
        "source_sha256": data["metadata"]["source_sha256"],
        "GenePT_sha256": data["metadata"]["semantics"]["archive_sha256"],
    }


def scientific_config(arm: str, seed: int) -> dict[str, Any]:
    """Return immutable matched-fit settings, including explicit diagnostic departures."""
    return {
        "arm": arm,
        "seed": seed,
        "model": ModelConfig().as_dict(),
        "noise": ARMS[arm][1],
        "pooling": ARMS[arm][0],
        "maximum_epochs": 100,
        "early_stopping_patience": 20,
        "minimum_improvement": 1e-5,
        "batch_size": 64,
        "optimizer": "AdamW",
        "learning_rate": 0.0005,
        "weight_decay": 0.0001,
        "scheduler": {
            "mode": "max",
            "factor": 0.5,
            "patience": 5,
            "threshold": 1e-5,
            "threshold_mode": "abs",
            "min_lr": 1e-6,
        },
        "selection": "deterministic native global-control gene Pearson Delta",
        "surface": "released_K562_native_not_RICO",
        "production_promotion": False,
        "wall_clock_training_cutoff": None,
        "is_exact_author_reproduction": False,
    }


def build_model(data: dict[str, Any], arm: str, seed: int) -> SelectorModel:
    """Initialize identical tensors in each arm; selector RNG is separate."""
    seed_all(seed)
    return SelectorModel(
        data["edge"].cuda(),
        data["metadata"]["graph_nodes"],
        data["semantics"].cuda(),
        len(data["metadata"]["genes"]),
        ModelConfig(),
        arm,
        seed,
    ).cuda()


def validate_resume(
    saved: dict[str, Any], config: dict[str, Any], identity: dict[str, Any]
) -> None:
    """Reject changed scientific settings, executable code or input bytes."""
    if saved["config"] != config or saved["identity"] != identity:
        raise ValueError("Refuse changed source/config/input resumption")


def train_arm(  # noqa: C901
    data: dict[str, Any], arm: str, seed: int, output: Path, identity: dict[str, Any]
) -> dict[str, Any]:
    """Fit only on train cells; stop/select by validation, never consume test metrics."""
    output.mkdir(parents=True, exist_ok=True)
    config = scientific_config(arm, seed)
    if (output / "trained.json").exists():
        prior = json.loads((output / "trained.json").read_text())
        validate_resume(prior, config, identity)
        return prior
    model = build_model(data, arm, seed)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, **config["scheduler"]
    )
    order_rng = torch.Generator(device="cuda")
    order_rng.manual_seed(seed + 200003)
    train = data["datasets"]["train"]
    x, ids = train["x"].cuda(), train["node"].cuda()
    control, ci = train["controls"].cuda(), train["control_index"].cuda()
    deg = data["deg"].cuda()
    history, best_model, best_metrics = [], None, None
    best, selected, stale, start_epoch = -float("inf"), 0, 0, 0
    if (output / "last.pt").exists():
        saved = torch.load(output / "last.pt", map_location="cpu", weights_only=False)
        validate_resume(saved, config, identity)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        history, best_model, best_metrics = (
            saved["history"],
            saved["best_model"],
            saved["best_metrics"],
        )
        best, selected, stale, start_epoch = (
            saved["best"],
            saved["selected"],
            saved["stale"],
            saved["epoch"],
        )
        restore_rng(saved["rng"], model, order_rng)
        del saved
        print("SELECTOR_RESUME", arm, seed, start_epoch, flush=True)
    save_json(output / "config.json", config)
    train_ids = torch.unique(ids[ids != len(data["names"]) - 1])[:128]
    val_ids = torch.unique(data["datasets"]["val"]["group_node"]).cuda()
    start = time.monotonic()
    stop = "maximum_epochs"
    for epoch in range(start_epoch + 1, config["maximum_epochs"] + 1):
        if stale >= config["early_stopping_patience"]:
            stop = "validation_early_stop"
            break
        model.train()
        order = torch.randperm(len(x), device="cuda", generator=order_rng)
        totals, batches = {}, 0
        epoch_start = time.monotonic()
        for offset in range(0, len(x) - 63, 64):
            rows = order[offset : offset + 64]
            basal = control[ci[rows]]
            prediction, extra = model(basal, ids[rows])
            loss, terms = model.loss(
                prediction, x[rows], basal, deg[ids[rows]], extra, data["huber_delta"]
            )
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(
                    f"Nonfinite objective: {arm}/{seed}/{epoch}/{batches}"
                )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if batches == 0:
                gradients = {
                    n: None if p.grad is None else float(p.grad.norm())
                    for n, p in model.named_parameters()
                }
                if any(
                    v is not None and not np.isfinite(v) for v in gradients.values()
                ):
                    raise RuntimeError("Nonfinite gradient")
                if epoch == 1:
                    save_json(output / "initial_gradients.json", gradients)
                    if not any(
                        v and v > 0
                        for n, v in gradients.items()
                        if n.startswith("score_")
                    ):
                        raise RuntimeError(
                            "The declared selector gradient is disconnected"
                        )
            optimizer.step()
            for name, value in terms.items():
                totals[name] = totals.get(name, 0.0) + float(value.detach())
            batches += 1
            if batches == 1 or batches % 500 == 0:
                save_json(
                    output / "progress.json",
                    {
                        "state": "training",
                        "arm": arm,
                        "seed": seed,
                        "epoch": epoch,
                        "batch": batches,
                        "batches_per_epoch": len(x) // 64,
                        "loss": float(loss.detach()),
                        "elapsed_invocation_seconds": time.monotonic() - start,
                    },
                )
        metrics, _, _, _ = evaluate(model, data, "val")
        diagnostic = conditioning_report(model, val_ids, data["global_control"])
        score = metrics[PRIMARY]
        if score > best + config["minimum_improvement"]:
            best, selected, stale = score, epoch, 0
            best_metrics = metrics
            best_model = {
                n: v.detach().cpu().clone() for n, v in model.state_dict().items()
            }
        else:
            stale += 1
        scheduler.step(score)
        row = {
            "epoch": epoch,
            "losses": {k: v / batches for k, v in totals.items()},
            "validation": metrics,
            "conditioning": diagnostic,
            "best_validation_PD": best,
            "selected_epoch": selected,
            "stale_epochs": stale,
            "next_learning_rate": optimizer.param_groups[0]["lr"],
            "epoch_seconds": time.monotonic() - epoch_start,
        }
        if epoch in (1, 8, 32, 64, 100):
            row["train_conditioning_probe"] = conditioning_report(
                model, train_ids, data["global_control"]
            )
        history.append(row)
        state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "history": history,
            "best_model": best_model,
            "best_metrics": best_metrics,
            "best": best,
            "selected": selected,
            "stale": stale,
            "config": config,
            "identity": identity,
            "rng": rng_state(model, order_rng),
        }
        atomic_save(output / "last.pt", state)
        del state
        save_json(output / "history.json", {"history": history})
        print(
            "SELECTOR_EPOCH",
            arm,
            seed,
            epoch,
            "VAL_PD",
            score,
            "contexts",
            diagnostic["contexts"]["unique_rows"],
            flush=True,
        )
    if stale >= config["early_stopping_patience"]:
        stop = "validation_early_stop"
    if best_model is None or not history:
        raise RuntimeError("No usable completed epoch")
    model.load_state_dict(best_model)
    selected_diagnostic = conditioning_report(model, val_ids, data["global_control"])
    result = {
        "arm": arm,
        "seed": seed,
        "config": config,
        "identity": identity,
        "selected_epoch": selected,
        "completed_epochs": history[-1]["epoch"],
        "validation": best_metrics,
        "conditioning": selected_diagnostic,
        "stopping_reason": stop,
        "test_evaluated": False,
    }
    atomic_save(
        output / "best.pt",
        {
            "model": best_model,
            "epoch": selected,
            "config": config,
            "identity": identity,
        },
    )
    save_json(output / "trained.json", result)
    save_json(
        output / "progress.json",
        {
            "state": "trained_validation_frozen",
            "arm": arm,
            "seed": seed,
            "validation": best_metrics,
        },
    )
    del model, optimizer, scheduler, x, ids, control, ci, deg, best_model
    torch.cuda.empty_cache()
    return result


def choose_confirmation(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Decide second-seed eligibility entirely from deterministic validation evidence."""
    baseline = results[0]
    winner = max(results[1:], key=lambda r: r["validation"][PRIMARY])
    effect = winner["validation"][PRIMARY] - baseline["validation"][PRIMARY]
    eligible = effect >= 0.003 and winner["conditioning"]["contexts"]["unique_rows"] > 1
    return {
        "winner": winner["arm"],
        "validation_effect": effect,
        "threshold": 0.003,
        "confirmation_required": eligible,
        "test_used": False,
    }


def report_test(
    data: dict[str, Any], trained: dict[str, Any], directory: Path, freeze_path: Path
) -> dict[str, Any]:
    """Report all completed arms after the all-arm validation freeze; no optimization."""
    freeze = json.loads(freeze_path.read_text())
    key = f"{trained['seed']}/{trained['arm']}"
    if key not in freeze["trained_keys"] or not freeze["validation_frozen"]:
        raise ValueError("Cannot score test before the all-arm validation freeze")
    destination = directory / "result.json"
    if destination.exists():
        previous = json.loads(destination.read_text())
        validate_resume(previous, trained["config"], trained["identity"])
        if previous["validation_freeze_sha256"] != sha(freeze_path):
            raise ValueError("Stored test result has a different validation freeze")
        if previous["selected_checkpoint_sha256"] != sha(directory / "best.pt"):
            raise ValueError("Stored test result has a different checkpoint")
        return previous
    model = build_model(data, trained["arm"], trained["seed"])
    saved = torch.load(directory / "best.pt", map_location="cpu", weights_only=False)
    validate_resume(saved, trained["config"], trained["identity"])
    model.load_state_dict(saved["model"])
    validation, _, _, _ = evaluate(model, data, "val")
    error = abs(validation[PRIMARY] - trained["validation"][PRIMARY])
    if error > 1e-6:
        raise ValueError("Selected-model validation replay differs")
    test, prediction, ids, rows = evaluate(model, data, "test")
    mc, _, _ = predict(
        model, data["datasets"]["test"], len(data["names"]) - 1, draws=64, seed=20260926
    )
    mc_metrics, mc_rows = score_predictions(
        mc[64], data["datasets"]["test"], data["global_control"], len(data["names"]) - 1
    )
    np.savez_compressed(
        directory / "native_test_predictions.npz",
        perturbation_ids=ids.cpu().numpy(),
        deterministic=prediction.cpu().numpy(),
        mc64=mc[64].cpu().numpy(),
        global_control_row_scores=rows[PRIMARY],
        batch_matched_row_scores=rows["batch_matched_gene_PD"],
        mc_global_control_row_scores=mc_rows[PRIMARY],
    )
    result = {
        **trained,
        "test_evaluated": True,
        "native_test": test,
        "native_test_MC64_sensitivity_NOT_selected": mc_metrics,
        "selected_checkpoint_sha256": sha(directory / "best.pt"),
        "validation_reload_absolute_error": error,
        "validation_freeze_sha256": sha(freeze_path),
        "RICO_target_passed": False,
        "production_promotion": False,
    }
    save_json(destination, result)
    print(
        "SELECTOR_RESULT",
        trained["arm"],
        trained["seed"],
        "NATIVE_TEST_PD",
        test[PRIMARY],
        flush=True,
    )
    del model, saved
    torch.cuda.empty_cache()
    return result


def main() -> None:
    """Replay first, train factorial, conditionally confirm, then freeze and score test."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Run through GitHub Actions on the authorized L4")
    torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=True)
    data = prepare(args.root, args.out)
    identity = source_identity(data, args.root)
    identity_path = args.out / "execution_identity.json"
    if (
        identity_path.exists()
        and json.loads(identity_path.read_text())["identity"] != identity
    ):
        raise ValueError(
            "Existing experiment identity differs; do not overwrite evidence"
        )
    save_json(
        identity_path,
        {
            "identity": identity,
            "github_sha": os.environ.get("GITHUB_SHA"),
            "run_id": os.environ.get("GITHUB_RUN_ID"),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
        },
    )
    frozen_replay(data, args.parent, args.out / "frozen_replay")
    results = []
    for arm in ARMS:
        results.append(train_arm(data, arm, 1, args.out / "1" / arm, identity))
    decision = choose_confirmation(results)
    save_json(args.out / "confirmation_decision.json", decision)
    if decision["confirmation_required"]:
        for arm in ("hard_gumbel", decision["winner"]):
            results.append(train_arm(data, arm, 2, args.out / "2" / arm, identity))
        effect2 = (
            results[-1]["validation"][PRIMARY] - results[-2]["validation"][PRIMARY]
        )
        decision["seed2_validation_effect"] = effect2
        decision["positive_two_seed_signal"] = (
            effect2 > 0 and (effect2 + decision["validation_effect"]) / 2 >= 0.003
        )
    freeze = args.out / "validation_freeze.json"
    save_json(
        freeze,
        {
            "validation_frozen": True,
            "test_used": False,
            "trained_keys": [f"{r['seed']}/{r['arm']}" for r in results],
            "decision": decision,
            "selected_epochs": {
                f"{r['seed']}/{r['arm']}": r["selected_epoch"] for r in results
            },
        },
    )
    outcomes = []
    for result in results:
        directory = args.out / str(result["seed"]) / result["arm"]
        outcomes.append(report_test(data, result, directory, freeze))
        save_json(
            args.out / "results.json", {"results": outcomes, "decision": decision}
        )
    save_json(
        args.out / "completed.json",
        {
            "completed": True,
            "trained_arms": len(results),
            "decision": decision,
            "RICO_target_passed": False,
            "production_promotion": False,
            "interpretation": "Selector failure experiment, NOT certified AdaPert reproduction",
        },
    )


if __name__ == "__main__":
    main()
