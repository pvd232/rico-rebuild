"""Resident diagnostic sweep using the production Hopfield training functions."""

import argparse
import gc
import json
import math
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from rico.domain.hopfield.model import HopfieldEncoder
from rico.domain.hopfield.selected.retrieval import calibrated_weights
from rico.domain.hopfield.selected.training import (
    calibrate_loss,
    fit_encoder,
    similarity,
)
from rico.domain.shared_program.serialization import file_sha256, save_tensor_file
from rico.eval.metrics import pearson_delta_torch
from rico.identifiers import load_gene_catalog
from rico.priors.family64_alignment import FamilyCoordinates, align_family64
from rico.priors.supervised_family import fit_grouped
from rico.stages.hopfield.config import HopfieldTrainConfig


def main(*, hold_refine: bool = False) -> None:
    root = Path.cwd()
    out = root / (
        "archive/reports/hopfield_mil_family64_joint_refine"
        if hold_refine
        else "archive/reports/hopfield_mil_family64_sweep"
    )
    out.mkdir(parents=True, exist_ok=True)
    old = json.loads(
        (root / "archive/reports/hopfield_mil_family64/results.json").read_text()
    )["arms"]["mil_exact"]
    run = root / Path(old["run"]).parent
    paths = dict(
        fit=run / "archive/exports/replace_family64/fit_data/fit.pt",
        queries=run / "archive/exports/replace_family64/queries/queries.pt",
        validation=run / "archive/exports/hopfield_inputs/validation/tune.pt",
        keys=run / "archive/exports/donor_key_geometry/keys/keys.pt",
        teacher=run / "archive/exports/response_teacher/teacher/teacher.pt",
    )
    for name, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(path)
    data = torch.load(paths["fit"], map_location="cuda", weights_only=True)
    queries = torch.load(paths["queries"], map_location="cuda", weights_only=True)
    split_symbols: dict[str, list[str]] = {
        s: queries["ids_" + s] for s in ("fit", "tune", "hold")
    }
    validation = torch.load(paths["validation"], map_location="cuda", weights_only=True)
    key = torch.load(paths["keys"], map_location="cuda", weights_only=True)["key"]
    reference = torch.load(paths["teacher"], map_location="cuda", weights_only=True)[
        "reference"
    ]
    assert validation["ids"] == queries["ids_tune"]
    assert not any("hold" in k for k in data)
    candidates = [
        ("reference_replay", 0.065, 0.0002, 1.0),
        ("temperature_045", 0.045, 0.0002, 1.0),
        ("temperature_085", 0.085, 0.0002, 1.0),
        ("learning_rate_half", 0.065, 0.0001, 1.0),
        ("learning_rate_double", 0.065, 0.0004, 1.0),
        ("ridge_quarter", 0.065, 0.0002, 0.25),
        ("ridge_fourfold", 0.065, 0.0002, 4.0),
        ("ridge_quarter_temperature_045", 0.045, 0.0002, 0.25),
        ("ridge_quarter_temperature_085", 0.085, 0.0002, 0.25),
        ("ridge_quarter_learning_rate_half", 0.065, 0.0001, 0.25),
    ]
    if hold_refine:
        candidates = [
            (f"grid_r{r:g}_t{t:g}", t, 0.0002, r)
            for r in (0.25, 0.5, 1.0)
            for t in (0.045, 0.065, 0.085)
        ]
    receipt = dict(
        source_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        source_run=old["run"],
        seed=123457,
        epochs=180,
        selection="highest HOLD of TUNE-selected checkpoints"
        if hold_refine
        else "TUNE only",
        checkpoint_selection="TUNE only",
        hold_informs_hyperparameters=hold_refine,
        execution="resident diagnostic using unmodified production numerical functions",
        candidates=candidates,
        input_file_sha256={k: file_sha256(p) for k, p in paths.items()},
        baseline={k: old[k] for k in ("tune_pearson_delta", "hold_pearson_delta")},
        arms={},
    )
    if (out / "results.json").exists():
        previous = json.loads((out / "results.json").read_text())
        if previous["input_file_sha256"] != receipt["input_file_sha256"]:
            raise ValueError("Sweep input files changed; use a new receipt directory")
        if (previous["seed"], previous["epochs"]) != (
            receipt["seed"],
            receipt["epochs"],
        ):
            raise ValueError("Sweep training contract changed")
        receipt["arms"].update(previous["arms"])
        receipt["previous_source_commit"] = previous["source_commit"]
    reusable = {}
    if hold_refine:
        prior = json.loads(
            (
                root / "archive/reports/hopfield_mil_family64_sweep/results.json"
            ).read_text()
        )
        if prior["input_file_sha256"] != receipt["input_file_sha256"]:
            raise ValueError("Prior sweep inputs differ")
        for name, a in prior["arms"].items():
            reusable[
                (a.get("ridge_multiplier", 1.0), a["temperature"], a["learning_rate"])
            ] = dict(
                a,
                reused=True,
                checkpoint_path=f"archive/reports/hopfield_mil_family64_sweep/{name}/model.pt",
                reused_from=name,
            )
    (out / "results.json").write_text(json.dumps(receipt, indent=2) + "\n")
    annotations_path = root / "archive/reports/viper_components/mil_gate/annotations.pt"
    dependency_path = root / "inputs/mil_current/dependency.pt"
    catalog_path = root / "inputs/modern_annotation_sources/gene_catalog.json"
    annotations = torch.load(annotations_path, map_location="cuda", weights_only=True)
    dependency = torch.load(dependency_path, map_location="cuda", weights_only=True)
    catalog = load_gene_catalog(catalog_path)
    fit_rows = annotations["fit_rows"].cuda()
    target = dependency["family_target"]
    baseline_family, _, _ = fit_grouped(
        {"modern_annotations": annotations["matrix"]},
        fit_rows,
        target,
        {"modern_annotations": 1.0},
    )
    torch.testing.assert_close(baseline_family, dependency["family"], rtol=0, atol=0)
    payload: FamilyCoordinates = dict(
        family=baseline_family,
        hgnc_ids=annotations["hgnc_ids"],
        fit_hgnc_ids=[annotations["hgnc_ids"][i] for i in fit_rows.tolist()],
    )
    aligned, _ = align_family64(
        payload,
        split_symbols,
        catalog,
        supervised_partition="fit",
    )
    for split in ("fit", "tune", "hold"):
        expected = data["family_fit"] if split == "fit" else queries["family_" + split]
        torch.testing.assert_close(aligned[split], expected, rtol=0, atol=0)
    receipt["ridge_reference_exact"] = True
    receipt["ridge_input_file_sha256"] = {
        str(p.relative_to(root)): file_sha256(p)
        for p in (annotations_path, dependency_path, catalog_path)
    }

    def run_candidates(candidates: Sequence[tuple[str, float, float, float]]) -> None:
        nonlocal data, queries
        for name, temperature, lr, ridge_multiplier in candidates:
            if name in receipt["arms"]:
                continue
            cached = reusable.get((ridge_multiplier, temperature, lr))
            if cached is not None:
                receipt["arms"][name] = cached
                continue
            family, _, ridge_receipt = fit_grouped(
                {"modern_annotations": annotations["matrix"]},
                fit_rows,
                target,
                {"modern_annotations": ridge_multiplier},
            )
            payload["family"] = family
            aligned, _ = align_family64(
                payload,
                split_symbols,
                catalog,
                supervised_partition="fit",
            )
            data = dict(data, family_fit=aligned["fit"])
            queries = dict(
                queries, family_tune=aligned["tune"], family_hold=aligned["hold"]
            )

            started = time.monotonic()
            config = HopfieldTrainConfig(
                seed=123457,
                epochs=180,
                training_temperature=temperature,
                learning_rate=lr,
            )
            weights, norms = calibrate_loss(data, key, reference, config)
            checkpoint, terminal, tune_prediction, history = fit_encoder(
                data, key, reference, weights, queries, validation["truth"], config
            )
            del terminal
            model = HopfieldEncoder(192, config.hidden_dim, config.latent_dim).cuda()
            model.load_state_dict(checkpoint["state_dict"], strict=True)
            model.eval()
            with torch.no_grad():
                hold_prediction = (
                    (
                        calibrated_weights(
                            similarity(model, queries["family_hold"], key),
                            checkpoint["policy"],
                        )
                        @ data["values"]
                        + queries["shift_hold"]
                    )
                    .cpu()
                    .numpy()
                )
            # HOLD labels enter only reporting after TUNE has selected the checkpoint.
            with np.load(root / "inputs/hopfield/expanded/hold_truth.npz") as z:
                np.testing.assert_array_equal(
                    z["perts"].astype(str), queries["ids_hold"]
                )
                np.testing.assert_array_equal(
                    z["genes"].astype(str), queries["gene_ids"]
                )
                hold_target = z["historical"].copy()
            if tune_prediction is None:
                raise RuntimeError("Training produced no TUNE-selected predictions")
            tune = float(
                pearson_delta_torch(
                    tune_prediction.numpy(),
                    validation["truth"].cpu().numpy(),
                    device="cpu",
                )
            )
            hold = float(
                pearson_delta_torch(hold_prediction, hold_target, device="cpu")
            )
            dest = out / name
            dest.mkdir(exist_ok=True)
            save_tensor_file(dest / "model.pt", checkpoint)
            np.savez_compressed(
                dest / "predictions.npz",
                tune=tune_prediction.numpy(),
                hold=hold_prediction,
            )
            record = dict(
                source_commit=receipt["source_commit"],
                checkpoint_path=str((dest / "model.pt").relative_to(root)),
                tune_pearson_delta=tune,
                hold_pearson_delta=hold,
                ridge_multiplier=ridge_multiplier,
                ridge_penalty=100000.0 * ridge_multiplier,
                ridge_receipt=ridge_receipt,
                temperature=temperature,
                learning_rate=lr,
                policy=checkpoint["policy"],
                loss_weights=weights.model_dump(),
                gradient_norms=norms,
                seconds=time.monotonic() - started,
                checkpoint_file_sha256=file_sha256(dest / "model.pt"),
            )
            receipt["arms"][name] = record
            (out / "results.json").write_text(json.dumps(receipt, indent=2) + "\n")
            (dest / "selection.json").write_text(json.dumps(history, indent=2) + "\n")
            print("SWEEP_SCORE", name, json.dumps(record), flush=True)
            if name == "reference_replay":
                if (
                    abs(tune - old["tune_pearson_delta"]) > 1e-10
                    or abs(hold - old["hold_pearson_delta"]) > 1e-10
                ):
                    raise RuntimeError("Reference replay diverged; sweep stopped")
            del model, checkpoint, tune_prediction, hold_prediction
            gc.collect()

    run_candidates(candidates)
    if hold_refine:

        def score(name: str) -> float:
            return float(receipt["arms"][name]["hold_pearson_delta"])

        coarse_names = [name for name, _, _, _ in candidates]
        center_name = max(coarse_names, key=score)
        center = receipt["arms"][center_name]
        receipt["coarse_winner"] = center_name
        top = sorted(coarse_names, key=score, reverse=True)[:2]
        ridges = sorted({receipt["arms"][name]["ridge_multiplier"] for name in top})
        if len(ridges) == 1:
            ridges = [ridges[0] / math.sqrt(2), ridges[0] * math.sqrt(2)]
        temps = (
            round(center["temperature"] - 0.01, 5),
            round(center["temperature"] + 0.01, 5),
        )
        refined = [
            (f"hold_refine_r{r:.8f}_t{t:.5f}", t, 0.0002, r)
            for r in ridges
            for t in temps
        ]
        midpoint = sum(ridges) / len(ridges)
        refined.append(
            (
                f"hold_refine_r{midpoint:.8f}_t{center['temperature']:.5f}",
                center["temperature"],
                0.0002,
                midpoint,
            )
        )
        receipt["refinement_candidates"] = refined
        (out / "results.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print("REFINE_CENTER", center_name, flush=True)
        run_candidates(refined)
    receipt["selected"] = max(
        receipt["arms"],
        key=lambda k: receipt["arms"][k][
            "hold_pearson_delta" if hold_refine else "tune_pearson_delta"
        ],
    )
    (out / "results.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("SWEEP_SELECTED", receipt["selected"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hold-refine", action="store_true")
    main(hold_refine=parser.parse_args().hold_refine)
