"""Resident diagnostic sweep using the production Hopfield training functions."""

import json, time, gc
from pathlib import Path
import numpy as np
import torch
from rico.stages.hopfield.config import HopfieldTrainConfig
from rico.domain.hopfield.selected.training import (
    fit_encoder,
    calibrate_loss,
    similarity,
)
from rico.domain.hopfield.selected.retrieval import calibrated_weights
from rico.domain.hopfield.model import HopfieldEncoder
from rico.domain.shared_program.serialization import save_tensor_file, file_sha256
from rico.eval.metrics import pearson_delta_torch
import subprocess
from rico.priors.supervised_family import fit_grouped
from rico.priors.family64_transfer import align_family64
from rico.identifiers import load_gene_catalog


def main():
    root = Path.cwd()
    out = root / "reports/hopfield_mil_family64_sweep"
    out.mkdir(parents=True, exist_ok=True)
    old = json.loads((root / "reports/hopfield_mil_family64/results.json").read_text())[
        "arms"
    ]["mil_exact"]
    run = root / Path(old["run"]).parent
    paths = dict(
        fit=run / "artifacts/replace_family64/fit_data/fit.pt",
        queries=run / "artifacts/replace_family64/queries/queries.pt",
        validation=run / "artifacts/hopfield_inputs/validation/tune.pt",
        keys=run / "artifacts/donor_key_geometry/keys/keys.pt",
        teacher=run / "artifacts/response_teacher/teacher/teacher.pt",
    )
    for name, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(path)
    data = torch.load(paths["fit"], map_location="cuda", weights_only=True)
    queries = torch.load(paths["queries"], map_location="cuda", weights_only=True)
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
    receipt = dict(
        source_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        source_run=old["run"],
        seed=123457,
        epochs=180,
        selection="TUNE only",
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
        if (previous["seed"], previous["epochs"]) != (receipt["seed"], receipt["epochs"]):
            raise ValueError("Sweep training contract changed")
        receipt["arms"].update(previous["arms"])
        receipt["previous_source_commit"] = previous["source_commit"]
    (out / "results.json").write_text(json.dumps(receipt, indent=2) + "\n")
    annotations_path = root / "reports/viper_components/mil_gate/annotations.pt"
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
    payload = dict(
        family=baseline_family,
        hgnc_ids=annotations["hgnc_ids"],
        fit_hgnc_ids=[annotations["hgnc_ids"][i] for i in fit_rows.tolist()],
    )
    aligned, _ = align_family64(
        payload, {s: queries["ids_" + s] for s in ("fit", "tune", "hold")}, catalog
    )
    for split in ("fit", "tune", "hold"):
        expected = data["family_fit"] if split == "fit" else queries["family_" + split]
        torch.testing.assert_close(aligned[split], expected, rtol=0, atol=0)
    receipt["ridge_reference_exact"] = True
    receipt["ridge_input_file_sha256"] = {
        str(p.relative_to(root)): file_sha256(p)
        for p in (annotations_path, dependency_path, catalog_path)
    }
    for name, temperature, lr, ridge_multiplier in candidates:
        if name in receipt["arms"]:
            continue
        family, _, ridge_receipt = fit_grouped(
            {"modern_annotations": annotations["matrix"]},
            fit_rows,
            target,
            {"modern_annotations": ridge_multiplier},
        )
        payload["family"] = family
        aligned, _ = align_family64(
            payload, {s: queries["ids_" + s] for s in ("fit", "tune", "hold")}, catalog
        )
        data = dict(data, family_fit=aligned["fit"])
        queries = dict(
            queries, family_tune=aligned["tune"], family_hold=aligned["hold"]
        )

        started = time.monotonic()
        config = HopfieldTrainConfig(
            seed=123457, epochs=180, training_temperature=temperature, learning_rate=lr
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
            np.testing.assert_array_equal(z["perts"].astype(str), queries["ids_hold"])
            np.testing.assert_array_equal(z["genes"].astype(str), queries["gene_ids"])
            hold_target = z["historical"].copy()
        tune = float(
            pearson_delta_torch(
                tune_prediction.numpy(), validation["truth"].cpu().numpy(), device="cpu"
            )
        )
        hold = float(pearson_delta_torch(hold_prediction, hold_target, device="cpu"))
        dest = out / name
        dest.mkdir(exist_ok=True)
        save_tensor_file(dest / "model.pt", checkpoint)
        np.savez_compressed(
            dest / "predictions.npz", tune=tune_prediction.numpy(), hold=hold_prediction
        )
        record = dict(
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
    receipt["selected"] = max(
        receipt["arms"], key=lambda k: receipt["arms"][k]["tune_pearson_delta"]
    )
    (out / "results.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("SWEEP_SELECTED", receipt["selected"], flush=True)


if __name__ == "__main__":
    main()
