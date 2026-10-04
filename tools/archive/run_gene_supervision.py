"""Direct biological gene supervision experiment: local scores/checkpoints, no cloud transport."""

import argparse
import contextlib
import fcntl
import gc
import json
import os
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from rico.commands.run_architecture_suite import paired, pearson_rows, write
from rico.domain.shared_program.architecture import Architecture
from rico.domain.shared_program.inputs import (
    load_response_data,
    load_tensor_input,
    read_manifest,
)
from rico.domain.shared_program.model import construct_model, predict_split
from rico.domain.shared_program.serialization import (
    file_sha256,
    save_tensor_file,
    seed_all,
)
from rico.domain.shared_program.teacher import ResidentCellPool
from rico.domain.shared_program.training import TrainingRecipe, train
from rico.eval.metrics import pearson_delta_torch

BIO_SHA = "d4263b54c9139b2e794034ac8593c1ba7c4d3f05c51e6509af38af52576d24df"
RESPONSE_SHA = "0dca1d6578c3729bd108ed7cf4dbe25491ace13dc72cc28e927b3f984be7734d"
HOLD_SHA = "45a35f2e375f70edfa5ad166598de58ff0d37c54e859f91cdc36174bf4e33fe8"
BASE = Path("archive/reports/direct_mil_gap/regulatory_priors/architecture_cleanup")


def paths(source, freeze_annotations=False, ridge_alpha=0.01, annotation_mode="graph"):
    if annotation_mode == "flat":
        return Path("inputs/unified"), BASE / (
            "flat_annotation_"
            + source
            + "_a"
            + format(ridge_alpha, "g").replace(".", "p")
            + "_20261004_s123464"
        )
    if ridge_alpha != 0.01:
        return Path("inputs/unified"), BASE / (
            "gene_ridge_"
            + format(ridge_alpha, "g").replace(".", "p")
            + "_"
            + source
            + "_20261004_s123464"
        )
    return Path("inputs/unified"), BASE / (
        ("frozen_annotation_" if freeze_annotations else "gene_supervision_")
        + source
        + "_20261004_s123464"
    )


def run(source, freeze_annotations=False, ridge_alpha=0.01, annotation_mode="graph"):
    folder, out = paths(source, freeze_annotations, ridge_alpha, annotation_mode)
    started = time.monotonic()
    lock = (out / "controller.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (out / "result.json").exists():
        raise RuntimeError("Completed scores exist")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    gate = json.loads((out / "cuda_gate.json").read_text())
    assert gate["passed"] and gate["commit"] == commit
    assert (
        gate["annotation_frozen"] == freeze_annotations
        and gate.get("gene_ridge_alpha", 0.01) == ridge_alpha
    )
    assert gate.get("annotation_mode", "graph") == annotation_mode
    manifest = read_manifest(folder / "manifest.json")
    data = load_response_data(folder / "response_data.pt", manifest)
    state = load_tensor_input("dependency", folder / "dependency.pt", manifest)
    pool = ResidentCellPool(
        **load_tensor_input("cell_pool", folder / "cell_pool.pt", manifest)
    )
    assert (
        file_sha256(folder / "tune_truth.npz")
        == manifest["files"]["tune_truth"]["sha256"]
    )
    with np.load(folder / "tune_truth.npz", allow_pickle=False) as truth:
        np.testing.assert_array_equal(
            truth["perts"].astype(str), data.perturbations["tune"]
        )
        data.tune_truth = torch.as_tensor(truth["historical"], device="cuda")
    reference = json.loads(
        Path("archive/references/baseline/training.json").read_text()
    )
    baseline = json.loads(Path("archive/references/baseline/training.json").read_text())
    recipe = TrainingRecipe(
        seed=123464,
        architecture=Architecture(
            ag_context="affine",
            unified_width=176,
            proxy_mode="fixed",
            annotation_trainable=not freeze_annotations,
            annotation_mode=annotation_mode,
        ),
        gene_supervision=source,
        gene_ridge_alpha=ridge_alpha,
        reference_curve=tuple(
            r["metrics"]["pearson_delta"] for r in reference["history"]
        ),
    )
    write(out / "config.json", asdict(recipe))
    write(
        out / "runtime.json",
        dict(
            commit=commit,
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(),
            input_manifest_sha256=file_sha256(folder / "manifest.json"),
            execution_mode="direct_domain_train_local_checkpoint_no_cloud",
            native_viper_stage_verification=False,
            independent_confirmation=False,
        ),
    )
    latest = {}
    best = -float("inf")
    curve = []

    def score(prediction, target, epoch):
        latest["prediction"] = prediction.cpu().numpy()
        return pearson_delta_torch(prediction, target, device="cpu")

    def accept(payload):
        save_tensor_file(
            out / "model.pt",
            dict(payload, input_manifest_sha256=file_sha256(folder / "manifest.json")),
        )
        np.savez_compressed(
            out / "tune_predictions.npz",
            prediction=latest["prediction"],
            target=data.tune_truth.cpu().numpy(),
            perts=np.asarray(data.perturbations["tune"]),
            genes=np.asarray(data.gene_ids),
            split="tune",
        )

    def progress(row):
        nonlocal best
        curve.append(row)
        value = row["metrics"]["pearson_delta"]
        best = max(best, value)
        losses = row["losses"]
        diagnostics = f" direct_FIT_MSE={row['gene_probe']['fit_mse']:.6f} direct_TUNE_PD={row['gene_probe']['tune_PD']:.9f} lambda={row['gene_supervision']['applied_weight']:.6g}"
        line = (
            f"{source} pass {row['epoch']:02d}: TUNE={value:.9f} best={best:.9f} delta_best_vs_baseline={best - reference['selection']['value']:+.9f} pass={row['pass_seconds']:.1f}s elapsed={time.monotonic() - started:.0f}s"
            + diagnostics
        )
        print(line, flush=True)
        write(
            out / "progress.json",
            dict(
                source=source,
                history=curve,
                best_tune=best,
                elapsed_seconds=time.monotonic() - started,
            ),
        )
        if os.environ.get("GITHUB_STEP_SUMMARY"):
            with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as handle:
                handle.write(line + "  \n")

    def teacher_progress(row):
        if row["epoch"] == 1 or row["epoch"] % 5 == 0:
            print(
                f"{source} teacher {row['epoch']}/25: loss={sum(row['losses'].values()):.6f} elapsed={time.monotonic() - started:.0f}s",
                flush=True,
            )

    print(
        f"START {source}: alpha={ridge_alpha}; seed=123464; matched reference TUNE={reference['selection']['value']:.9f}; baseline TUNE={baseline['selection']['value']:.9f}; Viper disabled for this sprint",
        flush=True,
    )
    record, snapshot = train(
        data,
        state,
        pool,
        recipe,
        score=score,
        accept=accept,
        progress=progress,
        teacher_progress=teacher_progress,
    )
    write(out / "training.json", record)
    del snapshot, state, pool
    gc.collect()
    torch.cuda.empty_cache()
    n = min(len(record["teacher_history"]), len(reference["teacher_history"]))
    assert (
        record["teacher_initial_sha256"] == reference["teacher_initial_sha256"]
        and record["teacher_history"][:n] == reference["teacher_history"][:n]
    ), "Teacher trajectory changed"
    print(
        f"{source}: selected pass {record['selected_epoch']} / {record['completed_passes']}; TUNE={record['selection']['value']:.9f}; {record['termination']}; evaluating HOLD",
        flush=True,
    )
    saved = torch.load(out / "model.pt", map_location="cuda", weights_only=True)
    seed_all(saved["seed"])
    env = data.environment(saved["dependency"])
    model, _ = construct_model(
        data,
        env,
        saved["seed"],
        saved["program_rank"],
        saved["propagation_depth"],
        Architecture(**saved["architecture"]),
    )
    model.load_state_dict(saved["model"], strict=True)
    prediction = predict_split(model, env, "hold").cpu().numpy()
    assert file_sha256(folder / "hold_truth.npz") == HOLD_SHA
    with np.load(folder / "hold_truth.npz", allow_pickle=False) as truth:
        perts = np.asarray(data.perturbations["hold"]).astype(str)
        np.testing.assert_array_equal(perts, truth["perts"].astype(str))
        target = truth["historical"]
        for key in ("genes", "response_gene_ids"):
            if key in truth:
                np.testing.assert_array_equal(
                    np.asarray(data.gene_ids).astype(str), truth[key].astype(str)
                )
        np.savez_compressed(
            out / "hold_predictions.npz",
            prediction=prediction,
            target=target,
            perts=perts,
            genes=np.asarray(data.gene_ids).astype(str),
            split="hold",
        )
    hold = float(pearson_rows(prediction, target).mean())
    scores = dict(
        source=source,
        tune=record["selection"]["value"],
        hold=hold,
        selected_epoch=record["selected_epoch"],
        completed_passes=record["completed_passes"],
        termination=record["termination"],
        seconds_to_scores=time.monotonic() - started,
        peak_gpu_bytes=torch.cuda.max_memory_allocated(),
    )
    write(out / "scores.json", scores)
    print(
        f"SCORES {source}: TUNE={scores['tune']:.9f} HOLD={hold:.9f} selected_pass={scores['selected_epoch']} time={scores['seconds_to_scores']:.0f}s",
        flush=True,
    )
    comparisons = {
        ref: {
            split: paired(
                Path("archive/references") / ref / (split + "_predictions.npz"),
                out / (split + "_predictions.npz"),
            )
            for split in ("tune", "hold")
        }
        for ref in ("baseline", "unified176")
    }
    result = dict(
        scores,
        commit=commit,
        config=asdict(recipe),
        comparisons=comparisons,
        teacher_trajectory_identical=True,
        teacher_common_epochs=n,
        HOLD_used_for_selection=False,
        independent_confirmation=False,
        native_viper_stage_verification=False,
        execution_mode="direct_domain_train_local_checkpoint_no_cloud",
        artifacts_cloud_verified=False,
    )
    write(out / "result.json", result)
    for ref, comparison in comparisons.items():
        print(
            f"{source} vs {ref}: delta TUNE={comparison['tune']['delta']:+.9f}; delta HOLD={comparison['hold']['delta']:+.9f}",
            flush=True,
        )
    print(
        f"{source}: local checkpoint and predictions saved; cloud publication skipped",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=("control", "direct"), required=True)
    p.add_argument("--freeze-annotations", action="store_true")
    p.add_argument("--ridge-alpha", type=float, choices=(0.01, 0.1, 1.0), default=0.01)
    p.add_argument("--annotation-mode", choices=("graph", "flat"), default="graph")
    args = p.parse_args()
    run(args.arm, args.freeze_annotations, args.ridge_alpha, args.annotation_mode)
