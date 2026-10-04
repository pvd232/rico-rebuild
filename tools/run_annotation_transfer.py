"""Matched annotation transfer: scores first; a single deferred publication phase."""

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


def paths(source):
    return Path("inputs") / (source + "_graph_transfer"), BASE / (
        source + "_graph_transfer_20261004_s123464"
    )


def prepare(source):
    folder, out = paths(source)
    folder.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    removal = Path("inputs/removal")
    manifest = read_manifest(removal / "manifest.json")
    assert manifest["files"]["response_data"]["sha256"] == RESPONSE_SHA
    bio_path = Path("inputs/annotation_sources/biological_inputs.pt")
    receipt = json.loads(bio_path.with_suffix(".receipt.json").read_text())
    assert file_sha256(bio_path) == receipt["biological_inputs_sha256"] == BIO_SHA
    assert receipt["response_data_sha256"] == RESPONSE_SHA
    bio = torch.load(bio_path, map_location="cpu", weights_only=True)
    state = load_tensor_input(
        "dependency", removal / "dependency.pt", manifest, device="cpu"
    )
    assert (
        "student_family" in state
        and "keys" not in state
        and "biological_inputs" not in state
    )
    membership = bio["memberships"][source]
    values = membership["values"]
    expected = receipt["coverage"][source]
    assert (
        values.shape[1] == expected["terms"]
        and int(values.sum()) == expected["incidences"]
    )
    assert int((values.sum(1) > 0).sum()) == expected["covered_genes"]
    state["graph_annotation_inputs"] = dict(
        schema_version=1,
        source=source,
        values=values,
        terms=membership["terms"],
        gene_hgnc_ids=bio["gene_hgnc_ids"],
        catalog_to_gene=bio["catalog_to_gene"],
        biological_inputs_sha256=BIO_SHA,
    )
    save_tensor_file(folder / "dependency.pt", state)
    for name in (
        "response_data.pt",
        "cell_pool.pt",
        "tune_truth.npz",
        "hold_truth.npz",
    ):
        target = folder / name
        if not target.exists():
            os.link(removal / name, target)
    manifest["files"]["dependency"] = dict(
        manifest["files"]["dependency"], sha256=file_sha256(folder / "dependency.pt")
    )
    if "bytes" in manifest["files"]["dependency"]:
        manifest["files"]["dependency"]["bytes"] = (
            (folder / "dependency.pt").stat().st_size
        )
    lineage = dict(
        source=source,
        biological_inputs_sha256=BIO_SHA,
        coverage=expected,
        removal_dependency_sha256=file_sha256(removal / "dependency.pt"),
        route="mean normalized annotation-node embedding messages into response heterograph seeds",
        scope="Direct UniProt GO terms without ancestor expansion or HGNC gene groups; distinct representation from prepared student features.",
        teacher_control_proxy_noise_unchanged=True,
    )
    manifest["graph_annotation_transfer"] = lineage
    write(folder / "manifest.json", manifest)
    write(out / "preparation.json", lineage)
    print(
        f"PREPARED {source}: {expected['terms']} terms, {expected['covered_genes']} genes, {expected['incidences']} memberships",
        flush=True,
    )


def publish(source):
    # Instantiated only after both selected-checkpoint scores have been persisted.
    from viper._cloud import GcsRepository, ViperCloudDestination
    from viper.cloud import ViperCloud

    folder, out = paths(source)
    root = Path.cwd()
    result = json.loads((out / "result.json").read_text())
    assert "tune" in result and "hold" in result and (out / "scores.json").is_file()
    print(f"{source}: scores ready; preserving artifacts", flush=True)
    with (
        (out / "upload.log").open("a") as log,
        contextlib.redirect_stdout(log),
        contextlib.redirect_stderr(log),
    ):
        cloud = ViperCloud(
            root,
            GcsRepository(bucket="mantra-mlfg-prod-uscentral1-8e7a", prefix="viper"),
        )
        destination = ViperCloudDestination(owner="pvd232", workspace="rico_rebuild")
        files = {
            str(p): root / p
            for directory in (
                folder,
                out,
                Path("archive/references"),
                Path("inputs/annotation_sources"),
            )
            for p in directory.rglob("*")
            if p.is_file()
            and p.suffix in (".pt", ".npz", ".json", ".md")
            and p.name != "cloud_refs.json"
        }
        refs = cloud.resolved_files(destination, files)
        for ref in refs.values():
            cloud.verify_file(ref)
        write(
            out / "cloud_refs.json",
            {k: v.model_dump(mode="json") for k, v in refs.items()},
        )
        result["artifacts_cloud_verified"] = True
        write(out / "result.json", result)
        receipts = cloud.resolved_files(
            destination,
            {str(out / n): root / out / n for n in ("result.json", "cloud_refs.json")},
        )
        for ref in receipts.values():
            cloud.verify_file(ref)
        write(
            out / "publication.json",
            {k: v.model_dump(mode="json") for k, v in receipts.items()},
        )
    print(
        f"{source}: artifacts verified; TUNE={result['tune']:.9f} HOLD={result['hold']:.9f}",
        flush=True,
    )


def run(source):
    folder, out = paths(source)
    started = time.monotonic()
    lock = (out / "controller.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (out / "result.json").exists():
        raise RuntimeError(
            "Completed scores exist; use --phase publish to retry preservation"
        )
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    gate = json.loads((out / "cuda_gate.json").read_text())
    assert gate["passed"] and gate["commit"] == commit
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
    reference = json.loads(Path("archive/references/removal/training.json").read_text())
    baseline = json.loads(Path("archive/references/baseline/training.json").read_text())
    recipe = TrainingRecipe(
        seed=123464,
        architecture=Architecture(ag_context="affine", graph_annotation=source),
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
            execution_mode="direct_domain_train_then_vipercloud_publish",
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
        line = f"{source} pass {row['epoch']:02d}: TUNE={value:.9f} best={best:.9f} delta_best_vs_removal={best - reference['selection']['value']:+.9f} pass={row['pass_seconds']:.1f}s elapsed={time.monotonic() - started:.0f}s"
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
        f"START {source}: seed=123464; removal reference TUNE={reference['selection']['value']:.9f}; baseline TUNE={baseline['selection']['value']:.9f}; uploads deferred",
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
    save_tensor_file(out / "snapshot.pt", snapshot)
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
        for ref in ("removal", "baseline")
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
        execution_mode="direct_domain_train_then_vipercloud_publish",
        artifacts_cloud_verified=False,
    )
    write(out / "result.json", result)
    for ref, comparison in comparisons.items():
        print(
            f"{source} vs {ref}: delta TUNE={comparison['tune']['delta']:+.9f}; delta HOLD={comparison['hold']['delta']:+.9f}",
            flush=True,
        )
    publish(source)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=("go", "gene_family"), required=True)
    p.add_argument("--phase", choices=("prepare", "run", "publish"), required=True)
    args = p.parse_args()
    globals()[args.phase](args.source)
