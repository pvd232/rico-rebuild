"""Authenticate frozen presets and select a bounded original-split readout on TUNE."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
import torch
from viper.gcs import GcsProvider
from viper.references import GcsStageResultSnapshotRef

from rico.domain.asymmetric_hopfield import views
from rico.domain.hopfield.model import HopfieldEncoder, configure_reproducible_torch
from rico.research.architecture_sweep.io import publish, read, sha, write
from rico.research.response_objective.prediction_loss import KEY_SOURCE
from rico.research.response_objective.ranking_reversal import correlation
from rico.research.response_objective.retrieval import calibrated_weights
from rico.research.response_objective.study import predict

CONFIG = Path("configs/frozen_asymmetric_hopfield_split_presets_2026-09-27.json")
CONFIG_SHA = "6c0520e2fc1f25f8cf7b0115551ca9713d8fe4943c2ee29d79e3d57018e2345f"
PARENT = Path(
    "provenance/response_objective/paired_finishing_pass/results/cloud_snapshot.ref.json"
)
CACHE = Path(
    os.environ.get(
        "RICO_PARENT_CACHE",
        "/home/machina/rico-controlstate-stopping-experiment/response_objective/36343324983",
    )
)
DEVICE = torch.device(os.environ.get("RICO_DEVICE", "mps"))
REPLAY_ATOL = 2e-6 if DEVICE.type == "mps" else 1e-12
TEMPERATURES = (0.045, 0.050, 0.0525, 0.055, 0.0575, 0.060, 0.065)
TOPKS = (400, 600, 800, 960, 1200, 1427)


def context(out):
    """Require the exact frozen receipt and cloud snapshot."""
    if sha(CONFIG) != CONFIG_SHA:
        raise ValueError("Authoritative receipt hash mismatch")
    cfg, parent = read(CONFIG), read(PARENT)
    assert cfg["model_snapshot"] == parent["snapshot"]
    assert parent["all_cloud_files_verified"]
    snapshot = GcsStageResultSnapshotRef(**parent["snapshot"])
    return cfg, parent, GcsProvider(out, snapshot.bucket), snapshot


def local_path(out, parent, item):
    """Resolve only an authenticated local file, otherwise the isolated restored cache."""
    rel = Path(item["path"]).relative_to(parent["model_prefix"])
    cached = CACHE / rel
    if cached.is_file() and sha(cached) == item["sha256"]:
        return cached
    restored = out.parent / (out.name + "_restored") / rel
    if restored.is_file() and sha(restored) == item["sha256"]:
        return restored
    raise ValueError("Artifact not restored: " + item["path"])


def authenticate(out, parent, provider, snapshot, item, download=False):
    """Authenticate cloud metadata and actual bytes for every referenced artifact."""
    manifest = {f["path"]: f for f in parent["files"]}
    assert item == manifest[item["path"]]
    # fetch() checks the sealed cloud manifest and payload hash in one download.
    print("AUTHENTICATING", item["path"], item["bytes"], flush=True)
    try:
        path = local_path(out, parent, item)
    except ValueError:
        download = True
        path = (
            out.parent
            / (out.name + "_restored")
            / Path(item["path"]).relative_to(parent["model_prefix"])
        )
    if download:
        blob = provider.fetch(provider.file_ref(snapshot, item["path"]))
        if (
            hashlib.sha256(blob).hexdigest() != item["sha256"]
            or len(blob) != item["bytes"]
        ):
            raise ValueError("Cloud download failed recorded SHA256/size")
        path.parent.mkdir(parents=True, exist_ok=True)
        # A verified existing cache is never overwritten.
        if not path.exists():
            path.write_bytes(blob)
    assert sha(path) == item["sha256"] and path.stat().st_size == item["bytes"]
    return path


def restored_data(out, cfg, parent, split):
    """Load saved keys and transforms; no SVD, fitting, calibration or bind() call."""
    preset = cfg["presets"][split]
    assert preset["candidate"]["name"] == "training_warmer"
    assert preset["candidate"]["donor_family_scale"] == 0
    assert preset["candidate"]["key_geometry"] == "decoded_white"
    assert preset["shift_scale"] == 1.0
    folder = local_path(out, parent, preset["data"]).parent
    spec = read(folder / "spec.json")
    assert sha(folder / "data.pt") == spec["dataset_sha256"]
    data = torch.load(folder / "data.pt", map_location="cpu", weights_only=True)
    for name, value in data.items():
        if isinstance(value, torch.Tensor):
            data[name] = value.to(DEVICE)
    with np.load(
        local_path(out, parent, preset["key_transform"]), allow_pickle=False
    ) as z:
        # Apply the saved FIT transform; never refit its SVD, mean or scale.
        coefficients = data["coefficient_fit"].cpu().numpy()
        projected = (coefficients @ z["metric_map"]) @ z["projection"]
        saved_key = (0.25 * (0.8 * (projected - z["mean"]) / z["scale"])).astype(
            np.float32
        )
        assert saved_key.shape == (len(data["ids_fit"]), 64)
        assert np.isfinite(saved_key).all()
        assert {"metric_map", "projection", "mean", "scale"} <= set(z.files)
    data["keys"] = {KEY_SOURCE: torch.from_numpy(saved_key).to(DEVICE)}
    data["donor_family_fit"] = torch.zeros_like(data["family_fit"])
    assert [len(data["ids_" + s]) for s in ("fit", "tune", "hold")] == cfg["counts"][
        split
    ]
    assert "truth_hold" not in data
    return data


def load_model(out, parent, preset, ref):
    """Restore checkpoint, loss coefficients and inference policy without modification."""
    configure_reproducible_torch(ref["seed"], DEVICE, fast_cuda=False)
    cp = torch.load(
        local_path(out, parent, ref["checkpoint"]),
        map_location="cpu",
        weights_only=True,
    )
    assert cp["policy"] == ref["policy"]
    assert cp["loss_weights"] == preset["loss_weights"]
    assert cp["training_settings"] == preset["candidate"]["settings"]
    model = HopfieldEncoder(192, 384, 128).to(DEVICE).eval()
    model.load_state_dict(cp["state_dict"])
    return model


def score_array(prediction, truth):
    """Use the existing float64 global-control Pearson-delta evaluator."""
    return float(correlation(prediction, truth).mean())


@torch.no_grad()
def restore(out):
    """Replay both splits and bound cross-device numerical drift before tuning."""
    out.mkdir(parents=True, exist_ok=True)
    if (out / "restoration.json").exists():
        raise ValueError("Completed restoration already exists")
    cfg, parent, provider, snapshot = context(out)
    manifest = {f["path"]: f for f in parent["files"]}
    records, authenticated = [], []
    for split in ("original", "expanded"):
        preset = cfg["presets"][split]
        items = [preset["data"], preset["key_transform"]]
        for name in ("spec.json", "test_truth.npz"):
            items.append(manifest[parent["model_prefix"] + split + "/data/" + name])
        for ref in preset["models"]:
            items.extend([ref["checkpoint"], ref["predictions"]])
        for item in items:
            authenticate(
                out,
                parent,
                provider,
                snapshot,
                item,
                download=False,
            )
            authenticated.append(item)
        configure_reproducible_torch(123457, DEVICE, fast_cuda=False)
        data = restored_data(out, cfg, parent, split)
        truth_ref = manifest[parent["model_prefix"] + split + "/data/test_truth.npz"]
        with np.load(local_path(out, parent, truth_ref), allow_pickle=False) as z:
            np.testing.assert_array_equal(z["ids"], data["ids_hold"])
            truth = z["truth"].copy()
        for i, ref in enumerate(preset["models"]):
            model = load_model(out, parent, preset, ref)
            scores, drift = {}, {}
            with np.load(
                local_path(out, parent, ref["predictions"]), allow_pickle=False
            ) as saved:
                for s in ("tune", "hold"):
                    actual = (
                        predict(model, data, data["keys"][KEY_SOURCE], s, ref["policy"])
                        .cpu()
                        .numpy()
                    )
                    if DEVICE.type == "cuda":
                        np.testing.assert_array_equal(actual, saved[s])
                    else:
                        np.testing.assert_allclose(
                            actual, saved[s], rtol=3e-5, atol=3e-5
                        )
                    drift[s] = float(np.max(np.abs(actual - saved[s])))
                    scores[s] = score_array(
                        actual,
                        data["truth_tune"].cpu().numpy() if s == "tune" else truth,
                    )
            np.testing.assert_allclose(
                scores["tune"],
                preset["metrics"]["validation_by_seed"][i],
                rtol=0,
                atol=REPLAY_ATOL,
            )
            np.testing.assert_allclose(
                scores["hold"],
                preset["metrics"]["test_by_seed"][i],
                rtol=0,
                atol=REPLAY_ATOL,
            )
            records.append(
                {
                    "split": split,
                    "seed": ref["seed"],
                    "scores": scores,
                    "max_abs_prediction_drift": drift,
                    "device": str(DEVICE),
                    "test_PD_drift": scores["hold"]
                    - preset["metrics"]["test_by_seed"][i],
                }
            )
            print("AUTHENTICATED_REPLAY", json.dumps(records[-1]), flush=True)
            del model
        del data
        if DEVICE.type == "mps":
            torch.mps.empty_cache()
        else:
            torch.cuda.empty_cache()
    write(
        out / "restoration.json",
        {
            "config_sha256": CONFIG_SHA,
            "records": records,
            "authenticated": authenticated,
            "refit": False,
            "retrained": False,
            "device": str(DEVICE),
            "torch_version": torch.__version__,
        },
    )
    shutil.copy2(CONFIG, out / "parent_presets.json")
    shutil.copy2(PARENT, out / "parent_cloud.ref.json")


def policy_grid():
    """Keep the previously saved per-seed policy as the first, tie-preferred control."""
    return [None] + [
        {"regime": "explicit_fixed", "temperature": t, "topk": k}
        for t in TEMPERATURES
        for k in TOPKS
    ]


@torch.no_grad()
def sweep(out):
    """Freeze two TUNE-selected readout procedures before loading test truth."""
    cfg, parent, _, _ = context(out)
    assert read(out / "restoration.json")["config_sha256"] == CONFIG_SHA
    preset = cfg["presets"]["original"]
    data = restored_data(out, cfg, parent, "original")
    write(
        out / "protocol.json",
        {
            "source_sha": os.environ["GITHUB_SHA"],
            "run_id": os.environ["GITHUB_RUN_ID"],
            "device": str(DEVICE),
            "parent_config_sha256": CONFIG_SHA,
            "split": "original",
            "seeds": cfg["seeds"],
            "grid": policy_grid(),
            "shift_scale": 1.0,
            "training": False,
            "selection": "mean three-seed TUNE PD; separately equal-weight ensemble TUNE PD",
            "test_access": "known baseline replay first; new candidate test truth read after selection freeze",
            "preprocessing_refit": False,
            "checkpoint_reselection": False,
            "historical_test_exposure": True,
        },
    )
    models, similarities = [], []
    for ref in preset["models"]:
        model = load_model(out, parent, preset, ref)
        keys = model(views(data["donor_family_fit"], data["keys"][KEY_SOURCE]))
        query = model(views(data["family_tune"]))
        models.append(model)
        similarities.append(query @ keys.T)
    truth_tune = data["truth_tune"].cpu().numpy()
    rows = []
    for index, policy in enumerate(policy_grid()):
        predictions = []
        for sim, ref in zip(similarities, preset["models"], strict=True):
            used = ref["policy"] if policy is None else policy
            pred = (
                (calibrated_weights(sim, used) @ data["values"] + data["shift_tune"])
                .cpu()
                .numpy()
            )
            predictions.append(pred)
        scores = [score_array(p, truth_tune) for p in predictions]
        ensemble = np.mean(np.stack(predictions), axis=0, dtype=np.float32)
        rows.append(
            {
                "index": index,
                "policy": policy,
                "validation_by_seed": scores,
                "mean_validation_PD": float(np.mean(scores)),
                "ensemble_validation_PD": score_array(ensemble, truth_tune),
            }
        )
    winner = max(rows, key=lambda r: r["mean_validation_PD"])
    ensemble_winner = max(rows, key=lambda r: r["ensemble_validation_PD"])
    selected = {
        "single_seed_procedure": winner["index"],
        "ensemble_procedure": ensemble_winner["index"],
    }
    write(
        out / "selection_frozen.json",
        {"rows": rows, "selected": selected, "candidate_test_truth_read": False},
    )
    print(
        "TUNE_SELECTION_FROZEN",
        json.dumps({"single": winner, "ensemble": ensemble_winner}),
        flush=True,
    )
    manifest = {f["path"]: f for f in parent["files"]}
    truth_ref = manifest[parent["model_prefix"] + "original/data/test_truth.npz"]
    with np.load(local_path(out, parent, truth_ref), allow_pickle=False) as z:
        np.testing.assert_array_equal(z["ids"], data["ids_hold"])
        truth = z["truth"].copy()
    report = []
    for index in sorted({0, winner["index"], ensemble_winner["index"]}):
        row = dict(rows[index])
        policy = row["policy"]
        arrays = {}
        for s in ("tune", "hold"):
            arrays[s] = np.stack(
                [
                    predict(
                        model,
                        data,
                        data["keys"][KEY_SOURCE],
                        s,
                        ref["policy"] if policy is None else policy,
                    )
                    .cpu()
                    .numpy()
                    for model, ref in zip(models, preset["models"], strict=True)
                ]
            )
        row["test_by_seed"] = [score_array(p, truth) for p in arrays["hold"]]
        row["mean_test_PD"] = float(np.mean(row["test_by_seed"]))
        row["ensemble_test_PD"] = score_array(
            arrays["hold"].mean(axis=0, dtype=np.float32), truth
        )
        np.testing.assert_allclose(
            [score_array(p, truth_tune) for p in arrays["tune"]],
            row["validation_by_seed"],
            rtol=0,
            atol=1e-12,
        )
        dest = out / ("predictions_" + str(index) + ".npz")
        np.savez_compressed(dest, **arrays)
        row["predictions"] = {
            "path": dest.name,
            "sha256": sha(dest),
            "bytes": dest.stat().st_size,
        }
        report.append(row)
        print("POLICY_RESULT", json.dumps(row), flush=True)
    accepted = {
        "schema": "rico.frozen-original-policy-sprint.v1",
        "source_sha": os.environ["GITHUB_SHA"],
        "run_id": os.environ["GITHUB_RUN_ID"],
        "device": str(DEVICE),
        "parent_config_sha256": CONFIG_SHA,
        "parent_snapshot": cfg["model_snapshot"],
        "original_parent_preset": preset,
        "shift_scale": 1.0,
        "selected": selected,
        "results": report,
        "retrained": False,
        "ensemble_weights": [1 / 3, 1 / 3, 1 / 3],
        "assay": cfg["assay"],
        "note": "Mean across three seeds and a deployed three-model ensemble are distinct metrics.",
    }
    write(out / "summary.json", accepted)


@torch.no_grad()
def verify(out):
    """Fresh-process exact replay of selected predictions, then durable publication."""
    cfg, parent, _, _ = context(out)
    summary = read(out / "summary.json")
    data = restored_data(out, cfg, parent, "original")
    preset = cfg["presets"]["original"]
    checks = []
    for row in summary["results"]:
        f = out / row["predictions"]["path"]
        assert sha(f) == row["predictions"]["sha256"]
        with np.load(f, allow_pickle=False) as z:
            for i, ref in enumerate(preset["models"]):
                model = load_model(out, parent, preset, ref)
                policy = ref["policy"] if row["policy"] is None else row["policy"]
                for s in ("tune", "hold"):
                    actual = (
                        predict(model, data, data["keys"][KEY_SOURCE], s, policy)
                        .cpu()
                        .numpy()
                    )
                    np.testing.assert_array_equal(actual, z[s][i])
                checks.append(
                    {"index": row["index"], "seed": ref["seed"], "max_abs": 0.0}
                )
                del model
    write(
        out / "verified.json",
        {
            "fresh_process": True,
            "records": checks,
            "summary_sha256": sha(out / "summary.json"),
        },
    )
    shutil.copy2(__file__, out / "original_policy_sprint.py")
    ref = publish(
        out,
        "experiments/response_objective/original_policy_sprint/"
        + os.environ["GITHUB_RUN_ID"],
    )
    print("SPRINT_PINNED", json.dumps(ref["snapshot"]), flush=True)


def main():
    """Run on user-authorized local MPS or the established original L4."""
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("restore", "sweep", "verify"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if DEVICE.type == "cuda" and os.environ.get("RUNNER_NAME") != "mantra-rico-l4":
        raise RuntimeError("CUDA runs require the original L4")
    if DEVICE.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable")
    {"restore": restore, "sweep": sweep, "verify": verify}[args.phase](args.out)


if __name__ == "__main__":
    main()
