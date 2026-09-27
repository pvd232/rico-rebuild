"""Replay and repin the user-adopted warmer-softmax preset; never retrain."""

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from viper.gcs import GcsProvider
from viper.references import GcsStageResultSnapshotRef, SnapshotFileRef

from rico.domain.hopfield.model import HopfieldEncoder, configure_reproducible_torch
from rico.research.architecture_sweep.io import publish, read, sha, write
from rico.research.response_objective.prediction_loss import KEY_SOURCE
from rico.research.response_objective.ranking_reversal import correlation
from rico.research.response_objective.study import load_data, predict
from rico.research.response_objective.validation_search import Candidate, bind

if os.environ.get("RUNNER_NAME") != "mantra-rico-l4":
    raise RuntimeError("Original L4 required")
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=False)
config_path = Path("configs/frozen_asymmetric_hopfield_split_presets_2026-09-27.json")
cfg = read(config_path)
receipt = read(
    "provenance/response_objective/paired_finishing_pass/results/cloud_snapshot.ref.json"
)
assert (
    receipt["all_cloud_files_verified"] and cfg["model_snapshot"] == receipt["snapshot"]
)
snapshot = GcsStageResultSnapshotRef(**receipt["snapshot"])
provider = GcsProvider(out, snapshot.bucket)
manifest = {f["path"]: f for f in receipt["files"]}
source = Path(
    "/home/machina/rico-controlstate-stopping-experiment/response_objective/36343324983"
)


def authenticate(item):
    assert item == manifest[item["path"]]
    provider.verify_file(
        provider.file_ref(snapshot, item["path"]), SnapshotFileRef(**item)
    )
    relative = Path(item["path"]).relative_to(receipt["model_prefix"])
    local = source / relative
    if sha(local) != item["sha256"]:
        raise ValueError("Local artifact changed")
    return local


rows = []
for split, preset in cfg["presets"].items():
    candidate = Candidate.model_validate(preset["candidate"])
    assert (
        candidate.name == "training_warmer"
        and candidate.settings.training_temperature == 0.065
    )
    assert (
        candidate.donor_family_scale == 0 and candidate.key_geometry == "decoded_white"
    )
    assert candidate.mse_ratio == 0.1 and preset["shift_scale"] == 1.0
    authenticate(preset["data"])
    key_file = authenticate(preset["key_transform"])
    configure_reproducible_torch(123457, torch.device("cuda"), fast_cuda=False)
    data = load_data(source / split / "data")
    local = bind(data, candidate)
    with np.load(key_file, allow_pickle=False) as z:
        for name, value in local["key_transform_arrays"].items():
            np.testing.assert_array_equal(value, z[name])
    authenticate(manifest[receipt["model_prefix"] + split + "/data/test_truth.npz"])
    with np.load(source / split / "data/test_truth.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["ids"], data["ids_hold"])
        truth = z["truth"].copy()
    for model_ref in preset["models"]:
        cp_path = authenticate(model_ref["checkpoint"])
        pred_path = authenticate(model_ref["predictions"])
        blob = provider.fetch(
            provider.file_ref(snapshot, model_ref["checkpoint"]["path"])
        )
        assert hashlib.sha256(blob).hexdigest() == model_ref["checkpoint"]["sha256"]
        seed = model_ref["seed"]
        configure_reproducible_torch(seed, torch.device("cuda"), fast_cuda=False)
        cp = torch.load(cp_path, map_location="cpu", weights_only=True)
        assert (
            cp["policy"] == model_ref["policy"]
            and cp["loss_weights"] == preset["loss_weights"]
        )
        assert cp["training_settings"] == candidate.settings.model_dump()
        model = HopfieldEncoder(192, 384, 128).cuda()
        model.load_state_dict(cp["state_dict"])
        scores = {}
        with np.load(pred_path, allow_pickle=False) as saved:
            for s in ("tune", "hold"):
                prediction = (
                    predict(model, local, local["keys"][KEY_SOURCE], s, cp["policy"])
                    .cpu()
                    .numpy()
                )
                np.testing.assert_array_equal(prediction, saved[s])
                target = data["truth_tune"].cpu().numpy() if s == "tune" else truth
                scores[s] = float(correlation(prediction, target).mean())
        i = cfg["seeds"].index(seed)
        np.testing.assert_allclose(
            scores["tune"],
            preset["metrics"]["validation_by_seed"][i],
            rtol=0,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            scores["hold"], preset["metrics"]["test_by_seed"][i], rtol=0, atol=1e-12
        )
        rows.append(
            {
                "split": split,
                "seed": seed,
                "scores": scores,
                "prediction_max_abs": 0.0,
                "cloud_checkpoint_download_hash_verified": True,
            }
        )
        print("FROZEN_REPLAY", split, seed, scores, flush=True)
        del model
    del data, local
    torch.cuda.empty_cache()
write(
    out / "verification.json",
    {
        "status": "success",
        "run_id": os.environ["GITHUB_RUN_ID"],
        "source_sha": os.environ["GITHUB_SHA"],
        "retrained": False,
        "records": rows,
        "prediction_matrices": len(rows) * 2,
        "config_sha256": sha(config_path),
    },
)
shutil.copy2(config_path, out / "accepted.json")
shutil.copy2(
    "docs/experiments/response_objective/WARMER_SOFTMAX_FREEZE.md",
    out / "WARMER_SOFTMAX_FREEZE.md",
)
shutil.copy2(__file__, out / "verify_frozen.py")
shutil.copy2(
    "provenance/response_objective/paired_finishing_pass/results/cloud_snapshot.ref.json",
    out / "model_cloud.ref.json",
)
ref = publish(
    out,
    "experiments/response_objective/warmer_softmax_freeze/"
    + os.environ["GITHUB_RUN_ID"],
)
print("FREEZE_PINNED", json.dumps(ref["snapshot"]), flush=True)
