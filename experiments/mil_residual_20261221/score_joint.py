"""Replay the paired MIL fits. Run from the results parent with the patched library on PYTHONPATH.

The lock command evaluates only TUNE. Scoring requires a byte-identical
decision record, and rechecks all six saved TUNE predictions first.
"""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rico.domain.mil import inference
from rico.domain.mil.config import ModelConfig
from rico.domain.mil.inputs import load_response_data, proxy_geometry, read_manifest
from rico.domain.mil.model import construct_model
from rico.domain.mil.serialization import seed_all

SEEDS = (123464, 123465, 123466)
ARMS = ("selection", "joint")
SOURCE = Path(__file__).resolve().parent


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def pearson(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Each row is a perturbation and each column is a measured gene."""
    assert pred.shape == truth.shape and pred.shape[1] == 5000
    x = pred.astype(np.float64)
    y = truth.astype(np.float64)
    x -= x.mean(1, keepdims=True)
    y -= y.mean(1, keepdims=True)
    denom = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
    assert np.isfinite(denom).all() and (denom > 0).all()
    return (x * y).sum(1) / denom


def select(root: Path, source: Path) -> dict[str, Any]:
    """Validate paired teachers, minibatch streams and earliest TUNE maxima."""
    refs = read(SOURCE / "refs.json")
    ref = read(SOURCE / "summary.json")["lock"]["selected"]["family"]["scores"][
        "learned_0.75"
    ]
    means = {"reference": ref}
    records = {}
    for arm in ARMS:
        scores = []
        for seed in SEEDS:
            name = f"{arm}_{seed}"
            path = root / name
            report = read(path / "training.json")
            spec = read(path / "spec.json")
            assert spec["arm"] == arm and seed == report["seed"] == spec["seed"]
            assert report["restored_teacher_sha256"] == spec["teacher_sha256"]
            assert spec["reference_sha256"] == refs[str(seed)]["family"]["model"]
            assert digest(source / "manifest.json") == spec["manifest_sha256"]
            assert (
                report["selection"]["split"] == "tune"
                and not report["HOLD_outcome_access"]
            )
            assert report["fresh_predictor"] and not report["fresh_teacher"]
            history = report["history"]
            seq = [row["metrics"]["pearson_delta"] for row in history]
            assert (
                np.isfinite(seq).all()
                and int(np.argmax(seq)) + 1 == report["selected_epoch"]
            )
            assert max(seq) == report["selection"]["value"]
            assert (
                digest(path / "model.pt") == (path / "model.sha").read_text().split()[0]
            )
            for module in ("inference", "inputs", "off_basis", "tensors"):
                assert (
                    digest(Path(inference.__file__).with_name(module + ".py"))
                    == spec["patches"][module]
                )
            records[name] = dict(
                tune=max(seq),
                epoch=report["selected_epoch"],
                hashes={
                    f: digest(path / f)
                    for f in (
                        "model.pt",
                        "spec.json",
                        "training.json",
                        "tune_predictions.npz",
                    )
                },
            )
            scores.append(max(seq))
        means[arm] = float(np.mean(scores))
    for seed in SEEDS:
        a, b = [root / f"{arm}_{seed}" for arm in ARMS]
        x, y = [read(p / "spec.json") for p in (a, b)]
        assert all(
            x[k] == y[k]
            for k in ("config", "teacher_sha256", "driver", "reference_sha256")
        )
        assert [k for k in x["patches"] if x["patches"][k] != y["patches"][k]] == [
            "training"
        ]
        u, v = [read(p / "training.json") for p in (a, b)]
        assert u["teacher_initial_sha256"] == v["teacher_initial_sha256"]
        assert all(
            m["stream_sha256"] == n["stream_sha256"]
            for m, n in zip(u["history"], v["history"], strict=False)
        )
    return dict(
        means=means,
        selected=max(means, key=lambda k: means[k]),
        records=records,
        scorer=digest(Path(__file__)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("lock", "score"))
    parser.add_argument("workspace", type=Path)
    args = parser.parse_args()
    root = Path("results")
    src = args.workspace / "sensitivity/R1_100"
    decision = select(root, src)
    record = Path("paired_lock.json")
    if args.mode == "score" or record.exists():
        assert read(record) == decision
    print("TUNE", decision["means"], decision["selected"], flush=True)
    data = load_response_data(
        src / "response_data.pt", read_manifest(src / "manifest.json")
    )
    for split in ["tune"] if args.mode == "lock" else ["tune", "hold"]:
        if split == "tune":
            truth = np.load(args.workspace / "M/tune_truth.npz")
            rows = np.arange(82)
        else:
            truth = np.load(args.workspace / "M/benchmark_truth.npz")
            rows = np.load(args.workspace / "M/benchmark_split.npz")["rows"]
            assert len(set(rows)) == len(rows) == 272
        names = np.asarray(data.perturbations[split])[rows]
        np.testing.assert_array_equal(names, truth["perts"])
        scores = {"perts": names}
        for key, item in decision["records"].items():
            folder = root / key
            ck = torch.load(folder / "model.pt", weights_only=True, map_location="cuda")
            seed = int(key[-6:])
            assert ck["seed"] == seed and ck["epoch"] == item["epoch"]
            state = ck["dependency"]
            data.prepared_proxy_geometry = proxy_geometry(
                data.episodes, data.split_rows, state
            )
            seed_all(seed)
            env = data.environment(state)
            model, _ = construct_model(
                data,
                env,
                seed,
                ck["program_rank"],
                ck["propagation_depth"],
                ModelConfig(**ck["architecture"]),
            )
            model.load_state_dict(ck["model"], strict=True)
            y = (
                inference.predict_split(
                    model, env, split, torch.as_tensor(rows, device="cuda")
                )
                .cpu()
                .numpy()
            )
            scores[key] = pearson(y, truth["historical"])
            if split == "tune":
                saved = np.load(folder / "tune_predictions.npz")
                np.testing.assert_allclose(y, saved["prediction"], rtol=1e-5, atol=1e-6)
                assert abs(scores[key].mean() - item["tune"]) < 1e-7
            print(split, key, float(scores[key].mean()), flush=True)
            del model, env, state, ck
        np.savez(f"paired_{split}.npz", **scores)
    if args.mode == "lock" and not record.exists():
        with record.open("x") as output:
            json.dump(decision, output, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
