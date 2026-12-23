"""Replay the three seeded checkpoints per arm and lock TUNE before HOLD.

Run from the experiment workspace with the joint, graph-aware private library
first on PYTHONPATH. HOLD is scored independently of training workers.
"""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from rico.domain.mil import inference
from rico.domain.mil.config import ModelConfig
from rico.domain.mil.inputs import load_response_data, proxy_geometry, read_manifest
from rico.domain.mil.model import construct_model
from rico.domain.mil.serialization import seed_all

from . import graph_layers
from .graph_fit import ARMS
from .score_joint import SEEDS, digest, pearson, read
from .trial.off_basis import recover
from .weights import adjust

ROOT = Path("graph")
BASE = ("joint", "control")
SRC = Path("work/sensitivity/R1_100")


def verify(arm: str, seed: int) -> dict:
    folder = Path("results") / f"{arm}_{seed}"
    report = read(folder / "training.json")
    spec = read(folder / "spec.json")
    assert spec["arm"] == arm and spec["seed"] == seed == report["seed"]
    assert report["selection"]["split"] == "tune" and not report["HOLD_outcome_access"]
    assert report["fresh_predictor"]
    seq = [row["metrics"]["pearson_delta"] for row in report["history"]]
    assert int(np.argmax(seq)) + 1 == report["selected_epoch"]
    assert max(seq) == report["selection"]["value"]
    if arm not in BASE:
        assert spec["manifest"] == digest(SRC / "manifest.json")
        assert spec["control"] == digest(Path("control.pt"))
        assert report["fresh_teacher"] and spec["patches"]["graph_layers"] == digest(
            Path(graph_layers.__file__)
        )
        for module in ("training", "inference", "graph_encoder", "off_basis", "inputs"):
            assert spec["patches"][module] == digest(
                Path(inference.__file__).with_name(module + ".py")
            )
        if arm == "graph":
            assert spec["patches"]["context"] == digest(
                Path(inference.__file__).with_name("context.py")
            )
        baseline = read(Path(f"results/joint_{seed}/training.json"))
        for a, b in zip(report["history"], baseline["history"], strict=False):
            assert a["stream_sha256"] == b["stream_sha256"]
    model = digest(folder / "model.pt")
    assert model == (folder / "model.sha").read_text().split()[0]
    return dict(
        model=model,
        report=digest(folder / "training.json"),
        spec=digest(folder / "spec.json"),
        epoch=report["selected_epoch"],
        tune=max(seq),
    )


def parameters(model: torch.nn.Module, arm: str, split: str, record: dict) -> None:
    if split == "tune":
        if arm == "graph":
            norms = [
                float(p.norm())
                for k, p in model.named_parameters()
                if k.endswith("node_share")
            ]
            assert len(norms) == 2 and min(norms) > 0
            record["graph_norms"] = norms
        if arm == "rank8":
            dx = graph_layers.delta(model, "fit")
            record["rms"] = float(dx.square().mean().sqrt())
            assert record["rms"] > 0


def check_prediction(
    split: str, folder: Path, out: np.ndarray, target: np.ndarray, record: dict
) -> None:
    if split == "tune":
        saved = np.load(folder / "tune_predictions.npz")
        np.testing.assert_allclose(out, saved["prediction"], rtol=1e-5, atol=1e-6)
        assert abs(pearson(out, target).mean() - record["tune"]) < 1e-7


@torch.no_grad()
def score(split: str, records: dict) -> dict:
    data = load_response_data(
        SRC / "response_data.pt", read_manifest(SRC / "manifest.json")
    )
    truth = np.load(
        "work/M/tune_truth.npz" if split == "tune" else "work/M/benchmark_truth.npz"
    )
    rows = (
        np.arange(82)
        if split == "tune"
        else np.load("work/M/benchmark_split.npz")["rows"]
    )
    assert len(set(rows)) == len(rows) == (82 if split == "tune" else 272)
    names = np.asarray(data.perturbations[split])[rows]
    np.testing.assert_array_equal(names, truth["perts"])
    old = np.load(f"mil_weights_{split}.npz")
    np.testing.assert_array_equal(old["perts"], names)
    noise = np.load(ROOT / "noise.npz")
    np.testing.assert_array_equal(noise["perts"], data.perturbations["fit"])
    direct = torch.tensor(noise["weight"], device="cuda")
    scores = {"perts": names}
    means = {}
    assert inference.TEMPERATURE_MULTIPLIER == 0.975
    for arm in (*BASE, *ARMS):
        measures: dict[str, torch.Tensor] = {}
        for seed in SEEDS:
            key = f"{arm}_{seed}"
            record = records[key]
            folder = Path("results") / key
            ck = torch.load(folder / "model.pt", map_location="cuda", weights_only=True)
            assert ck["seed"] == seed and ck["epoch"] == record["epoch"]
            state = ck["dependency"]
            data.identity[:, :64] = state["family"]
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
            graph_layers.attach(model, arm, seed, "work/priors.npz")
            model.load_state_dict(ck["model"], strict=True)
            parameters(model, arm, split, record)
            measures = {arm: state["reliability_raw"].clamp_min(0.05)}
            if arm in BASE:
                measures[arm + "_noise"] = direct
            parts = {k: [] for k in measures}

            def capture(
                pred: torch.Tensor, w: torch.Tensor, bank: torch.Tensor
            ) -> torch.Tensor:
                for k, m in measures.items():
                    parts[k].append(recover(pred, adjust(w, m, "reliability"), bank))
                return recover(pred, w, bank)

            with patch.object(inference, "recover", capture):
                out = (
                    inference.predict_split(
                        model, env, split, torch.as_tensor(rows, device="cuda")
                    )
                    .cpu()
                    .numpy()
                )
            check_prediction(split, folder, out, truth["historical"], record)
            for k, v in parts.items():
                scores[f"{k}_{seed}"] = pearson(
                    torch.cat(v).cpu().numpy(), truth["historical"]
                )
            if arm in BASE:
                np.testing.assert_allclose(
                    scores[key], old[key + "_reliability"], rtol=0, atol=1e-7
                )
            del model, env, ck, state
        for k in measures:
            means[k] = float(np.mean([scores[f"{k}_{s}"] for s in SEEDS]))
            print(split, k, means[k])
    np.savez(ROOT / f"{split}.npz", **scores)
    return means


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("tune", "hold"))
    args = parser.parse_args()
    path = ROOT / "lock.json"
    records = {
        f"{arm}_{seed}": verify(arm, seed) for arm in (*BASE, *ARMS) for seed in SEEDS
    }
    means = score("tune", records)
    decision = dict(
        records=records,
        means=means,
        selected=max(("joint", *ARMS), key=means.__getitem__),
        reliability=max(("joint", "joint_noise"), key=means.__getitem__),
        scorer=digest(Path(__file__)),
        noise=digest(ROOT / "noise.npz"),
        prior=digest(Path("work/priors.npz")),
    )
    if args.mode == "tune":
        with path.open("x") as stream:
            json.dump(decision, stream, indent=2, allow_nan=False)
    else:
        assert read(path) == decision
        hold = score("hold", records)
        (ROOT / "hold.json").write_text(json.dumps(hold, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
