"""Check recovered checkpoints and replay each arm with its own training library.

Run 'tune' first from the experiment workspace. 'hold' requires the saved
decision and verifies its inputs again before reading any HOLD labels.
"""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from rico.domain.mil import inference
from rico.domain.mil.config import ModelConfig
from rico.domain.mil.inputs import load_response_data, proxy_geometry, read_manifest
from rico.domain.mil.model import construct_model
from rico.domain.mil.serialization import seed_all

from . import mask_fit, step_layers
from .mask_fit import ARMS, HEAD
from .score_joint import SEEDS, digest, pearson, read
from .step_init import FIT, check_prior, initialize, normalize
from .trial.off_basis import recover
from .weights import adjust

ROOT = Path("mask")
SRC = Path("work/sensitivity/R1_100")
PRIOR = Path("work/priors.npz")
NOISE = Path("graph/noise.npz")
REFERENCES = ("joint_noise", "learned", "supervised", "proxy")
ORDER = (*REFERENCES[:3], *ARMS)


def verify(arm: str, seed: int) -> dict:
    """Check first-max selection, code identity and shared minibatch masks."""
    folder = ROOT / f"{arm}_{seed}"
    report = read(folder / "training.json")
    spec = read(folder / "spec.json")
    assert spec["arm"] == arm and spec["seed"] == seed == report["seed"]
    assert report["selection"]["split"] == "tune" and not report["HOLD_outcome_access"]
    assert report["fresh_predictor"] and report["fresh_teacher"]
    seq = [row["metrics"]["pearson_delta"] for row in report["history"]]
    assert int(np.argmax(seq)) + 1 == report["selected_epoch"]
    assert max(seq) == report["selection"]["value"]
    assert spec["prior"] == check_prior(PRIOR)
    assert spec["manifest"] == digest(SRC / "manifest.json")
    assert spec["driver"] == digest(Path(mask_fit.__file__))
    assert spec["patches"] == read(ROOT / "libs" / arm / "patches.json")
    baseline = read(Path(f"results/joint_{seed}/training.json"))
    for a, b in zip(report["history"], baseline["history"], strict=False):
        assert a["stream_sha256"] == b["stream_sha256"]
    model = digest(folder / "model.pt")
    assert model == (folder / "model.sha").read_text().split()[0]
    return dict(
        model=model,
        report=digest(folder / "training.json"),
        spec=digest(folder / "spec.json"),
        saved=digest(folder / "tune_predictions.npz"),
        epoch=report["selected_epoch"],
        tune=max(seq),
        common_epochs=min(len(report["history"]), len(baseline["history"])),
    )


@torch.no_grad()
def replay(arm: str, split: str) -> None:
    """Replay the training decoder and the fixed reliability rule in one forward pass."""
    lib = ROOT / "libs" / arm / "lib"
    assert Path(inference.__file__).resolve().is_relative_to(lib.resolve())
    assert inference.TEMPERATURE_MULTIPLIER == 0.975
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
    noise = np.load(NOISE)
    np.testing.assert_array_equal(noise["perts"], data.perturbations["fit"])
    direct = torch.tensor(noise["weight"], device="cuda")
    scores = {"perts": names}
    records = {}
    for seed in SEEDS:
        key = f"{arm}_{seed}"
        folder = ROOT / key
        record = verify(arm, seed)
        ck = torch.load(folder / "model.pt", map_location="cuda", weights_only=True)
        assert ck["seed"] == seed and ck["epoch"] == record["epoch"]
        state = ck["dependency"]
        assert all(torch.count_nonzero(v) == 0 for v in state["shift"].values())
        if arm == "masked":
            assert state["control"]["fit"].shape == (FIT, 64)
            assert {"control_model", "control_family"} <= state.keys()
        else:
            assert state["control"]["fit"].shape == (FIT, 0)
            assert not {"control_model", "control_family"} & state.keys()
        seed_all(seed)
        x, w = initialize(PRIOR, state["family_target"])
        start = normalize(x @ w)
        for field in ("family", "student_family", "proxy_family"):
            torch.testing.assert_close(state[field], start, atol=1e-6, rtol=1e-5)
        data.identity[:, :64] = state["family"]
        data.prepared_proxy_geometry = proxy_geometry(
            data.episodes, data.split_rows, state
        )
        env = data.environment(state)
        model, _ = construct_model(
            data,
            env,
            seed,
            ck["program_rank"],
            ck["propagation_depth"],
            ModelConfig(**ck["architecture"]),
        )
        mask_fit.attach(model, state["family_target"], str(PRIOR), arm)
        model.load_state_dict(ck["model"], strict=True)
        # Check the actual checkpoint rather than relying on the optimizer hook.
        inactive = x[:FIT].abs().amax(0) == 0
        assert (
            int(inactive.sum()) == 403
            and not ck["model"]["step_weight"][inactive].count_nonzero()
        )
        assert bool(getattr(model, "dynamic_proxy", False)) == (arm == "masked")
        assert hasattr(model, "step_target") == (arm in ("auxiliary", "masked"))
        assert ("step_head" in ck["model"]) == (arm in HEAD)
        delta = step_layers.identity(model) - start
        record["fit_rms"] = float(delta[:FIT].square().mean().sqrt())
        record["tune_rms"] = float(delta[FIT:1785].square().mean().sqrt())
        assert record["fit_rms"] > 0 and record["tune_rms"] > 0
        if arm in HEAD:
            assert ck["model"]["step_head"].norm() > 0
        parts = []

        def capture(
            pred: torch.Tensor, weights: torch.Tensor, bank: torch.Tensor
        ) -> torch.Tensor:
            parts.append(recover(pred, adjust(weights, direct, "reliability"), bank))
            return recover(pred, weights, bank)

        with patch.object(inference, "recover", capture):
            out = (
                inference.predict_split(
                    model, env, split, torch.as_tensor(rows, device="cuda")
                )
                .cpu()
                .numpy()
            )
        if split == "tune":
            saved = np.load(folder / "tune_predictions.npz")
            np.testing.assert_allclose(out, saved["prediction"], rtol=1e-5, atol=1e-6)
            assert abs(pearson(out, truth["historical"]).mean() - record["tune"]) < 1e-7
        scores[key] = pearson(torch.cat(parts).cpu().numpy(), truth["historical"])
        records[key] = record
        print(split, key, float(scores[key].mean()))
        del model, ck, state, env
    np.savez(ROOT / f"{arm}_{split}.npz", **scores)
    (ROOT / f"{arm}_{split}.json").write_text(json.dumps(records, allow_nan=False))


def bind() -> dict:
    """Tie the decision to the exact inputs, recovered weights and replay code."""
    assert (
        digest(NOISE)
        == "4b17e8d0a49c3a41b7ceb212d3608fef0d3d5282b8a3506386075c64ae422882"
    )
    return dict(
        scorer=digest(Path(__file__)),
        noise=digest(NOISE),
        prior=check_prior(PRIOR),
        reference=digest(Path("step/tune.npz")),
        records={f"{a}_{s}": verify(a, s) for a in ARMS for s in SEEDS},
    )


def merge(split: str) -> dict:
    reference = np.load(f"step/{split}.npz")
    scores = {
        "perts": reference["perts"],
        **{f"{k}_{s}": reference[f"{k}_{s}"] for k in REFERENCES for s in SEEDS},
    }
    records = {}
    for arm in ARMS:
        result = np.load(ROOT / f"{arm}_{split}.npz")
        np.testing.assert_array_equal(result["perts"], scores["perts"])
        scores.update({k: result[k] for k in result.files if k != "perts"})
        records.update(read(ROOT / f"{arm}_{split}.json"))
    np.savez(ROOT / f"{split}.npz", **scores)
    means = {
        a: float(np.mean([scores[f"{a}_{s}"] for s in SEEDS]))
        for a in (*REFERENCES, *ARMS)
    }
    print(split, means)
    return dict(means=means, records=records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("tune", "hold"))
    parser.add_argument("--arm", choices=ARMS)
    args = parser.parse_args()
    lock = ROOT / "lock.json"
    if args.split == "hold":
        decision = read(lock)
        assert decision["binding"] == bind()
        assert decision["scores"] == digest(ROOT / "tune.npz")
        assert decision["selected"] == max(ORDER, key=decision["means"].__getitem__)
        assert decision["ridge_free"] == max(HEAD, key=decision["means"].__getitem__)
    if args.arm:
        replay(args.arm, args.split)
        return
    if args.split == "tune":
        if lock.exists():
            raise FileExistsError(lock)
        for arm in ARMS:
            folder = ROOT / "libs" / arm
            patches = mask_fit.prepare(arm, folder, Path("work/sensitivity/lib"))
            (folder / "patches.json").write_text(json.dumps(patches))
    binding = bind()
    from concurrent.futures import ThreadPoolExecutor

    def evaluate(arm: str) -> None:
        lib = (ROOT / "libs" / arm / "lib").resolve()
        env = dict(
            os.environ, PYTHONPATH=str(lib) + os.pathsep + os.environ["PYTHONPATH"]
        )
        subprocess.run(
            [sys.executable, "-m", "arm.mask_score", args.split, "--arm", arm],
            env=env,
            check=True,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(evaluate, ARMS))
    result = merge(args.split)
    if args.split == "tune":
        result.update(
            binding=binding,
            selected=max(ORDER, key=result["means"].__getitem__),
            ridge_free=max(HEAD, key=result["means"].__getitem__),
            scores=digest(ROOT / "tune.npz"),
            utc=datetime.now(timezone.utc).isoformat(),
        )
        with lock.open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
    else:
        assert result["records"] == read(lock)["records"]
        (ROOT / "hold.json").write_text(
            json.dumps(result["means"], indent=2, allow_nan=False)
        )


if __name__ == "__main__":
    main()
