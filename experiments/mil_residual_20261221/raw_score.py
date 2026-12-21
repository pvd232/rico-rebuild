"""Score both splits in one checkpoint replay, with no automatic model choice.

Run on the scoring host only. Training workers receive no HOLD outcomes.
Each arm contributes its ninth epoch. Score an arm once all three bundles arrive.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, cast
from unittest.mock import patch

import numpy as np
import torch

from rico.domain.mil import inference
from rico.domain.mil.config import ModelConfig
from rico.domain.mil.inputs import load_response_data, proxy_geometry, read_manifest
from rico.domain.mil.model import construct_model
from rico.domain.mil.serialization import seed_all

from . import raw_fit
from .raw_fit import ARMS, DYNAMIC, FROZEN, initialize
from .score_joint import SEEDS, digest, pearson, read
from .step_init import FIT, check_prior, normalize
from .trial.off_basis import recover
from .weights import adjust

if TYPE_CHECKING:
    from rico.domain.mil.inputs import ResponseEnvironment

    from .raw_fit import AnnotationModel

ROOT = Path("raw")
SRC = ROOT / "work/sensitivity/independent"
PRIOR = Path("work/priors.npz")
NOISE = Path("graph/noise.npz")
REFERENCES = ("base", "frozen", "control", "refresh")
SPLITS = ("tune", "hold")
OUT = ROOT / "paired"


def verify(arm: str, seed: int) -> dict:
    """Check fixed-epoch training, code identity and shared minibatch masks."""
    folder = ROOT / f"{arm}_{seed}"
    report = read(folder / "training.json")
    spec = read(folder / "spec.json")
    assert spec["arm"] == arm and spec["seed"] == seed == report["seed"]
    assert report["selection"]["split"] == "tune" and not report["HOLD_outcome_access"]
    assert report["fresh_predictor"] and report["fresh_teacher"]
    seq = [row["metrics"]["pearson_delta"] for row in report["history"]]
    assert (
        len(seq) == report["selected_epoch"] == 9
        and report["selection"]["rule"] == "fixed_epoch_9"
    )
    assert seq[-1] == report["selection"]["value"]
    assert spec["prior"] == check_prior(PRIOR)
    assert spec["manifest"] == digest(SRC / "manifest.json")
    assert spec["driver"] == digest(Path(raw_fit.__file__))
    assert spec["patches"] == read(OUT / "libs" / arm / "patches.json")
    baseline = read(Path(f"final/base_{seed}/training.json"))
    for a, b in zip(report["history"], baseline["history"], strict=True):
        assert a["stream_sha256"] == b["stream_sha256"]
    model = digest(folder / "model.pt")
    assert model == (folder / "model.sha").read_text().split()[0]
    return dict(
        model=model,
        report=digest(folder / "training.json"),
        spec=digest(folder / "spec.json"),
        saved=digest(folder / "tune_predictions.npz"),
        epoch=report["selected_epoch"],
        tune=seq[-1],
        common_epochs=min(len(report["history"]), len(baseline["history"])),
    )


def verify_target(arm: str, state: dict) -> None:
    """The checkpoint can store computed identities but never response identity targets."""
    assert state["control"]["fit"].shape == (FIT, 0)
    assert (
        not {"family_target", "family_frame", "control_model", "control_family"}
        & state.keys()
    )
    assert state["family"].shape == (2057, raw_fit.width(arm))


@torch.no_grad()
def replay(arm: str) -> None:
    """Replay the training decoder and the fixed reliability rule in one forward pass."""
    lib = OUT / "libs" / arm / "lib"
    assert Path(inference.__file__).resolve().is_relative_to(lib.resolve())
    assert inference.TEMPERATURE_MULTIPLIER == 0.975
    data = load_response_data(
        SRC / "response_data.pt", read_manifest(SRC / "manifest.json")
    )
    assert data.identity.shape == (2057, 112)
    interaction = data.identity
    scores: dict[str, dict] = {}
    targets = {}
    for split in SPLITS:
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
        scores[split] = {"perts": names}
        targets[split] = (rows, truth["historical"])
        truth.close()
    noise = np.load(NOISE)
    np.testing.assert_array_equal(noise["perts"], data.perturbations["fit"])
    direct = torch.tensor(noise["weight"], device="cuda")
    records = {}
    for seed in SEEDS:
        key = f"{arm}_{seed}"
        folder = ROOT / key
        record = verify(arm, seed)
        ck = torch.load(folder / "model.pt", map_location="cuda", weights_only=True)
        assert ck["seed"] == seed and ck["epoch"] == record["epoch"]
        state = ck["dependency"]
        assert all(torch.count_nonzero(v) == 0 for v in state["shift"].values())
        verify_target(arm, state)
        seed_all(seed)
        x, w = initialize(PRIOR, arm, seed)
        start = normalize(x @ w)
        for field in ("family", "student_family", "proxy_family"):
            torch.testing.assert_close(state[field], start, atol=1e-6, rtol=1e-5)
        data.identity = torch.cat((start, interaction), 1)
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
        model = cast("AnnotationModel", model)
        raw_fit.attach(model, seed, str(PRIOR), arm)
        model.load_state_dict(ck["model"], strict=True)
        # Check the actual checkpoint rather than relying on the optimizer hook.
        inactive = x[:FIT].abs().amax(0) == 0
        assert (
            int(inactive.sum()) == 403
            and not ck["model"]["step_weight"][inactive].count_nonzero()
        )
        assert bool(getattr(model, "dynamic_proxy", False)) == (arm in DYNAMIC)
        assert not hasattr(model, "step_target")
        assert ck["model"]["step_head"].norm() > 0
        delta = raw_fit.identity(model) - start
        record["fit_rms"] = float(delta[:FIT].square().mean().sqrt())
        record["tune_rms"] = float(delta[FIT:1785].square().mean().sqrt())
        if arm in FROZEN:
            assert torch.equal(ck["model"]["step_weight"], w)
        else:
            assert record["fit_rms"] > 0 and record["tune_rms"] > 0
        if arm.startswith("rank"):
            assert ck["model"]["step_weight"].shape == (6766, 8)
            assert ck["model"]["right"].shape == (8, raw_fit.width(arm))
        if arm in DYNAMIC:
            assert not hasattr(model.core, "step_similarity")
        score_model(model, env, arm, seed, targets, scores, direct, record)
        records[key] = record
        print(key, {k: float(scores[k][key].mean()) for k in SPLITS})
        del model, ck, state, env
    for split in SPLITS:
        np.savez(OUT / f"{arm}_{split}.npz", **scores[split])
    (OUT / f"{arm}.json").write_text(json.dumps(records, allow_nan=False))


def score_model(
    model: AnnotationModel,
    env: ResponseEnvironment,
    arm: str,
    seed: int,
    targets: dict,
    scores: dict,
    direct: torch.Tensor,
    record: dict,
) -> None:
    """Replay saved TUNE predictions and isolate graph effects within checkpoints."""
    key = f"{arm}_{seed}"
    folder = ROOT / key
    for split, (rows, target) in targets.items():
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
            assert abs(pearson(out, target).mean() - record["tune"]) < 1e-7
        scores[split][key] = pearson(torch.cat(parts).cpu().numpy(), target)
        if arm in DYNAMIC:
            # Holding each fitted model constant isolates sensitivity at inference.
            # Clear the previous cached similarity before forcing fixed proxies.
            def sensitivity(label: str) -> None:
                parts.clear()
                with patch.object(inference, "recover", capture):
                    inference.predict_split(
                        model, env, split, torch.as_tensor(rows, device="cuda")
                    )
                scores[split][f"{label}_{seed}"] = pearson(
                    torch.cat(parts).cpu().numpy(), target
                )

            sim = getattr(model.core, "step_similarity")
            fit = env.episodes.roots["fit"]
            root = env.episodes.roots[split][torch.as_tensor(rows, device="cuda")]
            a = sim[root].topk(16).indices
            b = env.episodes.similarity[root].topk(16).indices
            record[split + "_overlap"] = float(
                (a[:, :, None] == b[:, None, :]).any(2).float().mean()
            )
            assert sim.shape[1] == len(fit) == FIT
            with (
                patch.object(model, "dynamic_proxy", False),
                patch.object(model.core, "step_similarity", None),
            ):
                sensitivity("initial")
            handle = model.core.graph_input.register_forward_hook(
                lambda _m, _args, y: torch.zeros_like(y)
            )
            try:
                sensitivity("silenced")
            finally:
                handle.remove()


def merge(split: str) -> dict:
    reference = np.load(f"final/paired/{split}.npz")
    scores = {
        "perts": reference["perts"],
        **{f"{k}_{s}": reference[f"{k}_{s}"] for k in REFERENCES for s in SEEDS},
    }
    for arm in ARMS:
        result = np.load(OUT / f"{arm}_{split}.npz")
        np.testing.assert_array_equal(result["perts"], scores["perts"])
        scores.update({k: result[k] for k in result.files if k != "perts"})
    np.savez(OUT / f"{split}.npz", **scores)
    means = {
        a: float(np.mean([scores[f"{a}_{s}"] for s in SEEDS]))
        for a in (*REFERENCES, *ARMS, "initial", "silenced")
    }
    print(split, means)
    return means


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS)
    args = parser.parse_args()
    if args.arm:
        replay(args.arm)
        return
    assert (
        digest(NOISE)
        == "4b17e8d0a49c3a41b7ceb212d3608fef0d3d5282b8a3506386075c64ae422882"
    )
    OUT.mkdir(exist_ok=True)
    for arm in ARMS:
        folder = OUT / "libs" / arm
        if (folder / "patches.json").exists():
            continue
        patches = raw_fit.prepare(arm, folder, Path("work/sensitivity/lib"))
        (folder / "patches.json").write_text(json.dumps(patches))
    from concurrent.futures import ThreadPoolExecutor

    def evaluate(arm: str) -> None:
        import time

        for _ in range(200):
            if all((ROOT / f"{arm}_{s}" / "model.sha").exists() for s in SEEDS):
                break
            time.sleep(5)
        lib = (OUT / "libs" / arm / "lib").resolve()
        env = dict(
            os.environ, PYTHONPATH=str(lib) + os.pathsep + os.environ["PYTHONPATH"]
        )
        subprocess.run(
            [sys.executable, "-m", "arm.raw_score", "--arm", arm],
            env=env,
            check=True,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(evaluate, ARMS))
    for seed in SEEDS:
        histories = [
            read(ROOT / f"{arm}_{seed}" / "training.json")["history"] for arm in ARMS
        ]
        for epoch in zip(*histories, strict=True):
            assert len({r["stream_sha256"] for r in epoch}) == 1
    results = dict(
        means={k: merge(k) for k in SPLITS},
        records={
            key: v for arm in ARMS for key, v in read(OUT / f"{arm}.json").items()
        },
        scorer=digest(Path(__file__)),
        noise=digest(NOISE),
        prior=check_prior(PRIOR),
        reference={k: digest(Path(f"final/paired/{k}.npz")) for k in SPLITS},
        scores={k: digest(OUT / f"{k}.npz") for k in SPLITS},
        utc=datetime.now(timezone.utc).isoformat(),
    )
    (OUT / "scores.json").write_text(json.dumps(results, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
