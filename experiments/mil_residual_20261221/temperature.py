"""Score the fixed MIL temperature grid, with one decision shared by both identities.

Run in the experiment directory on the GPU. The first pass reads only
Response64 TUNE. Control64 is evaluated with the same two operating points
(the reference and the frozen choice). All checkpoints must reproduce their
saved TUNE predictions at the reference temperature.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from rico.domain.mil import inference
from rico.domain.mil.config import ModelConfig
from rico.domain.mil.inputs import load_response_data, proxy_geometry, read_manifest
from rico.domain.mil.model import construct_model
from rico.domain.mil.serialization import seed_all

from .score_joint import SEEDS, digest, pearson, read

GRID = (0.975, 0.90, 1.05)


@torch.no_grad()
def evaluate(workspace: Path, arm: str, split: str, grid: tuple[float, ...]) -> dict:
    """Join in split order and evaluate each fitted predictor independently."""
    src = workspace / "sensitivity/R1_100"
    data = load_response_data(
        src / "response_data.pt", read_manifest(src / "manifest.json")
    )
    truth = np.load(
        workspace / ("M/tune_truth.npz" if split == "tune" else "M/benchmark_truth.npz")
    )
    rows = (
        np.arange(82)
        if split == "tune"
        else np.load(workspace / "M/benchmark_split.npz")["rows"]
    )
    names = np.asarray(data.perturbations[split])[rows]
    np.testing.assert_array_equal(names, truth["perts"])
    assert len(set(names)) == len(names) == (82 if split == "tune" else 272)
    result = {"perts": names}
    records = {}
    for seed in SEEDS:
        folder = Path("results") / f"{arm}_{seed}"
        model_path = folder / "model.pt"
        fingerprint = digest(model_path)
        report = read(folder / "training.json")
        assert (
            report["selection"]["split"] == "tune" and not report["HOLD_outcome_access"]
        )
        history = [item["metrics"]["pearson_delta"] for item in report["history"]]
        assert int(np.argmax(history)) + 1 == report["selected_epoch"]
        if arm == "joint":
            assert (
                fingerprint
                == read(Path("paired_lock.json"))["records"][folder.name]["hashes"][
                    "model.pt"
                ]
            )
        ck = torch.load(model_path, map_location="cuda", weights_only=True)
        assert ck["seed"] == seed and ck["epoch"] == report["selected_epoch"]
        state = ck["dependency"]
        for key in ["student_family", "proxy_family"]:
            torch.testing.assert_close(state[key], state["family"], rtol=0, atol=0)
        if arm == "control":
            patch = torch.load("control.pt", map_location="cuda", weights_only=True)
            torch.testing.assert_close(state["family"], patch["family"], rtol=0, atol=0)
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
        model.load_state_dict(ck["model"], strict=True)
        records[str(seed)] = {"epoch": ck["epoch"], "sha256": fingerprint}
        for mult in grid:
            inference.TEMPERATURE_MULTIPLIER = mult
            y = (
                inference.predict_split(
                    model, env, split, torch.as_tensor(rows, device="cuda")
                )
                .cpu()
                .numpy()
            )
            scores = pearson(y, truth["historical"])
            if split == "tune" and mult == GRID[0]:
                saved = np.load(folder / "tune_predictions.npz")["prediction"]
                np.testing.assert_allclose(y, saved, rtol=1e-5, atol=1e-6)
                assert abs(float(scores.mean()) - max(history)) < 1e-7
            result[f"{seed}_{mult}"] = scores
            print(arm, split, seed, mult, scores.mean(), flush=True)
        del model, env, ck, state
    np.savez(f"{arm}_{split}.npz", **result)
    means = {str(m): float(np.mean([result[f"{s}_{m}"] for s in SEEDS])) for m in grid}
    return dict(records=records, means=means, scorer=digest(Path(__file__)))


def freeze(name: str, record: dict) -> None:
    path = Path(name + ".json")
    if path.exists():
        assert read(path) == record
    else:
        with path.open("x") as f:
            json.dump(record, f, indent=2, allow_nan=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("mode", choices=["lock", "control", "score"])
    args = parser.parse_args()
    if args.mode == "lock":
        decision = evaluate(args.workspace, "joint", "tune", GRID)
        decision["chosen"] = float(max(decision["means"], key=decision["means"].get))
        freeze("temperature_lock", decision)
        print(decision)
        return
    decision = read(Path("temperature_lock.json"))
    assert decision["scorer"] == digest(Path(__file__))
    points = tuple(dict.fromkeys([GRID[0], decision["chosen"]]))
    if args.mode == "control":
        freeze("control_lock", evaluate(args.workspace, "control", "tune", points))
        return
    control = read(Path("control_lock.json"))
    assert control["scorer"] == decision["scorer"]
    for arm, locked in [("joint", decision), ("control", control)]:
        for s in SEEDS:
            assert (
                digest(Path("results") / f"{arm}_{s}" / "model.pt")
                == locked["records"][str(s)]["sha256"]
            )
        scored = evaluate(args.workspace, arm, "hold", points)
        assert scored["records"] == locked["records"]
        freeze(arm + "_hold", scored)


if __name__ == "__main__":
    main()
