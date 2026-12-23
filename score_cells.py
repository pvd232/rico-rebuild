"""Score the 54 receipt-bound predictions with the frozen K562 references."""

import hashlib
import io
import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from viper import api, artifact, execution
from viper.authoring import input, plan, stage
from viper.config import BuildConfig
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, build

REFS = {
    "tune": "f30203e556c7fef4f01e24d6635870518f25777e0488d6b72e9d286c7d1b125d",
    "hold": "574cda0b0d8f38dd2d47135819a3623ab3239ce3457e309b104e5937ab530ff8",
}
SEEDS = (123464, 123465, 123466)
ARMS = (
    "",
    "P_1_1223_",
    "P_8_1223_",
    "P_16_1223_",
    "P_16_1224_",
    "P_32_1223_",
    "P_64_1223_",
    "P_0_1223_",
    "W_0_1223_",
)


def unit(x: np.ndarray) -> np.ndarray:
    y = x.astype(np.float64)
    y -= y.mean(axis=1, keepdims=True)
    return y / np.linalg.norm(y, axis=1, keepdims=True)


def compare(delta: np.ndarray, indices: np.ndarray) -> dict[str, Any]:
    d = delta.mean(axis=0)
    return dict(
        mean=d.mean(),
        median=np.median(d),
        wins=int((d > 0).sum()),
        without_top_five=np.sort(d)[:-5].mean(),
        seeds=delta.mean(axis=1).tolist(),
        interval=np.quantile(d[indices].mean(axis=1), [0.025, 0.975]).tolist(),
    )


def summarize(scores: dict[str, np.ndarray]) -> dict[str, Any]:
    indices = np.random.default_rng(1221).integers(
        0, scores["original"].shape[1], size=(20000, scores["original"].shape[1])
    )
    result = {}
    for arm in ARMS:
        original = scores[arm + "original"]
        mean = scores[arm + "mean"]
        result[arm or "baseline"] = dict(
            original=original.mean(),
            repeated_mean=mean.mean(),
            delta=compare(original - mean, indices),
            versus_baseline=compare(original - scores["original"], indices),
            versus_uncapped=compare(original - scores["P_0_1223_original"], indices),
        )
    return result


def grade(payload: bytes, refs: dict[str, bytes]) -> tuple[dict[str, Any], bytes]:
    targets = {}
    for split, raw in refs.items():
        if hashlib.sha256(raw).hexdigest() != REFS[split]:
            raise ValueError(split)
        with np.load(io.BytesIO(raw), allow_pickle=False) as a:
            targets[split] = (a["perts"].tolist(), unit(a["historical"]))
    scores: dict[str, dict[str, np.ndarray]] = {"tune": {}, "hold": {}}
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        ledger = json.loads(z.read("ledger.json"))
        if len(ledger) != 54:
            raise ValueError("Expected 54 fits")
        for key, row in ledger.items():
            raw = z.read(key + ".npz")
            if hashlib.sha256(raw).hexdigest() != row["files"]["predictions.npz"]:
                raise ValueError(key)
            arm = row["condition"][4:-2]
            seed = SEEDS.index(row["seed"])
            with np.load(io.BytesIO(raw), allow_pickle=False) as a:
                for split, (names, y) in targets.items():
                    ids = a[split + "_names"].tolist()
                    if set(names) != set(ids) or len(ids) != len(names):
                        raise ValueError("Perturbation axis mismatch")
                    x = unit(a[split][[ids.index(name) for name in names]])
                    s = (x * y).sum(axis=1)
                    scores[split].setdefault(arm, np.full((3, len(names)), np.nan))[
                        seed
                    ] = s
                    # Replay records the raw TUNE score. Both saved arrays use
                    # reliability-adjusted retrieval weights, so score them alike.
                    if not np.isfinite(s).all():
                        raise ValueError(f"{key}: nonfinite {split} correlations")
    buffer = io.BytesIO()
    np.savez(
        buffer,
        allow_pickle=False,
        **{f"{k}_{a}": v for k, m in scores.items() for a, v in m.items()},
        **{k: np.array(t[0]) for k, t in targets.items()},
    )
    return {k: summarize(m) for k, m in scores.items()}, buffer.getvalue()


@build(config=BuildConfig)
def evaluate(context: StageContext[BuildConfig]) -> None:
    result, arrays = grade(
        context.input_file("fits").read_bytes(),
        {k: context.input_file(k).read_bytes() for k in REFS},
    )
    context.outputs["summary"].write_text(json.dumps(result, indent=2, allow_nan=False))
    context.outputs["scores"].write_bytes(arrays)


def check_replay(folder: Path, expected: str) -> None:
    replay = (folder / "replay.json").read_bytes()
    if hashlib.sha256(replay).hexdigest() != expected:
        raise ValueError(f"Replay digest mismatch: {folder}")
    if json.loads(replay)["unadjusted_tune_reproduced"] is not True:
        raise ValueError(folder)


def main() -> None:
    root = Path.cwd().parents[1]
    files = {
        "tune": root / "activity-1223/p6/g/corrected/work/M/tune_truth.npz",
        "hold": root / "string112-1221-2106/refs/hold.npz",
    }
    for k, path in files.items():
        Path(f"inputs/cells_{k}.npz").write_bytes(path.read_bytes())
    ledger = {}
    with zipfile.ZipFile("inputs/cells_fits.zip", "w") as z:
        for path in sorted(Path("verified").glob("*.json")):
            data = json.loads(
                artifact(
                    path.stem, "ledger", stage="rico_cell_information"
                ).read_bytes()
            )
            for name, row in data["fits"].items():
                if row["condition"][4:-2] not in {
                    a + m for a in ARMS for m in ("mean", "original")
                }:
                    continue
                key = f"{row['condition']}_{row['seed']}"
                if key in ledger:
                    raise ValueError(key)
                folder = Path("../artifacts") / name
                check_replay(folder, row["files"]["replay.json"])
                ledger[key] = dict(row, parent_run=path.stem)
                z.writestr(
                    zipfile.ZipInfo(key + ".npz"),
                    (Path("../artifacts") / name / "predictions.npz").read_bytes(),
                )
        z.writestr(zipfile.ZipInfo("ledger.json"), json.dumps(ledger))
    for arm in ARMS:
        for seed in SEEDS:
            pair = [
                ledger[f"run_{arm}{mode}_G_{seed}"] for mode in ("original", "mean")
            ]
            if pair[0]["input_manifest"] != pair[1]["input_manifest"]:
                raise ValueError("Unpaired input manifests")
    role = DataRole.BENCHMARK
    job = stage(
        evaluate,
        stage_id="paired_cell_scores",
        inputs=tuple(
            input(k, path=f"inputs/cells_{k}.{ext}", data_role=role)
            for k, ext in (("fits", "zip"), ("hold", "npz"), ("tune", "npz"))
        ),
        outputs={
            k: output(relative_path=f, data_role=role)
            for k, f in (("scores", "scores.npz"), ("summary", "summary.json"))
        },
        file_access="declared",
    )
    run = execution.run(plan(stage=job, seed=1221, output="summary", framework="numpy"))
    print(api.verify_run(run=run.path).run_id)
    for key, suffix in (("summary", "json"), ("scores", "npz")):
        Path(f"../cell_{key}.{suffix}").write_bytes(run.outputs[key].read_bytes())


if __name__ == "__main__":
    main()
