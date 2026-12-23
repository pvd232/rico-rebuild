"""TUNE-only associations of process neighbors with measured FIT responses."""

import hashlib
import io
import json
from pathlib import Path

import numpy as np
from viper import api, artifact, execution
from viper.authoring import experiment, input, plan, replicate, stage, variant
from viper.config import DiagnosticConfig
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, diagnostic


def neighbors(sim: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    threshold = np.maximum(np.sort(sim, axis=1)[:, -16, None], 0)
    higher = sim > threshold
    tied = (sim == threshold) & (sim > 0)
    room = 16 - higher.sum(1, keepdims=True)
    weights = higher + tied * (room / tied.sum(1, keepdims=True).clip(min=1))
    count = weights.sum(1)
    return (y * weights).sum(1) / count.clip(min=1), count > 0


@diagnostic(config=DiagnosticConfig)
def geometry(context: StageContext[DiagnosticConfig]) -> None:
    raw = context.input_file("support").read_bytes()
    data = np.load(io.BytesIO(raw), allow_pickle=False)
    y = data["response"]
    assert y.shape == (82, 1703) and np.isfinite(y).all()
    ref, valid = neighbors(data["base"], y)
    result = {}
    for name in ["base", "functional", "machinery", "rna", "full"]:
        s = data[name + "_eigen"]
        assert s.shape == (1703,) and (s >= 0).all()
        p = s / s.sum()
        info: dict[str, object] = dict(
            graph=str(data[name + "_sha"]),
            rank=int(sum(s > 1e-7)),
            energy32=float(p[:32].sum()),
            energy64=float(p[:64].sum()),
            effective_rank=float(np.exp(-p @ np.log(p.clip(min=1e-30)))),
        )
        for label in [name, name + "_new"]:
            if label not in data:
                continue
            x = data[label]
            assert x.shape == y.shape and np.isfinite(x).all()
            score, covered = neighbors(x, y)
            paired = valid & covered
            diff = score[paired] - ref[paired]
            ci = np.quantile(
                np.random.default_rng(34).choice(diff, (10000, len(diff))).mean(1),
                [0.025, 0.975],
            )
            info[label] = dict(
                covered=int(sum(covered)),
                common=len(diff),
                mean=float(score[paired].mean()),
                baseline=float(ref[paired].mean()),
                gain=float(diff.mean()),
                interval=ci.tolist(),
                all_pairs=float(y[paired].mean()),
            )
        result[name] = info
    context.outputs["receipt"].write_text(
        json.dumps(
            dict(
                arms=result,
                tune=str(data["tune"]),
                support=hashlib.sha256(raw).hexdigest(),
            ),
            allow_nan=False,
        )
    )


def main() -> None:
    path = Path("inputs/process_readout/geometry.npz")
    job = stage(
        geometry,
        stage_id="neighbors",
        inputs=(input("support", path=path.as_posix(), data_role=DataRole.TUNE),),
        outputs={
            "receipt": output(relative_path="receipt.json", data_role=DataRole.TUNE)
        },
        file_access="declared",
        reuse="never",
    )
    study = experiment(
        experiment_id="process_readout_geometry",
        variants=(variant("initial", stages=(job,), estimator=job.outputs["receipt"]),),
        replicates=(replicate(seed=34),),
    )
    run = execution.run(plan(experiment=study, framework="numpy"))
    api.verify_run(run=run.path)
    data = json.loads(artifact(run.run_id, "receipt", stage="neighbors").read_bytes())
    assert data["support"] == hashlib.sha256(path.read_bytes()).hexdigest()
    data["run"] = str(run.run_id)
    Path("experiments/process_readout/geometry.json").write_text(
        json.dumps(data, indent=2)
    )
    print(run.run_id)


if __name__ == "__main__":
    main()
