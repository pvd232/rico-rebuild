"""Paired comparisons on TUNE, with descriptive strata from initial exposures."""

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

from experiments.process_readout.collect import p


def exposures(graph: bytes) -> np.ndarray:
    g = np.load(io.BytesIO(graph), allow_pickle=False)
    groups = g["process_group"].copy()
    groups[groups < 0] = groups.max() + 1
    roles = np.array([-0.5, -0.5, 0.5, -0.1, -0.1, -0.1, -0.1])
    values = roles[g["seed_role"]] * g["seed_value"]
    rows = g["seed_query"].astype(np.int64) - 1703
    keep = (rows >= 0) & (rows < 82)
    matrix = np.zeros((82, len(groups)))
    np.add.at(matrix, (rows[keep], g["seed_node"][keep]), values[keep])
    pooled = np.zeros((4500, 82))
    np.add.at(pooled, groups, np.tanh(matrix).T)
    return (pooled.T / np.bincount(groups)) ** 2


def summarize(delta: np.ndarray) -> dict[str, object]:
    n = len(delta)
    draws = np.random.default_rng(34).choice(delta, (20000, n)).mean(1)
    return dict(
        n=n,
        gain=float(delta.mean()),
        wins=int((delta > 0).sum()),
        drop_five=float(np.sort(delta)[:-5].mean()),
        interval=np.quantile(draws, [0.025, 0.975]).tolist(),
    )


@diagnostic(config=DiagnosticConfig)
def contrasts(context: StageContext[DiagnosticConfig]) -> None:
    data = np.load(
        io.BytesIO(context.input_file("paired").read_bytes()), allow_pickle=False
    )
    graph = context.input_file("graph").read_bytes()
    assert hashlib.sha256(graph).hexdigest() == str(data["sha"])
    x = exposures(graph)
    new = x[:, 2980:-1].sum(1)
    share = new / x.sum(1)
    assert np.isfinite(share).all()
    mach = x[:, 4402:4427].sum(1) > 0
    groups = {
        "all": np.ones(82, dtype=bool),
        "majority_new": share > 0.5,
        "minority_or_equal": share <= 0.5,
        "machinery": mach,
        "outside_machinery": ~mach,
    }
    results = {}
    for key in data.files:
        if key == "sha":
            continue
        d = data[key]
        assert d.shape == (82,) and np.isfinite(d).all()
        results[key] = {name: summarize(d[mask]) for name, mask in groups.items()}
    context.outputs["report"].write_text(
        json.dumps(
            dict(median_share=float(np.median(share)), results=results), allow_nan=False
        )
    )


def main() -> None:
    path = Path("inputs/process_readout/contrasts.npz")
    graph = path.with_name("graph.npz")
    graph.write_bytes((p / "arms/src/P2.npz").read_bytes())
    arms = {
        k: json.loads(Path(k + ".json").read_text())
        for k in "P1 P2 P3 P4 P5 P6 Full F4 F5 F6 M4 M5 M6".split()
    }
    d = {k: np.array(v["paired_delta"]) for k, v in arms.items()}
    d["B4"] = np.zeros(82)
    pairs = "P1-B4 P2-P1 P2-Full P3-Full P4-P3 P5-Full P5-P2 P5-B4 P6-P5 P6-B4".split()
    values = {pair: d[pair.split("-")[0]] - d[pair.split("-")[1]] for pair in pairs}
    values.update({k: np.mean([d[k + i] for i in "456"], axis=0) for k in "FM"})
    np.savez(path, sha=arms["Full"]["trial"]["process_sha256"], **values)
    job = stage(
        contrasts,
        stage_id="contrasts",
        inputs=tuple(
            input(k, path=f.as_posix(), data_role=DataRole.TUNE)
            for k, f in [("paired", path), ("graph", graph)]
        ),
        outputs={
            "report": output(relative_path="report.json", data_role=DataRole.TUNE)
        },
        file_access="declared",
        reuse="never",
    )
    study = experiment(
        experiment_id="process_readout_contrasts",
        variants=(variant("paired", stages=(job,), estimator=job.outputs["report"]),),
        replicates=(replicate(seed=34),),
    )
    run = execution.run(plan(experiment=study, framework="numpy"))
    api.verify_run(run=run.path)
    report = json.loads(artifact(run.run_id, "report", stage="contrasts").read_bytes())
    report["run"] = str(run.run_id)
    Path("experiments/process_readout/contrasts.json").write_text(
        json.dumps(report, indent=2)
    )


if __name__ == "__main__":
    main()
