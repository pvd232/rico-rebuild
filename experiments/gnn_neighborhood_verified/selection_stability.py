"""Test the G initialization on held FIT rows and the checkpoint rule on held TUNE rows."""

import io
import json
from pathlib import Path
from typing import Any

import numpy as np
from viper import api, artifact, execution
from viper.authoring import experiment, input, plan, replicate, stage, variant
from viper.config import DiagnosticConfig
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, diagnostic

from experiments.gnn_neighborhood_verified.held_scores import (
    HOLD,
    OUT,
    SECOND,
    STORE,
    TUNE,
    metric,
    sha,
    source,
)

DEPTHS = (1, 2, 3, 4)


def neighbors(
    train: np.ndarray, query: np.ndarray, response: np.ndarray
) -> dict[int, np.ndarray]:
    """Refit scaling and 256 response PCs, then average the 16 closest training donors."""
    x = train.astype(float)
    mean = x.mean(0)
    sd = x.std(0)
    scale = np.maximum(sd, max(1e-6, 0.01 * np.sqrt(np.mean(sd**2))))
    a = (x - mean) / scale
    b = (query - mean) / scale
    y = response.astype(float) - response.mean(0, dtype=float)
    values, vectors = np.linalg.eigh(y @ y.T)
    target = vectors[:, -256:] * np.sqrt(values[-256:])
    gram = a @ a.T
    rate = 1 / np.linalg.eigvalsh(gram)[-1]
    cross = b @ a.T
    z = np.zeros_like(target)
    q = np.zeros((len(b), 256))
    out = {}
    for depth in DEPTHS:
        change = rate * (target - z)
        z += gram @ change
        q += cross @ change
        weights = 1 / z.std(0)
        bank = (z - z.mean(0)) * weights
        query_z = (q - z.mean(0)) * weights
        sim = query_z @ bank.T
        sim /= np.maximum(np.linalg.norm(bank, axis=1), 1e-12)
        sim /= np.maximum(np.linalg.norm(query_z, axis=1, keepdims=True), 1e-12)
        top = np.argsort(-sim, axis=1, kind="stable")[:, :16]
        out[depth] = response[top].mean(1, dtype=float)
    return out


def fit_probe(raw: bytes, tune: bytes, hold: bytes) -> dict[str, Any]:
    """Hold out each FIT perturbation once, then refit all FIT for external scoring."""
    assert (
        sha(raw) == "a711976f6effde6b0a2d2e7d0e73fd12a13a7fd30d02395ee05e89b1db449a7b"
    )
    assert (
        sha(hold) == "574cda0b0d8f38dd2d47135819a3623ab3239ce3457e309b104e5937ab530ff8"
    )
    with np.load(io.BytesIO(raw)) as z:
        a = z["annotation"]
        y = z["fit"]
        assert a.shape == (2057, 6766) and y.shape == (1703, 5000)
        refs = []
        for split, blob in (("tune", tune), ("hold", hold)):
            with np.load(io.BytesIO(blob)) as ref:
                np.testing.assert_array_equal(z[split + "_names"], ref["perts"])
                refs.append(ref["historical"])
    folds = np.array_split(np.random.default_rng(34).permutation(len(y)), 5)
    scores = {d: np.full(len(y), np.nan) for d in DEPTHS}
    for validation in folds:
        train = np.setdiff1d(np.arange(len(y)), validation)
        predictions = neighbors(a[train], a[validation], y[train])
        for d, pred in predictions.items():
            scores[d][validation] = metric(pred, y[validation])
    external = neighbors(a[: len(y)], a[len(y) :], y)
    return {
        str(d): dict(
            fit_cv=scores[d].mean(),
            folds=[scores[d][ix].mean() for ix in folds],
            tune=metric(external[d][:82], refs[0]).mean(),
            hold=metric(external[d][82:], refs[1]).mean(),
        )
        for d in DEPTHS
    }


def curves() -> dict[str, list[float]]:
    """Reconcile each checkpoint with its original training hash and mean score."""
    expected = {
        **json.loads((STORE / "ranking.json").read_text()),
        **json.loads((SECOND / "ranking.json").read_text()),
    }
    records = {}
    for file in (OUT / "curves").glob("*.jsonl"):
        for line in file.read_text().splitlines():
            key, name, digest, values = json.loads(line)
            epoch = int(name[5:-4])
            rec = source(key)
            hashes = {
                n: h
                for h, n in map(
                    str.split, rec["evidence"]["b_123464/receipt.sha"].splitlines()
                )
            }
            assert digest == hashes[name] and len(values) == 82
            score = next(r for r in expected[key]["scores"] if r["epoch"] == epoch)
            assert abs(np.mean(values) - score["adjusted"]) < 1e-7
            label = f"{key}@{epoch}"
            assert label not in records or values == records[label]
            records[label] = values
    assert len(records) == 308
    return records


def stability(records: dict[str, list[float]]) -> dict[str, Any]:
    """Select the recipe and epoch inside each training fold and score the omitted rows."""
    labels = sorted(records)
    a = np.array([records[k] for k in labels])
    assert a.shape == (308, 82)
    best = int(a.mean(1).argmax())
    baseline = labels.index("d2-r1000@12")
    rng = np.random.default_rng(123464)
    selections = []
    repeats = []
    training = []
    for _ in range(200):
        predictions = np.empty(82)
        for test in np.array_split(rng.permutation(82), 5):
            train = np.setdiff1d(np.arange(82), test)
            means = a[:, train].mean(1)
            winner = int(means.argmax())
            selections.append(winner)
            predictions[test] = a[winner, test]
            training.append(means[winner])
        repeats.append(predictions.mean())
    counts = np.bincount(selections, minlength=len(labels))
    return dict(
        winner=labels[best],
        full=a[best].mean(),
        train=np.mean(training),
        held=np.mean(repeats),
        baseline=a[baseline].mean(),
        held_delta=np.mean(repeats) - a[baseline].mean(),
        split_range=np.quantile(repeats, [0.025, 0.975]).tolist(),
        splits=len(selections),
        choices={labels[i]: int(counts[i]) for i in np.argsort(-counts) if counts[i]},
    )


@diagnostic(config=DiagnosticConfig)
def check(context: StageContext[DiagnosticConfig]) -> None:
    """Run one diagnostic from immutable inputs, without changing any fitted model."""
    mode = context.input_file("mode").read_bytes().decode()
    if mode == "projection":
        data = fit_probe(
            *(context.input_file(n).read_bytes() for n in ("fit", "tune", "hold"))
        )
    else:
        data = stability(json.loads(context.input_file("curves").read_bytes()))
    context.outputs["report"].write_text(json.dumps(data, allow_nan=False))


def run(mode: str) -> None:
    """Save the verified report and VIPER identity alongside the G experiment."""
    dest = Path("inputs/g_stability") / mode
    dest.mkdir(exist_ok=True, parents=True)
    (dest / "mode.txt").write_text(mode)
    files = {"mode": (dest / "mode.txt", DataRole.TRAIN)}
    role = DataRole.TUNE
    if mode == "projection":
        role = DataRole.TEST
        files.update(
            fit=(OUT / "fit-inputs.npz", DataRole.TRAIN),
            tune=(TUNE, DataRole.TUNE),
            hold=(HOLD, role),
        )
    else:
        assert mode == "selection"
        (dest / "rows.json").write_text(json.dumps(curves()))
        files["curves"] = (dest / "rows.json", role)
    inputs = []
    for name, (src, data_role) in files.items():
        path = dest / src.name
        if not path.exists():
            path.hardlink_to(src)
        assert path.samefile(src)
        inputs.append(input(name, path=path.as_posix(), data_role=data_role))
    job = stage(
        check,
        stage_id="check",
        inputs=tuple(inputs),
        outputs={"report": output(relative_path="result.json", data_role=role)},
        reuse="never",
        file_access="declared",
    )
    study = experiment(
        experiment_id="g_stability_" + mode,
        variants=(variant("paired", stages=(job,), estimator=job.outputs["report"]),),
        replicates=(replicate(seed=34),),
    )
    result = execution.run(plan(experiment=study, framework="numpy"))
    api.verify_run(run=result.path)
    data = json.loads(artifact(result.run_id, "report", stage="check").read_bytes())
    data["run"] = str(result.run_id)
    (Path(__file__).parent / "rtx" / f"{mode}_stability.json").write_text(
        json.dumps(data, indent=2)
    )
    print(data)
