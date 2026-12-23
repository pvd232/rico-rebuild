"""VIPER diagnostic for matched six-channel query gates. TUNE inputs only."""

import hashlib
import io
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from viper import api, artifact, execution
from viper.authoring import experiment, input, plan, replicate, stage, variant
from viper.config import DiagnosticConfig
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, diagnostic

CHANNELS = ("Reaction", "Complex", "Mito", "Functional", "Machinery", "RNA")


def paired_summary(delta: np.ndarray) -> dict[str, object]:
    # Resample whole perturbations to keep three observations of the same gene together.
    avg = delta.mean(0)
    n = len(avg)
    draws = np.random.default_rng(34).choice(avg, (20000, n)).mean(1)
    return dict(
        mean=float(avg.mean()),
        seeds=delta.mean(1).tolist(),
        wins=int((avg > 0).sum()),
        n=n,
        interval=np.quantile(draws, [0.025, 0.975]).tolist(),
        drop_five=float(np.sort(avg)[:-5].mean()),
    )


def association(gate: np.ndarray, benefit: np.ndarray) -> dict[str, object]:
    # Keep seed pairing and permute perturbation identities jointly across seeds.
    def ranks(x: np.ndarray) -> np.ndarray:
        y = np.asarray(rankdata(x, axis=1), dtype=float)
        y -= y.mean(1, keepdims=True)
        return y / np.linalg.norm(y, axis=1, keepdims=True).clip(min=1e-20)

    a, b = ranks(gate), ranks(benefit)
    rho = (a * b).sum(1)
    rng = np.random.default_rng(771)
    order = rng.random((10000, gate.shape[1])).argsort(1)
    null = (a[:, None, :] * b[:, order]).sum(-1).mean(0)
    p = float((1 + (np.abs(null) >= abs(rho.mean())).sum()) / 10001)
    split = gate.argsort(axis=1)
    ordered = np.take_along_axis(benefit, split, axis=1)
    n = max(1, gate.shape[1] // 4)
    return dict(
        rho=rho.tolist(),
        mean_rho=float(rho.mean()),
        p=p,
        adjusted=min(1.0, 6 * p),
        top=float(ordered[:, -n:].mean()),
        bottom=float(ordered[:, :n].mean()),
    )


def analyze(d: dict[str, np.ndarray]) -> dict[str, object]:
    gate, support = d["gate"], d["support"]
    assert gate.shape == support.shape == (3, 82, 6)
    assert np.all((gate >= 0) & (gate <= 1))
    assert np.all(support == support[0])
    full = d["P7"]
    np.testing.assert_allclose(full, d["score"], atol=1e-7, rtol=0)
    assert full.shape == d["G"].shape == d["P6"].shape == d["constant"].shape == (3, 82)
    benefit = full[:, :, None] - d["zero"]
    fixed = d["fixed"] - d["zero"]
    assert np.abs(benefit[~support]).max() < 1e-6
    results = {}
    for j, name in enumerate(CHANNELS):
        covered = support[0, :, j]
        g = gate[:, covered, j]
        actual = benefit[:, covered, j]
        standardized = fixed[:, covered, j]
        results[name] = dict(
            n=int(covered.sum()),
            mean_gate=g.mean(1).tolist(),
            sd=g.std(1).tolist(),
            decoder_gain=d["gain"][:, j].tolist(),
            agreement=[
                float(np.corrcoef(rankdata(g[i]), rankdata(g[k]))[0, 1])
                for i, k in ((0, 1), (0, 2), (1, 2))
            ],
            fixed=association(g, standardized),
            actual=association(g, actual),
            removal=paired_summary(actual),
            adaptive=paired_summary(actual - standardized),
        )
    comparisons = {
        key: paired_summary(d[key.split("-")[0]] - d[key.split("-")[1]])
        for key in ("P7-G", "P7-P6", "P6-G", "P7-constant")
    }
    return dict(comparisons=comparisons, channels=results)


@diagnostic(config=DiagnosticConfig)
def evaluate(context: StageContext[DiagnosticConfig]) -> None:
    raw = context.input_file("tune").read_bytes()
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        result = analyze(dict(data))
        result["provenance"] = json.loads(str(data["metadata"]))
    result["hash"] = hashlib.sha256(raw).hexdigest()
    context.outputs["receipt"].write_text(json.dumps(result, allow_nan=False))


def main() -> None:
    path = Path("inputs/process_readout/gates.npz")
    job = stage(
        evaluate,
        stage_id="gates",
        inputs=(input("tune", path=path.as_posix(), data_role=DataRole.TUNE),),
        outputs={
            "receipt": output(relative_path="receipt.json", data_role=DataRole.TUNE)
        },
        file_access="declared",
        reuse="never",
    )
    study = experiment(
        experiment_id="process_readout_gates",
        variants=(variant("matched", stages=(job,), estimator=job.outputs["receipt"]),),
        replicates=(replicate(seed=34),),
    )
    run = execution.run(plan(experiment=study, framework="numpy"))
    api.verify_run(run=run.path)
    result = json.loads(artifact(run.run_id, "receipt", stage="gates").read_bytes())
    assert result["hash"] == hashlib.sha256(path.read_bytes()).hexdigest()
    result["run"] = str(run.run_id)
    Path("experiments/process_readout/gates.json").write_text(
        json.dumps(result, indent=2)
    )
    print(run.run_id)


if __name__ == "__main__":
    main()
