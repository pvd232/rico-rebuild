"""Verify each TUNE query independently before accepting a VIPER result."""

import hashlib
import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
from viper import api, artifact, execution, metrics
from viper.authoring import experiment, input, plan, replicate, stage, variant
from viper.ontology import ArtifactRef
from viper.outputs import output
from viper.roles import DataRole

from .measures import LEAN, mean_pearson
from .witness import SCALE, score_tune, scores


def main(arm: str, seed: int) -> None:
    if arm not in ("R", "U", "A", "B", "C", "D") or seed not in range(123464, 123467):
        raise ValueError
    home = Path("inputs/gnn_observe")
    folder = home / (
        "R" if arm == "R" else f"fit_{'U' if arm == 'A' else arm}/b_{seed}"
    )
    if arm == "R" and seed != 123464:
        raise ValueError
    pred = folder / ("A.npz" if arm == "A" else "predictions.npz")
    target = (
        Path.home()
        / "Library/Application Support/RICO/string112-1221-2106/refs/tune.npz"
    )
    if (
        hashlib.sha256(target.read_bytes()).hexdigest()
        != "f30203e556c7fef4f01e24d6635870518f25777e0488d6b72e9d286c7d1b125d"
    ):
        raise ValueError("wrong TUNE source")
    with np.load(pred) as p, np.load(target) as t:
        order = p["tune_names"].tolist()
        names = t["perts"].tolist()
        if (
            len(set(order)) != len(order)
            or len(order) != 82
            or set(order) != set(names)
        ):
            raise ValueError("TUNE order")
        x, y = p["tune"][[order.index(g) for g in names]], t["historical"]
        if any(a.shape != (82, 5000) or a.dtype != np.dtype("<f4") for a in (x, y)):
            raise ValueError("wrong format")
        raw = np.stack([x, y]).tobytes()
    path = folder / f"{arm}.bin"
    path.write_bytes(raw)
    report = folder / f"{arm}.txt"
    report.write_text("".join(f"{v}\n" for v in scores(raw)))
    total = int(
        subprocess.check_output(
            [
                "lean",
                "--run",
                "Pearson.lean",
                str(path.resolve()),
                str(report.resolve()),
            ],
            cwd=LEAN,
            text=True,
        )
    )
    job = stage(
        score_tune,
        stage_id="score_tune",
        inputs=(input("vectors", path=path.as_posix(), data_role=DataRole.TUNE),),
        outputs={
            "receipt": output(relative_path="receipt.json", data_role=DataRole.TUNE)
        },
        computations=(mean_pearson,),
        file_access="declared",
        reuse="never",
    )
    study = experiment(
        experiment_id=f"gnn_observed_score_{arm.lower()}_{seed}",
        variants=(
            variant("adjusted", stages=(job,), estimator=job.outputs["receipt"]),
        ),
        replicates=(replicate(seed=seed),),
    )
    run = execution.run(plan(experiment=study, framework="numpy"))
    receipt = json.loads(
        artifact(run.run_id, "receipt", stage="score_tune").read_bytes()
    )
    citations = {
        n.citation.digest
        for n in api.lineage(run=run.run_id).nodes
        if n.kind == "metric_result" and n.citation is not None
    }
    if (
        citations != {receipt["result"]}
        or receipt["vectors"] != hashlib.sha256(raw).hexdigest()
        or receipt["total"] != total
    ):
        raise ValueError("cross-check failed")
    if metrics.load(ArtifactRef(digest=receipt["result"])).exact("value") != Fraction(
        total, 82 * SCALE
    ):
        raise ValueError("wrong metric")
    print(
        json.dumps(
            dict(
                run=run.run_id,
                arm=arm,
                seed=seed,
                predictions=hashlib.sha256(pred.read_bytes()).hexdigest(),
                checker=hashlib.sha256(
                    (LEAN / "Pearson.lean").read_bytes()
                ).hexdigest(),
                **receipt,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
