"""Replay the first five epochs, then certify suppression and minimum cap slack."""

import hashlib
import json
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

from viper import api, artifact, execution, metrics
from viper.authoring import experiment, input, plan, replicate, stage, variant
from viper.config import DiagnosticConfig
from viper.ontology import ArtifactRef
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, diagnostic

from experiments.gnn_neighborhood_verified.measures import (
    gradient_slack,
    suppression_rate,
)
from experiments.gnn_neighborhood_verified.placement.neighbors import budget


def replay(raw: bytes) -> dict[str, Any]:
    data = json.loads(raw)
    arm = data["arm"]
    tags = {"B": ["pre"], "C": ["post"], "D": ["pre", "post"]}[arm]
    counts = dict.fromkeys(tags, 0)
    rows = data["steps"]
    if len(rows) != 70:
        raise ValueError("incomplete epoch")
    bounds = []
    for i, r in enumerate(rows, 1):
        if (
            r["step"] != i
            or r["hidden_retrieval_max"] != 0
            or list(r["branches"]) != (tags if i >= 45 else [])
        ):
            raise ValueError(i)
        if i < 45:
            continue
        for tag in tags:
            h = r["branches"][tag]
            expected = budget(r["blocks"], tag, 1 / len(tags), i)
            if any(h[k] != v for k, v in expected.items()):
                raise ValueError("decision drift")
            counts[tag] += int(i >= 57 and h["weight"] == 0)
        for key, b in r["blocks"].items():
            v = r["dose"][key]
            ref = Fraction(b.get("ref", 0))
            terms = [
                Fraction(b.get(t, 0) * r["branches"].get(t, {}).get("weight", 0))
                for t in ("pre", "post")
            ]
            if (
                v["reference"] != ref
                or v["gross"] != float(sum(terms))
                or v["net"] < 0
                or v["net"] > 1.00001 * v["gross"] + 1e-12
            ):
                raise ValueError(key)
            bounds.append((ref - 4 * sum(terms), i, key, ref, *terms))
    minimum, step, key, ref, pre, post = min(bounds)
    if minimum < 0:
        raise ValueError("negative slack")
    unit = max(x.denominator for x in (ref, pre, post))
    return dict(
        counts=counts,
        step=step,
        block=key,
        unit=unit,
        values=[int(v * unit) for v in (ref, pre, post)],
        pause=any(2 * v > 14 for v in counts.values()),
    )


@diagnostic(config=DiagnosticConfig)
def check_gate(context: StageContext[DiagnosticConfig]) -> None:
    raw = context.input_file("evidence").read_bytes()
    replayed = replay(raw)
    results = {}
    for tag, n in replayed["counts"].items():
        m = context.evaluate(suppression_rate, n, 14, require_certified=True)
        if m.exact("value") != Fraction(n, 14):
            raise ValueError("rate")
        results[tag] = m.ref.digest
    a, b, c = replayed["values"]
    slack = context.evaluate(gradient_slack, a, b, c, require_certified=True)
    if slack.exact("value") != a - 4 * (b + c):
        raise ValueError("slack")
    results["slack"] = slack.ref.digest
    context.outputs["receipt"].write_text(
        json.dumps(
            dict(replayed, results=results, source=hashlib.sha256(raw).hexdigest())
        )
    )


def main(arm: str, seed: int) -> None:
    if arm not in ("B", "C", "D") or seed not in range(123464, 123467):
        raise ValueError
    folder = Path(f"inputs/gnn_fresh/fit_{arm}/b_{seed}")
    path = folder / "gate.json"
    steps = [
        json.loads(v) for v in (folder / "steps.jsonl").read_text().splitlines()[:70]
    ]
    raw = json.dumps(dict(arm=arm, seed=seed, steps=steps), allow_nan=False).encode()
    path.write_bytes(raw)
    expected = replay(raw)
    job = stage(
        check_gate,
        stage_id="check_gate",
        inputs=(input("evidence", path=path.as_posix(), data_role=DataRole.TRAIN),),
        outputs={
            "receipt": output(relative_path="receipt.json", data_role=DataRole.TRAIN)
        },
        computations=(suppression_rate, gradient_slack),
        file_access="declared",
        reuse="never",
    )
    study = experiment(
        experiment_id=f"gnn_gate_{arm.lower()}_{seed}",
        variants=(variant("pilot", stages=(job,), estimator=job.outputs["receipt"]),),
        replicates=(replicate(seed=seed),),
    )
    run = execution.run(plan(experiment=study, framework="numpy"))
    r = json.loads(artifact(run.run_id, "receipt", stage="check_gate").read_bytes())
    citations = {
        n.citation.digest
        for n in api.lineage(run=run.run_id).nodes
        if n.kind == "metric_result" and n.citation is not None
    }
    if (
        set(r["results"].values()) != citations
        or r["source"] != hashlib.sha256(raw).hexdigest()
        or any(r[k] != v for k, v in expected.items())
    ):
        raise ValueError("lineage")
    a, b, c = r["values"]
    for name, digest in r["results"].items():
        if metrics.load(ArtifactRef(digest=digest)).exact("value") != (
            a - 4 * (b + c) if name == "slack" else Fraction(r["counts"][name], 14)
        ):
            raise ValueError(name)
    print(json.dumps(dict(run=run.run_id, arm=arm, seed=seed, **r)), flush=True)
    if r["pause"]:
        sys.exit(8)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
