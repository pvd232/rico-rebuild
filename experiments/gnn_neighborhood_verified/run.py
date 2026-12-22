"""Execute a new VIPER measurement. Refuse any mismatch with Lean replay."""

import hashlib
import json
import subprocess
from fractions import Fraction
from pathlib import Path

from viper import api, artifact, execution, metrics
from viper.authoring import experiment, input, plan, replicate, stage, variant
from viper.ontology import ArtifactRef
from viper.outputs import output
from viper.roles import DataRole

from experiments.gnn_neighborhood_verified.measures import (
    LEAN,
    audit_fit,
    neighbor_agreement,
)


def main() -> None:
    path = Path("inputs/gnn_fresh/bank.json")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != "93b74701a3c0b5e5508caf76868e1976e954de6ef413c3779075ec2175d3863e":
        raise ValueError("unreviewed FIT bank")
    metrics.compile_many(neighbor_agreement)
    certified_count = int(
        subprocess.check_output(
            ["lake", "env", "lean", "--run", "Recount.lean", str(path.resolve())],
            cwd=LEAN,
            text=True,
        )
    )
    job = stage(
        audit_fit,
        stage_id="audit_fit",
        inputs=(input("bank", path=path.as_posix(), data_role=DataRole.TRAIN),),
        outputs={
            "receipt": output(relative_path="receipt.json", data_role=DataRole.TRAIN)
        },
        computations=(neighbor_agreement,),
        file_access="declared",
        reuse="never",
    )
    study = experiment(
        experiment_id="gnn_neighborhood_verified",
        variants=(variant("initial", stages=(job,), estimator=job.outputs["receipt"]),),
        replicates=(replicate(seed=123464),),
    )
    run = execution.run(plan(experiment=study, framework="numpy"))
    print(run.run_id, flush=True)
    proof = json.loads(artifact(run.run_id, "receipt", stage="audit_fit").read_bytes())
    citations = {
        n.citation.digest
        for n in api.lineage(run=run.run_id).nodes
        if n.kind == "metric_result" and n.citation is not None
    }
    if (
        citations != {proof["result"]}
        or proof["bank"] != digest
        or proof["hits"] != certified_count
        or proof["slots"] != 27248
    ):
        raise ValueError("wrong run, bank, or independent count")
    ref = ArtifactRef(digest=proof["result"])
    if metrics.load(ref).exact("value") != Fraction(certified_count, 27248):
        raise ValueError("bad result")
    print(json.dumps(dict(run=run.run_id, **proof)), flush=True)


if __name__ == "__main__":
    main()
