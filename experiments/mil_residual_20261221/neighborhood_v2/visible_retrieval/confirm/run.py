"""Run the paired assessment and require a verified VIPER lineage."""

import io
import json
import tarfile
from fractions import Fraction

from viper import api, artifact, execution, metrics
from viper.authoring import input, plan, stage
from viper.ontology import ArtifactRef
from viper.outputs import output
from viper.roles import DataRole

from confirm.assessment import DATA, ROOT, SOURCES, assess
from confirm.metrics import (
    attenuation_rate,
    clock_agreement,
    donor_summary,
    gradient_slack,
    mean_pearson,
    norm_bound,
    paired_change,
    suppression_rate,
    winning_fraction,
)
from confirm.readout import load
from confirm.validation import digest, require


def main() -> None:
    archive = ROOT / "inputs/paired.tar"
    with tarfile.open(archive, "w") as t:
        for name in (*SOURCES, *("inputs/" + n for n in DATA)):
            raw = (ROOT / name).read_bytes()
            info = tarfile.TarInfo(name)
            info.size = len(raw)
            t.addfile(info, io.BytesIO(raw))
    role = DataRole.TUNE
    s = stage(
        assess,
        stage_id="paired_visible",
        inputs=(input("archive", path="inputs/paired.tar", data_role=role),),
        computations=(
            mean_pearson,
            paired_change,
            winning_fraction,
            attenuation_rate,
            clock_agreement,
            donor_summary,
            norm_bound,
            suppression_rate,
            gradient_slack,
        ),
        outputs={
            k: output(relative_path=f, loader=load, data_role=role)
            for k, f in (
                ("summary", "report.json"),
                ("evidence", "evidence.tar"),
                ("proof", "Coefficients.lean"),
            )
        },
    )
    result = execution.run(
        plan(stage=s, seed=123464, output="summary", framework="numpy"),
        timeout_seconds=1200,
    )
    print(result.path, result.status, flush=True)
    require(result.status == "succeeded", "status")
    run = api.verify_run(run=result.path).run_id
    record = json.loads(artifact(run, "summary", stage="paired_visible").read_bytes())
    require(digest(archive) == record["archive"], "input archive")
    citations = {
        n.citation.digest
        for n in api.lineage(run=run).nodes
        if n.kind == "metric_result" and n.citation is not None
    }
    require(citations == {m["digest"] for m in record["metrics"].values()}, "lineage")
    for name, m in record["metrics"].items():
        measurement = metrics.load(ArtifactRef(digest=m["digest"]))
        require(measurement.exact("value") == Fraction(m["exact"]), name)
    print("VERIFIED", run, flush=True)


if __name__ == "__main__":
    main()
