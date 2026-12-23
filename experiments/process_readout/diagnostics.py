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


@diagnostic(config=DiagnosticConfig)
def paired(context: StageContext[DiagnosticConfig]) -> None:
    path = context.input_file("evidence")
    with np.load(io.BytesIO(path.read_bytes()), allow_pickle=False) as d:
        info = json.loads(str(d["metadata"]))
        values = []
        for key in ("target", "baseline", "candidate"):
            v = d[key].astype(np.float64)
            assert v.shape == (82, 5000) and np.isfinite(v).all()
            v -= v.mean(1, keepdims=True)
            values.append(v / np.linalg.norm(v, axis=1, keepdims=True))
        y, b, c = values
        before = (b * y).sum(1)
        after = (c * y).sum(1)
        delta = after - before
        assert abs(after.mean() - info["logged"]) < 1e-6
        ci = np.quantile(
            np.random.default_rng(34).choice(delta, (10000, 82)).mean(1), [0.025, 0.975]
        )
        info.update(
            tune=after.mean(),
            base=before.mean(),
            gain=delta.mean(),
            wins=int((delta > 0).sum()),
            ci=ci.tolist(),
            paired_delta=delta.tolist(),
            evidence_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
        context.outputs["receipt"].write_text(json.dumps(info, allow_nan=False))


def run(k: str) -> None:
    p = Path("inputs/process_readout") / (k + ".npz")
    with np.load(p) as z:
        seed = json.loads(str(z["metadata"]))["seed"]
    job = stage(
        paired,
        stage_id="paired",
        inputs=(input("evidence", path=p.as_posix(), data_role=DataRole.TUNE),),
        outputs={
            "receipt": output(relative_path="receipt.json", data_role=DataRole.TUNE)
        },
        file_access="declared",
        reuse="never",
    )
    study = experiment(
        experiment_id="process_readout_" + k.lower(),
        variants=(variant("epoch16", stages=(job,), estimator=job.outputs["receipt"]),),
        replicates=(replicate(seed=seed),),
    )
    result = execution.run(plan(experiment=study, framework="numpy"))
    api.verify_run(run=result.path)
    data = json.loads(artifact(result.run_id, "receipt", stage="paired").read_bytes())
    assert data["evidence_sha256"] == hashlib.sha256(p.read_bytes()).hexdigest()
    data["run"] = str(result.run_id)
    Path(k + ".json").write_text(json.dumps(data, indent=2))
    print(k, result.run_id, data["tune"], data["gain"], flush=True)
