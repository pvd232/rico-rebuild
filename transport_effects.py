"""Attribute the transport contrast to individual, seed-paired perturbations."""

import io
import json
from pathlib import Path

import numpy as np
from viper import api, artifact, execution
from viper.authoring import input, plan, stage
from viper.config import BuildConfig
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, build

PARENT = "01MAH8FGPHV32Z9K0TZ26QBM8X"


@build(config=BuildConfig)
def decompose(context: StageContext[BuildConfig]) -> None:
    result = {}
    with np.load(io.BytesIO(context.input_file("scores").read_bytes())) as data:
        for split in ("tune", "hold"):
            names = data[split]
            for mode in ("original", "mean"):
                w = data[f"{split}_W_0_1223_{mode}"]
                for label, other in (("P", f"P_0_1223_{mode}"), ("baseline", mode)):
                    diff = w - data[f"{split}_{other}"]
                    delta = diff.mean(0)
                    order = np.argsort(-delta, kind="stable")
                    result[f"{split}_{mode}_{label}"] = dict(
                        n=len(names),
                        mean=delta.mean(),
                        median=np.median(delta),
                        wins=int((delta > 0).sum()),
                        unanimous=int((diff > 0).all(0).sum()),
                        without_top5=delta[order[5:]].mean(),
                        without_top10=delta[order[10:]].mean(),
                        rows=[
                            dict(
                                gene=str(names[i]),
                                delta=delta[i],
                                seeds=diff[:, i].tolist(),
                                w=w[:, i].mean(),
                                comparator=data[f"{split}_{other}"][:, i].mean(),
                            )
                            for i in order
                        ],
                    )
    context.outputs["effects"].write_text(
        json.dumps(dict(parent=PARENT, results=result), allow_nan=False)
    )


def main() -> None:
    path = Path("inputs/paired_scores.npz")
    path.write_bytes(
        artifact(PARENT, "scores", stage="paired_cell_scores").read_bytes()
    )
    job = stage(
        decompose,
        stage_id="transport_effects",
        inputs=(input("scores", path=str(path), data_role=DataRole.BENCHMARK),),
        outputs={
            "effects": output(
                relative_path="effects.json", data_role=DataRole.BENCHMARK
            )
        },
        file_access="declared",
    )
    run = execution.run(plan(stage=job, seed=1221, output="effects", framework="numpy"))
    print(api.verify_run(run=run.path).run_id)
    data = json.loads(run.outputs["effects"].read_bytes())
    Path("../transport_effects.json").write_text(json.dumps(data, indent=2))
    for k, v in data["results"].items():
        if k.startswith("hold"):
            rows = v.pop("rows")
            print(
                k, v, [(r["gene"], round(r["delta"], 4)) for r in rows[:5] + rows[-3:]]
            )


if __name__ == "__main__":
    main()
