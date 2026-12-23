"""Dispatch paired capped-cell fits through VIPER using the pinned RTX workers."""

import base64
import hashlib
import json
import shlex
import subprocess
from pathlib import Path

from viper import api, execution
from viper.authoring import input, plan, stage
from viper.config import BuildConfig
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, build

WORKERS = {
    123465: ("vp-gpu-1798021163-241965316628785", "us-central1-b", "P_8_1223"),
    123466: ("vp-gpu-1798021164-107162019073356", "asia-east1-a", "P_16_1224"),
}


@build(config=BuildConfig)
def dispatch(context: StageContext[BuildConfig]) -> None:
    seed = int(context.input_file("seed").read_bytes())
    vm, zone, reference = WORKERS[seed]
    code = context.input_file("vector").read_bytes()
    script = context.input_file("runner").read_bytes()
    key = hashlib.sha256(code + script + str(seed).encode()).hexdigest()
    cmd = f"""set -eu
cd ~/gnn_retrieval
test "$(hostname -s)" = {vm}
test -f obs.ready
grep -q QUEUE_COMPLETE job.log
if test -s vector.pid; then
    grep -qx {key} vector.key
else
    umask 077
    echo {key} >vector.key
    echo {base64.b64encode(code).decode()} | base64 -d >vector_variant.py
    echo {base64.b64encode(script).decode()} | base64 -d >vector_fit.sh
    nohup bash vector_fit.sh {reference} {seed} {vm} >vector.log 2>&1 </dev/null &
    echo $! >vector.pid
fi
cat vector.pid"""
    result = subprocess.run(
        [
            "gcloud",
            "compute",
            "ssh",
            f"machina@{vm}",
            "--zone=" + zone,
            "--project=jep-casanare-03",
            "--account=pvd2112@columbia.edu",
            "--tunnel-through-iap",
            "--command=bash -c " + shlex.quote(cmd),
        ],
        text=True,
        capture_output=True,
        timeout=50,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(result.stderr[-500:])
    context.outputs["submission"].write_text(
        json.dumps(
            dict(
                vm=vm,
                zone=zone,
                pid=int(result.stdout.strip()),
                seed=seed,
                key=key,
                source="P_16_1223",
                modes=["original", "mean"],
                status="submitted",
            )
        )
    )


def main(seed: int) -> None:
    paths = {
        "vector": "vector_variant.py",
        "runner": "vector_fit.sh",
        "seed": f"inputs/seed{seed}.txt",
    }
    Path(paths["seed"]).write_text(str(seed))
    job = stage(
        dispatch,
        stage_id=f"dispatch_cell16_{seed}",
        inputs=tuple(
            input(k, path=v, data_role=DataRole.TRAIN) for k, v in paths.items()
        ),
        outputs={
            "submission": output(
                relative_path="submission.json", data_role=DataRole.TRAIN
            )
        },
        reuse="never",
    )
    result = execution.run(
        plan(stage=job, seed=seed, output="submission", framework="numpy")
    )
    print(
        api.verify_run(run=result.path).run_id,
        result.outputs["submission"].read_bytes(),
    )


if __name__ == "__main__":
    import sys

    main(int(sys.argv[1]))
