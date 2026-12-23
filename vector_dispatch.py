"""Dispatch paired capped-cell fits through VIPER using the pinned RTX workers."""

import base64
import hashlib
import json
import re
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
    config = context.input_file("seed").read_bytes()
    seed, vm, zone, queue = json.loads(config)
    if not re.fullmatch(r"vp-gpu-\d+-\d+", vm) or not re.fullmatch(r"[a-z0-9-]+", zone):
        raise ValueError("Invalid worker")
    if not re.fullmatch(r"(?:122[345]:12346[456]:(?:pair|gauss) ?)+", queue):
        raise ValueError("Invalid queue")
    code = context.input_file("vector").read_bytes()
    script = context.input_file("runner").read_bytes()
    key = hashlib.sha256(code + script + config).hexdigest()
    cmd = f"""set -eu
cd ~/gnn_retrieval
test "$(hostname -s)" = {vm}
test -f obs.ready
if test -s redraw.pid; then
    grep -qx {key} redraw.key
else
    umask 077
    echo {key} >redraw.key
    echo {base64.b64encode(code).decode()} | base64 -d >redraw_variant.py
    echo {base64.b64encode(script).decode()} | base64 -d >redraw_fit.sh
    nohup bash redraw_fit.sh {vm} {queue} >redraw.log 2>&1 </dev/null &
    echo $! >redraw.pid
fi
cat redraw.pid"""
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
                slot=seed,
                key=key,
                source="P_32",
                queue=queue,
                status="submitted",
            )
        )
    )


def main(seed: int, vm: str, zone: str, queue: str) -> None:
    paths = {
        "vector": "vector_variant.py",
        "runner": "vector_fit.sh",
        "seed": f"inputs/redraw{seed}.json",
    }
    Path(paths["seed"]).write_text(json.dumps([seed, vm, zone, queue]))
    job = stage(
        dispatch,
        stage_id=f"dispatch_redraw_{seed}",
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

    main(int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4])
