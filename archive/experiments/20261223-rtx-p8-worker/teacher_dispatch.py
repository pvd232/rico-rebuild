"""Submit the three paired G teacher refits and keep the exact dispatch packet."""

import base64
import hashlib
import json
import shlex
import subprocess
import sys
from pathlib import Path

from viper import api, execution
from viper.authoring import input, plan, stage
from viper.config import BuildConfig
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, build

HOSTS = {
    123464: ("vp-gpu-1798027368-36591858690437", "us-central1-b"),
    123465: ("vp-gpu-1798027370-107156851440907", "asia-east1-a"),
    123466: ("vp-gpu-1798027395-113914584241042", "europe-west4-a"),
}
ARMS = ("attention", "moments", "mean")


@build(config=BuildConfig)
def dispatch(context: StageContext[BuildConfig]) -> None:
    seed = int(context.input_file("seed").read_bytes())
    vm, zone = HOSTS[seed]
    rotation = seed - 123464
    order = ARMS[rotation:] + ARMS[:rotation]
    code = context.input_file("trainer").read_bytes()
    script = context.input_file("runner").read_bytes()
    key = hashlib.sha256(code + script + str(seed).encode()).hexdigest()
    cmd = f"""set -eu
cd ~/gnn_retrieval
test "$(hostname -s)" = {vm}
grep -qx READY_FOR_FITS stage.log
umask 077
if test -s production.pid; then
    grep -qx {key} production.key
else
    echo {key} >production.key
    echo {base64.b64encode(code).decode()} | base64 -d >full_teacher.py
    echo {base64.b64encode(script).decode()} | base64 -d >full_teacher.sh
    bash -n full_teacher.sh
    nohup bash full_teacher.sh {vm} {seed} {" ".join(order)} >production.log 2>&1 </dev/null &
    echo $! >production.pid
fi
cat production.pid"""
    proc = subprocess.run(
        [
            "gcloud",
            "compute",
            "ssh",
            "machina@" + vm,
            "--zone=" + zone,
            "--account=pvd2112@columbia.edu",
            "--project=jep-casanare-03",
            "--tunnel-through-iap",
            "--command=bash -c " + shlex.quote(cmd),
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if proc.returncode:
        raise RuntimeError(proc.stderr[-500:])
    context.outputs["submission"].write_text(
        json.dumps(
            dict(
                vm=vm,
                zone=zone,
                seed=seed,
                order=order,
                key=key,
                pid=int(proc.stdout.strip()),
                code_sha=hashlib.sha256(code).hexdigest(),
                status="submitted",
                manifest="de578cdfbd51cb9ea2860b8adf49b2183ebe3797bb49a3368f79d6366b91d45d",
                primary="moments minus attention",
                secondary="moments minus mean",
                metric="paired mean HOLD Pearson, reliability adjusted",
                epoch=16,
            )
        )
    )


def main(seed: int) -> None:
    seed_path = Path(f"inputs/production_seed{seed}.txt")
    seed_path.write_text(str(seed))
    files = dict(
        seed=str(seed_path), trainer="full_teacher.py", runner="full_teacher.sh"
    )
    job = stage(
        dispatch,
        stage_id=f"production_teacher_{seed}",
        inputs=tuple(
            input(k, path=p, data_role=DataRole.TRAIN) for k, p in files.items()
        ),
        outputs={
            "submission": output(
                relative_path="submission.json", data_role=DataRole.TRAIN
            )
        },
        reuse="never",
    )
    run = execution.run(
        plan(stage=job, seed=seed, output="submission", framework="numpy")
    )
    rid = str(api.verify_run(run=run.path).run_id)
    Path(f"../production_{seed}.run").write_text(rid)
    print(rid, run.outputs["submission"].read_bytes())


if __name__ == "__main__":
    main(int(sys.argv[1]))
