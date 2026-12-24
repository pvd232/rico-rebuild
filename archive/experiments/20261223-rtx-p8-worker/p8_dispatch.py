"""Freeze and submit the single-seed P7 routing screen via VIPER."""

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

WORKERS = {
    1: (
        "vp-gpu-1798031864-240990970670297",
        "us-central1-b",
        ["p7", "evidence", "dropout"],
    ),
    2: (
        "vp-gpu-1798031865-85640134656390",
        "asia-east1-a",
        ["competitive", "null", "cross"],
    ),
    3: (
        "vp-gpu-1798031864-110730403115743",
        "europe-west4-a",
        ["fixed", "residual", "decorrelate"],
    ),
}
ROOT = Path("../p8")
WORKERS[4] = (*WORKERS[2][:2], ["p7", "dropout"])
WORKERS[6] = (*WORKERS[3][:2], ["dropout", "p7"])
SEEDS = {4: 123464, 6: 123466}


@build(config=BuildConfig)
def dispatch(context: StageContext[BuildConfig]) -> None:
    slot = int(context.input_file("slot").read_bytes())
    vm, zone, arms = WORKERS[slot]
    router = context.input_file("router").read_bytes()
    worker = context.input_file("worker").read_bytes()
    parent = context.input_file("parent").read_bytes()
    seed = SEEDS.get(slot, 123465)
    prefix = f"replica_{seed}" if slot in SEEDS else "queue"
    key = hashlib.sha256(router + worker + parent + str(slot).encode()).hexdigest()
    command = f"""set -eu
cd ~/p8
test "$(hostname -s)" = {vm}
test -f g/inputs.checked
echo '{hashlib.sha256(parent).hexdigest()}  scores/P75/trial.json' | sha256sum --check --quiet
umask 077
if test -s {prefix}.pid; then
    grep -qx {key} {prefix}.key
else
    echo {key} >{prefix}.key
    echo {base64.b64encode(router).decode()} | base64 -d >p8_router.py
    echo {base64.b64encode(worker).decode()} | base64 -d >p8_fit.sh
    bash -n p8_fit.sh
    export P8_KEY={key} P8_SEED={seed}
    nohup bash p8_fit.sh {vm} {" ".join(arms)} >{prefix}.log 2>&1 </dev/null &
    echo $! >{prefix}.pid
fi
cat {prefix}.pid"""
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
            "--command=bash -c " + shlex.quote(command),
        ],
        capture_output=True,
        text=True,
        timeout=50,
        check=False,
    )
    if proc.returncode:
        raise RuntimeError(proc.stderr[-500:])
    context.outputs["receipt"].write_text(
        json.dumps(
            dict(
                vm=vm,
                zone=zone,
                arms=arms,
                key=key,
                pid=int(proc.stdout),
                parent=dict(json.loads(parent), seed=seed),
                router=hashlib.sha256(router).hexdigest(),
                primary="dropout minus p7"
                if slot in SEEDS
                else "null minus competitive",
                metric="paired adjusted Pearson, epoch 16",
                status="submitted",
            )
        )
    )


def main(slot: int) -> None:
    path = Path(f"inputs/p8_slot{slot}.txt")
    path.write_text(str(slot))
    parent = Path(f"inputs/p8_parent{slot}.json")
    parent.write_bytes(
        Path("../../activity-1223/gated-retry/scores/P75/trial.json").read_bytes()
    )
    files = dict(
        slot=str(path), router="p8_router.py", worker="p8_fit.sh", parent=str(parent)
    )
    job = stage(
        dispatch,
        stage_id=f"p8_dispatch_{slot}",
        inputs=tuple(
            input(k, path=v, data_role=DataRole.TRAIN) for k, v in files.items()
        ),
        outputs={
            "receipt": output(relative_path="receipt.json", data_role=DataRole.TRAIN)
        },
        reuse="never",
    )
    run = execution.run(
        plan(
            stage=job, seed=SEEDS.get(slot, 123465), output="receipt", framework="numpy"
        )
    )
    record = json.loads(run.outputs["receipt"].read_bytes())
    record["run"] = str(api.verify_run(run=run.path).run_id)
    (ROOT / f"job{slot}.json").write_text(json.dumps(record, indent=2))
    print(slot, record["run"], record["arms"])


if __name__ == "__main__":
    main(int(sys.argv[1]))
