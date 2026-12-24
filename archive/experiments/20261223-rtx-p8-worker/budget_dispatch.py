"""Submit the predeclared cell-budget grid from a VIPER stage."""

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
    "cpu": ("vp-gpu-1798023443-195819080893223", "europe-west1-d"),
    "cuda": ("vp-gpu-1798023667-267354962144025", "us-east5-b"),
}


@build(config=BuildConfig)
def submit(context: StageContext[BuildConfig]) -> None:
    device = context.input_file("device").read_bytes().decode()
    vm, zone = WORKERS[device]
    script = context.input_file("code").read_bytes()
    key = hashlib.sha256(script).hexdigest()
    cmd = f"""set -euo pipefail
cd ~/gnn_retrieval
base=$PWD
test "$(hostname -s)" = {vm}
test "$(id -un)" = machina
test -f inputs.checked
test -f obs.ready
test "$(curl -fsS -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/email)" = vp-worker@jep-casanare-03.iam.gserviceaccount.com
if test -s budget.pid; then
  grep -qx {key} budget.key
else
  if test {device} = cuda; then test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"; fi
  umask 077
  source env.sh >/dev/null
  echo {base64.b64encode(script).decode()} | base64 -d >budget_probe.py
  echo {key} >budget.key
  export BUDGET_DEVICE={device}
  export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
  if test {device} = cpu; then export CUDA_VISIBLE_DEVICES=""; fi
  nohup bash -c 'set -euo pipefail
    env/bin/python budget_probe.py
    tar cf budget.tar budget_output budget_probe.py
    sha256sum budget.tar >budget.sha
    gcloud --account=vp-worker@jep-casanare-03.iam.gserviceaccount.com --project=jep-casanare-03 storage cp --no-clobber budget.tar budget.sha gs://vp-7abedf2190d7f262fa7880e6b27ab921/vp/recovery/7abedf2190d7f262fa7880e6b27ab921/rico-info-1223/budget/{key}/
    echo ARCHIVED' >budget.log 2>&1 </dev/null &
  echo $! >budget.pid
fi
cat budget.pid"""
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
                key=key,
                device=device,
                budget=27200,
                grid=[[425, 64], [850, 32], [1700, 16]],
                seeds=[1223, 1224, 1225],
                model="PrivilegedTeacher + ridge; ridge and cosine 32-NN probes",
                status="submitted",
            )
        )
    )


def main(device: str) -> None:
    Path("inputs/device.txt").write_text(device)
    job = stage(
        submit,
        stage_id="budget_dispatch",
        inputs=(
            input("device", path="inputs/device.txt", data_role=DataRole.TRAIN),
            input("code", path="budget_probe.py", data_role=DataRole.TRAIN),
        ),
        outputs={
            "submission": output(
                relative_path="submission.json", data_role=DataRole.TRAIN
            )
        },
        reuse="never",
    )
    run = execution.run(
        plan(stage=job, seed=1223, output="submission", framework="numpy")
    )
    print(api.verify_run(run=run.path).run_id, run.outputs["submission"].read_bytes())


if __name__ == "__main__":
    main(sys.argv[1])
