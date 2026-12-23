"""Record the one-RTX CUDA gate preflight as a VIPER result."""

import base64
import hashlib
import json
import shlex
import subprocess
import sys

from viper import api, execution
from viper.authoring import input, plan, stage
from viper.config import BuildConfig
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, build

WORKERS = {
    123464: ("vp-gpu-1798031865-85640134656390", "asia-east1-a"),
    123465: ("vp-gpu-1798031864-240990970670297", "us-central1-b"),
    123466: ("vp-gpu-1798031864-110730403115743", "europe-west4-a"),
}


@build(config=BuildConfig)
def preflight(context: StageContext[BuildConfig]) -> None:
    seed = int(context.input_file("seed").read_text())
    vm, zone = WORKERS[seed]
    sources = {
        f"{name}.py": context.input_file(name).read_bytes()
        for name in ("resident_gate", "resident_teacher", "resident_decoder", "check_gate")
    }
    request = hashlib.sha256(str(seed).encode() + b"".join(sources.values())).hexdigest()
    deploy = "\n".join(
        f"printf %s {base64.b64encode(raw).decode()} | base64 -d > {name}"
        for name, raw in sources.items()
    )
    command = f"""set -euo pipefail
umask 077
test "$(hostname -s)" = {vm}
test "$(id -un)" = machina
test "$(curl -fsS -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/email)" = vp-worker@jep-casanare-03.iam.gserviceaccount.com
cd ~/p8
exec 8>queue.lock
flock -n 8
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
mkdir -p resident-preflight-{request}
cd resident-preflight-{request}
{deploy}
export CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=0
export VIRTUAL_ENV="$HOME/p8/g/env" PATH="$HOME/p8/g/env/bin:$PATH"
headers="$HOME/p8/resident-toolchain/Python-3.13.15"
test -f "$headers/pyconfig.h"
export CPATH="$headers/Include:$headers"
export TRITON_CACHE_DIR="$HOME/p8/resident-toolchain/triton-cache"
test "$(command -v python)" = "$VIRTUAL_ENV/bin/python"
python check_gate.py {seed} > result.json
cat result.json
"""
    result = subprocess.run(
        [
            "gcloud", "compute", "ssh", "machina@" + vm,
            "--zone=" + zone, "--project=jep-casanare-03",
            "--account=pvd2112@columbia.edu", "--tunnel-through-iap",
            "--command=bash -c " + shlex.quote(command),
        ],
        capture_output=True, text=True, timeout=100, check=False,
    )
    if result.returncode:
        raise RuntimeError(result.stderr[-4000:])
    payload = json.loads(result.stdout)
    if payload["seed"] != seed:
        raise ValueError("Returned seed differs from the request")
    payload.update(instance=vm, zone=zone, request_sha256=request)
    context.outputs["result"].write_text(json.dumps(payload, indent=2))


def main(seed: int) -> None:
    if seed not in WORKERS:
        raise ValueError("Expected a registered P7 seed")
    job = stage(
        preflight, stage_id="p8_resident_gate_preflight",
        inputs=(input("seed", path=f"resident_seed_{seed}.txt", data_role=DataRole.TRAIN), *(
            input(name, path=f"{name}.py", data_role=DataRole.TRAIN)
            for name in ("resident_gate", "resident_teacher", "resident_decoder", "check_gate")
        )),
        outputs={"result": output(relative_path="result.json", data_role=DataRole.BENCHMARK)},
    )
    run = execution.run(plan(stage=job, framework="numpy", seed=seed))
    verified = api.verify_run(run=run.path)
    print(verified.run_id)
    print(run.outputs["result"].read_text())


if __name__ == "__main__":
    main(int(sys.argv[1]))
