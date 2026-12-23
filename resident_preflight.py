"""Record the one-RTX CUDA gate preflight as a VIPER result."""

import base64
import hashlib
import json
import shlex
import subprocess

from viper import api, execution
from viper.authoring import input, plan, stage
from viper.config import BuildConfig
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, build

VM = "vp-gpu-1798031864-110730403115743"
ZONE = "europe-west4-a"


@build(config=BuildConfig)
def preflight(context: StageContext[BuildConfig]) -> None:
    sources = {
        f"{name}.py": context.input_file(name).read_bytes()
        for name in ("resident_gate", "resident_teacher", "resident_decoder", "check_gate")
    }
    request = hashlib.sha256(b"".join(sources.values())).hexdigest()
    deploy = "\n".join(
        f"printf %s {base64.b64encode(raw).decode()} | base64 -d > {name}"
        for name, raw in sources.items()
    )
    command = f"""set -euo pipefail
umask 077
test "$(hostname -s)" = {VM}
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
python check_gate.py > result.json
cat result.json
"""
    result = subprocess.run(
        [
            "gcloud", "compute", "ssh", "machina@" + VM,
            "--zone=" + ZONE, "--project=jep-casanare-03",
            "--account=pvd2112@columbia.edu", "--tunnel-through-iap",
            "--command=bash -c " + shlex.quote(command),
        ],
        capture_output=True, text=True, timeout=100, check=False,
    )
    if result.returncode:
        raise RuntimeError(result.stderr[-4000:])
    payload = json.loads(result.stdout)
    payload.update(instance=VM, zone=ZONE, request_sha256=request)
    context.outputs["result"].write_text(json.dumps(payload, indent=2))


def main() -> None:
    job = stage(
        preflight, stage_id="p8_resident_gate_preflight",
        inputs=tuple(
            input(name, path=f"{name}.py", data_role=DataRole.TRAIN)
            for name in ("resident_gate", "resident_teacher", "resident_decoder", "check_gate")
        ),
        outputs={"result": output(relative_path="result.json", data_role=DataRole.BENCHMARK)},
    )
    run = execution.run(plan(stage=job, framework="numpy", seed=123466))
    verified = api.verify_run(run=run.path)
    print(verified.run_id)
    print(run.outputs["result"].read_text())


if __name__ == "__main__":
    main()
