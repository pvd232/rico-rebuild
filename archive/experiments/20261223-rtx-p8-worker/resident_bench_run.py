"""Run the optimizer-free old/new timing comparison through VIPER."""

import base64
import hashlib
import json
import re
import shlex
import subprocess

from viper import api, execution
from viper.authoring import input, plan, stage
from viper.config import BuildConfig
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, build

SOURCES = ("resident_gate", "resident_decoder", "resident_benchmark")


@build(config=BuildConfig)
def measure(context: StageContext[BuildConfig]) -> None:
    worker = json.loads(context.input_file("worker").read_bytes())
    vm, zone = worker["name"], worker["zone"]
    if not re.fullmatch(r"vp-gpu-\d+-\d+", vm) or zone != "asia-east1-a":
        raise ValueError("Unrecognized benchmark worker")
    source = {name: context.input_file(name).read_bytes() for name in SOURCES}
    digest = hashlib.sha256(b"".join(source.values())).hexdigest()
    deploy = "\n".join(
        f"printf %s {base64.b64encode(data).decode()} | base64 -d > {name}.py"
        for name, data in source.items()
    )
    script = f"""set -euo pipefail
umask 077
test "$(hostname -s)" = {vm}
test "$(id -un)" = machina
test "$(curl -fsS -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/email)" = vp-worker@jep-casanare-03.iam.gserviceaccount.com
cd ~/p8
exec 8>queue.lock
flock -n 8
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
mkdir -p resident-speed-{digest}
cd resident-speed-{digest}
{deploy}
export VIRTUAL_ENV="$HOME/p8/g/env" PATH="$HOME/p8/g/env/bin:$PATH"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=0
headers="$HOME/p8/resident-toolchain/Python-3.13.15"
export CPATH="$headers/Include:$headers"
export TRITON_CACHE_DIR="$HOME/p8/resident-toolchain/triton-cache"
test "$(command -v python)" = "$VIRTUAL_ENV/bin/python"
python resident_benchmark.py > result.json
cat result.json
"""
    result = subprocess.run(
        [
            "gcloud", "compute", "ssh", "machina@" + vm, "--tunnel-through-iap",
            "--project=jep-casanare-03", "--zone=" + zone,
            "--account=pvd2112@columbia.edu", "--command=bash -c " + shlex.quote(script),
        ],
        capture_output=True, text=True, timeout=110, check=False,
    )
    if result.returncode:
        raise RuntimeError(result.stderr[-4000:])
    metrics = json.loads(result.stdout)
    metrics.update(instance=vm, zone=zone, source_sha256=digest)
    context.outputs["timing"].write_text(json.dumps(metrics, indent=2))


def main() -> None:
    stage_spec = stage(
        measure,
        stage_id="p8_resident_no_optimizer_benchmark",
        inputs=(
            input("worker", path="inputs/resident-speed-worker.json", data_role=DataRole.TRAIN),
            *(input(name, path=f"{name}.py", data_role=DataRole.TRAIN) for name in SOURCES),
        ),
        outputs={"timing": output(relative_path="timing.json", data_role=DataRole.BENCHMARK)},
    )
    run = execution.run(plan(stage=stage_spec, framework="numpy", seed=123466))
    print(api.verify_run(run=run.path).run_id)
    print(run.outputs["timing"].read_text())


if __name__ == "__main__":
    main()
