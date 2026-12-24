"""Dispatch and verify the resident scorer against frozen P8 packets."""

import hashlib
import io
import json
import re
import shlex
import subprocess
import tarfile

from viper import api, execution
from viper.authoring import input, plan, stage
from viper.config import BuildConfig
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, build

FILES = {
    "resident_decoder": "resident_decoder.py",
    "resident_graph": "resident_graph.py",
    "resident_predictor": "resident_predictor.py",
    "resident_score": "resident_score.py",
    "resident_teacher": "resident_teacher.py",
    "resident_replay": "resident_replay.py",
    "replicas": "replicas.zip",
    "tune": "tune.npz",
    "hold": "hold.npz",
}


@build(config=BuildConfig)
def dispatch(context: StageContext[BuildConfig]) -> None:
    worker = json.loads(context.input_file("worker").read_bytes())
    vm, zone = worker["name"], worker["zone"]
    if not re.fullmatch(r"vp-gpu-\d+-\d+", vm) or zone != "asia-east1-a":
        raise ValueError("Unrecognized RTX replay worker")
    bundle = io.BytesIO()
    with tarfile.open(fileobj=bundle, mode="w") as archive:
        for name, target in FILES.items():
            raw = context.input_file(name).read_bytes()
            entry = tarfile.TarInfo(target)
            entry.size = len(raw)
            entry.mode = 0o600
            archive.addfile(entry, io.BytesIO(raw))
    payload = bundle.getvalue()
    digest = hashlib.sha256(payload).hexdigest()
    script = f"""set -euo pipefail
umask 077
test "$(hostname -s)" = {vm}
test "$(id -un)" = machina
test "$(curl -fsS -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/email)" = vp-worker@jep-casanare-03.iam.gserviceaccount.com
cd ~/p8
exec 8>queue.lock
flock -w 25 8
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
mkdir -p resident-score-{digest}
cd resident-score-{digest}
cat > inputs.tar
echo '{digest}  inputs.tar' | sha256sum --check --quiet
tar xf inputs.tar
export VIRTUAL_ENV="$HOME/p8/g/env" PATH="$HOME/p8/g/env/bin:$PATH"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=0
headers="$HOME/p8/resident-toolchain/Python-3.13.15"
export CPATH="$headers/Include:$headers"
export TRITON_CACHE_DIR="$HOME/p8/resident-toolchain/triton-cache"
test "$(command -v python)" = "$VIRTUAL_ENV/bin/python"
python resident_replay.py > result.json
cat result.json
"""
    result = subprocess.run(
        [
            "gcloud", "compute", "ssh", "machina@" + vm, "--tunnel-through-iap",
            "--project=jep-casanare-03", "--zone=" + zone, "--ssh-flag=-T",
            "--account=pvd2112@columbia.edu", "--command=bash -c " + shlex.quote(script),
        ],
        input=payload, capture_output=True, timeout=150, check=False,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace")[-5000:])
    metrics = json.loads(result.stdout)
    metrics.update(instance=vm, zone=zone, input_sha256=digest)
    context.outputs["result"].write_text(json.dumps(metrics, indent=2))


def main() -> None:
    stage_spec = stage(
        dispatch, stage_id="p8_cuda_frozen_score_replay",
        inputs=(
            input("worker", path="inputs/resident-speed-worker.json", data_role=DataRole.TRAIN),
            *(
                input(
                    name,
                    path=path if path.endswith(".py") else "inputs/resident-replay/" + path,
                    data_role=DataRole.BENCHMARK,
                )
                for name, path in FILES.items()
            ),
        ),
        outputs={"result": output(relative_path="result.json", data_role=DataRole.BENCHMARK)},
    )
    run = execution.run(plan(stage=stage_spec, framework="numpy", seed=123466))
    print(api.verify_run(run=run.path).run_id)
    print(run.outputs["result"].read_text())


if __name__ == "__main__":
    main()
