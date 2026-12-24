"""Submit the source-bound resident P7 experiment via VIPER."""

import hashlib
import io
import json
import re
import shlex
import subprocess
import sys
import tarfile
from pathlib import Path

from viper import api, execution
from viper.authoring import input, plan, stage
from viper.config import BuildConfig
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, build

WORKER_SOURCE = (
    "resident_calibration.py", "resident_decoder.py", "resident_experiment.py",
    "resident_gate.py", "resident_graph.py", "resident_initialization.py",
    "resident_inputs.py", "resident_objective.py", "resident_p7_fit.py",
    "resident_predictor.py", "resident_query.py", "resident_score.py",
    "resident_teacher.py", "resident_worker.py",
)


@build(config=BuildConfig)
def submit(context: StageContext[BuildConfig]) -> None:
    worker = json.loads(context.input_file("worker").read_bytes())
    vm, zone, instance = worker["name"], worker["zone"], worker["id"]
    if (
        worker["project"] != "jep-casanare-03"
        or not re.fullmatch(r"vp-gpu-\d+-\d+", vm)
        or not re.fullmatch(r"[a-z0-9-]+", zone)
        or not re.fullmatch(r"\d+", instance)
    ):
        raise ValueError("Invalid RTX worker receipt")
    seed = int(context.input_file("seed").read_text())
    if seed not in (123464, 123465, 123466):
        raise ValueError("Seed lies outside the registered paired set")
    files = {
        "code": "code.tar",
        "generated": "generated.tar",
        "tune": "tune.npz",
        "hold": "hold.npz",
    }
    bundle = io.BytesIO()
    with tarfile.open(fileobj=bundle, mode="w") as archive:
        for name, filename in files.items():
            raw = context.input_file(name).read_bytes()
            entry = tarfile.TarInfo(filename)
            entry.size = len(raw)
            entry.mode = 0o600
            archive.addfile(entry, io.BytesIO(raw))
    payload = bundle.getvalue()
    digest = hashlib.sha256(payload + str(seed).encode()).hexdigest()
    payload_digest = hashlib.sha256(payload).hexdigest()
    command = f"""set -euo pipefail
umask 077
test "$(hostname -s)" = {vm}
test "$(id -un)" = machina
meta() {{ curl -fsS -H 'Metadata-Flavor: Google' "http://metadata.google.internal/computeMetadata/v1/$1"; }}
test "$(meta instance/id)" = {instance}
test "$(meta project/project-id)" = jep-casanare-03
test "$(meta instance/service-accounts/default/email)" = vp-worker@jep-casanare-03.iam.gserviceaccount.com
cd "$HOME/p8"
test -f g/inputs.checked
mkdir -p "resident-fit-{digest}"
cd "resident-fit-{digest}"
exec 9>submission.lock
flock -w 30 9
cat > inputs.tar.part
echo '{payload_digest}  inputs.tar.part' | sha256sum --check --quiet
mv inputs.tar.part inputs.tar
if ! test -s pid; then
    tar xf inputs.tar
    tar xf code.tar
    tar xf generated.tar
    mkdir -p audit
    cat > run.sh <<'SCRIPT'
set -euo pipefail
umask 077
trap 'code=$?; printf "%s\\n" "$code" > exit.part; mv exit.part exit' EXIT
exec 8>../queue.lock
flock -n 8
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
export VIRTUAL_ENV="$HOME/p8/g/env" PATH="$HOME/p8/g/env/bin:$PATH"
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/generated/lib:$PWD/generated:$HOME/p8/g:$PWD"
export V2_OUT="$PWD/audit" V2_ARM=G
headers="$HOME/p8/resident-toolchain/Python-3.13.15"
export CPATH="$headers/Include:$headers"
export TRITON_CACHE_DIR="$HOME/p8/resident-toolchain/triton-cache"
test "$(command -v python)" = "$VIRTUAL_ENV/bin/python"
python resident_worker.py {seed}
SCRIPT
    nohup bash run.sh > fit.log 2>&1 </dev/null 9>&- &
    printf '%s\\n' "$!" > pid
fi
cat pid
"""
    result = subprocess.run(
        [
            "gcloud", "compute", "ssh", "machina@" + vm, "--tunnel-through-iap",
            "--project=jep-casanare-03", "--zone=" + zone, "--ssh-flag=-T",
            "--account=pvd2112@columbia.edu", "--command=bash -c " + shlex.quote(command),
        ],
        input=payload, capture_output=True, timeout=180, check=False,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace")[-5000:])
    pid = int(result.stdout)
    receipt = {
        "state": "submitted", "seed": seed, "instance": vm, "instance_id": instance,
        "zone": zone, "pid": pid, "request_sha256": digest,
        "directory": f"p8/resident-fit-{digest}",
    }
    context.outputs["submission"].write_text(json.dumps(receipt, indent=2))


def main(seed: int) -> None:
    subprocess.run(
        ["git", "archive", "--format=tar", "-o", "inputs/resident-fit/code.tar", "HEAD", *WORKER_SOURCE],
        check=True,
    )
    stage_spec = stage(
        submit, stage_id="p8_resident_actual_fit",
        inputs=(
            input("seed", path=f"resident_seed_{seed}.txt", data_role=DataRole.TRAIN),
            input("worker", path="inputs/resident-fit/worker.json", data_role=DataRole.TRAIN),
            input("code", path="inputs/resident-fit/code.tar", data_role=DataRole.TRAIN),
            input("generated", path="inputs/resident-fit/generated.tar", data_role=DataRole.TRAIN),
            input("tune", path="inputs/resident-fit/tune.npz", data_role=DataRole.BENCHMARK),
            input("hold", path="inputs/resident-fit/hold.npz", data_role=DataRole.BENCHMARK),
        ),
        outputs={"submission": output(relative_path="submission.json", data_role=DataRole.BENCHMARK)},
        reuse="never",
    )
    run = execution.run(plan(stage=stage_spec, framework="numpy", seed=seed))
    receipt = json.loads(run.outputs["submission"].read_text())
    receipt["viper_run"] = str(api.verify_run(run=run.path).run_id)
    local = Path("../resident-active")
    local.mkdir(exist_ok=True)
    destination = local / f"{seed}.json"
    destination.write_text(json.dumps(receipt, indent=2))
    print(destination.resolve())
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main(int(sys.argv[1]))
