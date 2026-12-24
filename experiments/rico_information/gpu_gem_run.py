"""Submit the same-GEM G refit on prepared RTX workers through VIPER."""

import hashlib
import io
import json
import shlex
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

from viper import api, execution
from viper.authoring import input, plan, stage
from viper.config import BuildConfig
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, build

WORKERS = {
    "us": ("vp-gpu-1798041580-39511620064628", "us-central1-b", "5891280675872854302", (123464,)),
    "eu": ("vp-gpu-1798041526-134524808300232", "europe-west10-b", "5544409586515464531", (123465, 123466)),
}
ROOT = Path("experiments/rico_information")
ARCHIVE_SHA = "c5e8a8143d069699d706d476e111cd7f08d90ac1eb3eadeac4b842ee66176f06"


def pack(context: StageContext[BuildConfig]) -> bytes:
    frozen = context.input_file("frozen").read_bytes()
    if hashlib.sha256(frozen).hexdigest() != ARCHIVE_SHA:
        raise ValueError("The archived P7 source bundle differs")
    files = {
        path: context.input_file(name).read_bytes()
        for path, name in (("gpu_gem_fit.sh", "fit"), ("gpu_gem_prepare.py", "prepare"))
    }
    with zipfile.ZipFile(io.BytesIO(frozen)) as source:
        files.update({
            name: source.read(name)
            for name in source.namelist()
            if name in ("variant.py", "rebuild.py") or (name.startswith("placement/") and name.endswith(".py"))
        })
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name, raw in sorted(files.items()):
            entry = tarfile.TarInfo(name)
            entry.size = len(raw)
            entry.mode = 0o600
            archive.addfile(entry, io.BytesIO(raw))
    return buffer.getvalue()


@build(config=BuildConfig)
def submit(context: StageContext[BuildConfig]) -> None:
    worker = context.input_file("worker").read_text().strip()
    vm, zone, instance, seeds = WORKERS[worker]
    bundle = pack(context)
    digest = hashlib.sha256(bundle).hexdigest()
    seed_args = " ".join(map(str, seeds))
    command = f"""set -euo pipefail
umask 077
meta() {{ curl -fsS -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/"$1"; }}
test "$(hostname -s)" = {vm}
test "$(meta instance/id)" = {instance}
test "$(meta project/project-id)" = jep-casanare-03
test "$(meta instance/service-accounts/default/email)" = vp-worker@jep-casanare-03.iam.gserviceaccount.com
cd ~/p8
test -f g/inputs.checked
test -f g/obs.ready
mkdir -p gem-match-{digest}
cd gem-match-{digest}
exec 9>submit.lock
flock -n 9
cat > bundle.part
echo '{digest}  bundle.part' | sha256sum -c --quiet
mv bundle.part bundle.tar
if ! test -s pid; then
    tar xf bundle.tar
    test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
    nohup bash -c 'exec 8>../queue.lock; flock -n 8 || exit 12; bash gpu_gem_fit.sh "$PWD" {seed_args}; status=$?; echo "$status" >exit; exit "$status"' >fit.log 2>&1 </dev/null 9>&- &
    echo $! >pid
fi
cat pid
"""
    result = subprocess.run(
        [
            "gcloud", "compute", "ssh", "machina@" + vm, "--tunnel-through-iap",
            "--project=jep-casanare-03", "--zone=" + zone, "--ssh-flag=-T",
            "--account=pvd2112@columbia.edu", "--command=bash -c " + shlex.quote(command),
        ],
        input=bundle, capture_output=True, timeout=70, check=False,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace")[-4500:])
    receipt = dict(
        worker=worker, instance=vm, instance_id=instance, zone=zone, seeds=seeds,
        directory=f"p8/gem-match-{digest}", pid=int(result.stdout), anchor="same-GEM",
    )
    context.outputs["receipt"].write_text(json.dumps(receipt, indent=2))


def main(worker: str) -> None:
    path = ROOT / f"gpu_gem_{worker}.txt"
    path.write_text(worker + "\n")
    files = {
        "worker": path, "fit": ROOT / "gpu_gem_fit.sh",
        "prepare": ROOT / "gpu_gem_prepare.py", "frozen": ROOT / "external/gpu01.zip",
    }
    job = stage(
        submit, stage_id="same_gem_cuda_refit",
        inputs=tuple(input(key, path=str(value), data_role=DataRole.TRAIN) for key, value in files.items()),
        outputs={"receipt": output(relative_path="receipt.json", data_role=DataRole.TRAIN)},
        reuse="never",
    )
    run = execution.run(plan(stage=job, framework="numpy", seed=WORKERS[worker][3][0]))
    receipt = json.loads(run.outputs["receipt"].read_bytes())
    receipt["run"] = str(api.verify_run(run=run.path).run_id)
    local = Path.home() / "Library/Application Support/RICO/info-1223/gem"
    (local / f"same-gem-{worker}.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
