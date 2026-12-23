"""Collect the same-GEM comparison through VIPER after training is frozen."""

import hashlib
import io
import json
import math
import re
import shlex
import subprocess
import sys
import tarfile
from pathlib import Path

from viper import api, artifact, execution
from viper.authoring import input, plan, stage
from viper.config import BuildConfig
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, build

ROOT = Path("experiments/rico_information")
RECEIPTS = Path.home() / "Library/Application Support/RICO/info-1223/gem"
OT_SOURCE = (
    "gs://vp-7abedf2190d7f262fa7880e6b27ab921/vp/recovery/7abedf2190d7f262fa7880e6b27ab921/"
    "rico-info-1223/vp-gpu-1798016981-210799135731690/run_original_G"
)


@build(config=BuildConfig)
def collect(context: StageContext[BuildConfig]) -> None:
    receipt = json.loads(context.input_file("fit").read_bytes())
    vm, zone, instance = receipt["instance"], receipt["zone"], receipt["instance_id"]
    work = receipt["directory"]
    seeds = tuple(receipt["seeds"])
    if (
        not re.fullmatch(r"vp-gpu-\d+-\d+", vm)
        or not re.fullmatch(r"[a-z0-9-]+", zone)
        or not re.fullmatch(r"\d+", instance)
        or not re.fullmatch(r"p8/gem-match-[a-f0-9]{64}", work)
        or seeds not in ((123464,), (123465, 123466))
    ):
        raise ValueError("Invalid same-GEM worker receipt")
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name, target in (("scorer", "gpu_gem_score.py"), ("tune", "tune.npz"), ("hold", "hold.npz")):
            raw = context.input_file(name).read_bytes()
            entry = tarfile.TarInfo(target)
            entry.size, entry.mode = len(raw), 0o600
            archive.addfile(entry, io.BytesIO(raw))
    payload = buffer.getvalue()
    sha = hashlib.sha256(payload).hexdigest()
    seed_args = " ".join(map(str, seeds))
    command = f"""set -euo pipefail
umask 077
test "$(hostname -s)" = {vm}
test "$(curl -fsS -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/id)" = {instance}
cd "$HOME/{work}"
test -f exit && grep -qx 0 exit || {{ tail -25 fit.log >&2; exit 12; }}
exec 8>../queue.lock
flock -n 8
mkdir -p score-{sha}
cd score-{sha}
cat >inputs.tar
echo '{sha}  inputs.tar' | sha256sum -c --quiet
tar xf inputs.tar
export CLOUDSDK_CONFIG="$HOME/p8/g/gcloud" CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=0
unset GOOGLE_APPLICATION_CREDENTIALS CLOUDSDK_AUTH_ACCESS_TOKEN CLOUDSDK_AUTH_CREDENTIAL_FILE_OVERRIDE CLOUDSDK_AUTH_IMPERSONATE_SERVICE_ACCOUNT
for seed in {seed_args}; do
    gcloud --account=vp-worker@jep-casanare-03.iam.gserviceaccount.com --project=jep-casanare-03 storage cp --quiet --no-clobber "{OT_SOURCE}/b_$seed/predictions.npz" "ot-$seed.npz"
done
"$HOME/p8/g/env/bin/python" gpu_gem_score.py "$PWD" {seed_args}
"""
    result = subprocess.run(
        [
            "gcloud", "compute", "ssh", "machina@" + vm, "--tunnel-through-iap",
            "--project=jep-casanare-03", "--zone=" + zone, "--ssh-flag=-T",
            "--account=pvd2112@columbia.edu", "--command=bash -c " + shlex.quote(command),
        ],
        input=payload, capture_output=True, timeout=120, check=False,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace")[-6000:])
    rows = json.loads(result.stdout)
    if tuple(row["seed"] for row in rows) != seeds:
        raise ValueError("The RTX returned an unexpected seed set")
    for row in rows:
        if row["epoch"] != 16 or set(row["results"]) != {"tune", "hold"}:
            raise ValueError("Unexpected same-GEM scoring endpoint")
        for split in row["results"].values():
            if set(split) != {"same_gem", "unrestricted_ot", "difference"} or any(
                type(value) is not float or not math.isfinite(value) for value in split.values()
            ):
                raise ValueError("Expected finite aggregate metrics")
    context.outputs["scores"].write_text(json.dumps(rows, indent=2, allow_nan=False))


def main(worker: str) -> None:
    receipt = json.loads((RECEIPTS / f"same-gem-{worker}.json").read_bytes())
    job = stage(
        collect, stage_id="same_gem_cuda_scores",
        inputs=(
            input("fit", source=artifact(receipt["run"], "receipt", stage="same_gem_cuda_refit")),
            input("scorer", path=str(ROOT / "gpu_gem_score.py"), data_role=DataRole.BENCHMARK),
            input("tune", path="inputs/gem-control/tune.npz", data_role=DataRole.BENCHMARK),
            input("hold", path="inputs/gem-control/hold.npz", data_role=DataRole.BENCHMARK),
        ),
        outputs={"scores": output(relative_path="scores.json", data_role=DataRole.BENCHMARK)},
    )
    run = execution.run(plan(stage=job, framework="numpy", seed=receipt["seeds"][0]))
    result = dict(run=str(api.verify_run(run=run.path).run_id), fit=receipt["run"],
                  scores=json.loads(run.outputs["scores"].read_bytes()))
    (RECEIPTS / f"same-gem-{worker}-scores.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
