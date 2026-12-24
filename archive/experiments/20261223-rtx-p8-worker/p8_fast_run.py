"""Submit a cross + dropout arm through the frozen, optimized P8 fitter."""

import base64
import hashlib
import json
import re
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


def combined_router(source: str) -> bytes:
    """Enable the existing cross and dropout operations together."""
    for before, after in (
        ('    "cross",\n', '    "cross",\n    "cross_dropout",\n'),
        ('    if kind == "cross":\n', '    if kind in ("cross", "cross_dropout"):\n'),
        ('        if kind == "dropout":\n', '        if kind in ("dropout", "cross_dropout"):\n'),
    ):
        if source.count(before) != 1:
            raise ValueError(f"Frozen P8 router anchor differs: {before.strip()}")
        source = source.replace(before, after)
    compile(source, "p8_router.py", "exec")
    return source.encode()


@build(config=BuildConfig)
def dispatch(context: StageContext[BuildConfig]) -> None:
    worker = json.loads(context.input_file("worker").read_bytes())
    vm, zone, instance = worker["name"], worker["zone"], worker["id"]
    if (
        worker["project"] != "jep-casanare-03"
        or not re.fullmatch(r"vp-gpu-\d+-\d+", vm)
        or not re.fullmatch(r"[a-z0-9-]+", zone)
        or not re.fullmatch(r"\d+", instance)
    ):
        raise ValueError("Unrecognized P8 worker")
    seed = int(context.input_file("seed").read_text())
    if seed not in (123464, 123465, 123466):
        raise ValueError("Unregistered P8 seed")
    parent = context.input_file("parent").read_bytes()
    fit = context.input_file("fit").read_bytes()
    router = combined_router(context.input_file("router").read_text())
    router_hash = hashlib.sha256(router).hexdigest()
    parent_hash = hashlib.sha256(parent).hexdigest()
    key = hashlib.sha256(router + fit + parent + str(seed).encode()).hexdigest()
    arm = "cross_dropout"
    if seed != 123465:
        arm = "cross cross_dropout"
    command = f"""set -euo pipefail
umask 077
meta() {{ curl -fsS -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/"$1"; }}
test "$(hostname -s)" = {vm}
test "$(id -un)" = machina
test "$(meta instance/id)" = {instance}
test "$(meta project/project-id)" = jep-casanare-03
test "$(meta instance/service-accounts/default/email)" = vp-worker@jep-casanare-03.iam.gserviceaccount.com
cd ~/p8
test -f g/inputs.checked
echo '{parent_hash}  scores/P75/trial.json' | sha256sum -c --quiet
mkdir -p fast-fit-{key}
exec 9>fast-fit-{key}/submit.lock
flock -n 9
if ! test -s fast-fit-{key}/pid; then
    printf '%s' '{base64.b64encode(router).decode()}' | base64 -d >p8_router.py
    printf '%s' '{base64.b64encode(fit).decode()}' | base64 -d >fast-fit-{key}/fit.sh
    export P8_KEY={key} P8_SEED={seed}
    nohup bash -c 'bash fast-fit-{key}/fit.sh {vm} {arm}; status=$?; echo "$status" >fast-fit-{key}/exit; exit "$status"' >fast-fit-{key}/fit.log 2>&1 </dev/null 9>&- &
    echo $! >fast-fit-{key}/pid
fi
cat fast-fit-{key}/pid
"""
    result = subprocess.run(
        [
            "gcloud", "compute", "ssh", "machina@" + vm, "--tunnel-through-iap",
            "--project=jep-casanare-03", "--zone=" + zone,
            "--account=pvd2112@columbia.edu", "--command=bash -c " + shlex.quote(command),
        ],
        capture_output=True, text=True, timeout=60, check=False,
    )
    if result.returncode:
        raise RuntimeError(result.stderr[-5000:])
    receipt = dict(
        vm=vm, zone=zone, instance_id=instance, key=key, seed=seed, pid=int(result.stdout),
        arms=arm.split(), router=router_hash, parent=dict(json.loads(parent), seed=seed),
    )
    context.outputs["receipt"].write_text(json.dumps(receipt, indent=2))


def main(seed: int, slot: str) -> None:
    base = Path("inputs/p8-fast")
    paths = {
        "worker": base / f"{slot}.json",
        "seed": Path(f"resident_seed_{seed}.txt"),
        "fit": base / "fit.sh",
        "router": base / "router.py",
        "parent": base / "parent.json",
    }
    job = stage(
        dispatch, stage_id="p8_fast_cross_dropout",
        inputs=tuple(input(key, path=str(path), data_role=DataRole.TRAIN) for key, path in paths.items()),
        outputs={"receipt": output(relative_path="receipt.json", data_role=DataRole.TRAIN)},
        reuse="never",
    )
    run = execution.run(plan(stage=job, framework="numpy", seed=seed))
    receipt = json.loads(run.outputs["receipt"].read_text())
    receipt["run"] = str(api.verify_run(run=run.path).run_id)
    path = Path("../fast-active") / f"{seed}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
