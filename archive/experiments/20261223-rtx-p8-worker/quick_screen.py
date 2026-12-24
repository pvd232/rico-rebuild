"""Run the paired teacher screen through VIPER, sealing predictions before scoring."""

import base64
import hashlib
import io
import json
import re
import shlex
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
from viper import api, artifact, execution
from viper.authoring import input, plan, stage
from viper.config import BuildConfig
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, build

from score_cells import REFS, compare, unit


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


@build(config=BuildConfig)
def fit(context: StageContext[BuildConfig]) -> None:
    vm, zone, instance = json.loads(context.input_file("worker").read_bytes())
    if not (
        re.fullmatch(r"vp-gpu-\d+-\d+", vm)
        and re.fullmatch("[a-z0-9-]+", zone)
        and instance.isdigit()
    ):
        raise ValueError("Worker identity")
    code = context.input_file("trainer").read_bytes()
    setup = context.input_file("setup").read_bytes()
    env = context.input_file("env").read_bytes()
    key = sha(code + setup + env)
    command = f"""set -euo pipefail
umask 077
test "$(hostname -s)" = {vm}
test "$(id -un)" = machina
mkdir -p ~/quick-{key}
cd ~/quick-{key}
exec 9>lock
flock -n 9
if ! test -f quick.tar; then
  test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
  nvidia-smi --query-gpu=name,memory.free --format=csv >&2
  df -h . >&2
  free -h >&2
  export VM={vm} INSTANCE={instance} ZONE={zone}
  echo {base64.b64encode(setup).decode()} | base64 -d >setup.sh
  echo {base64.b64encode(env).decode()} | base64 -d >env.sh
  echo {base64.b64encode(code).decode()} | base64 -d >quick_teacher.py
  if test -f ~/gnn_retrieval/inputs.checked; then
    test "$(curl -fsS -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/id)" = {instance}
    test "$(curl -fsS -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/email)" = vp-worker@jep-casanare-03.iam.gserviceaccount.com
    for d in frozen env py; do test -e "$d" || ln -s "$HOME/gnn_retrieval/$d" "$d"; done
  elif ! test -f ready; then bash setup.sh >setup.log 2>&1 || {{ tail -10 setup.log >&2; exit 1; }}; touch ready; fi
  base=$PWD
  source env.sh >&2
  python -u quick_teacher.py >training.log 2>&1 || {{ tail -16 training.log >&2; exit 1; }}
  tar cf quick.partial quick_results training.log quick_teacher.py
  mv quick.partial quick.tar
fi
cat quick.tar"""
    proc = subprocess.run(
        [
            "gcloud",
            "compute",
            "ssh",
            f"machina@{vm}",
            f"--zone={zone}",
            "--project=jep-casanare-03",
            "--account=pvd2112@columbia.edu",
            "--tunnel-through-iap",
            "--ssh-flag=-T",
            "--command=bash -c " + shlex.quote(command),
        ],
        capture_output=True,
        timeout=420,
        check=False,
    )
    if proc.returncode:
        raise RuntimeError(proc.stderr.decode()[-1500:])
    with tarfile.open(fileobj=io.BytesIO(proc.stdout)) as archive:
        info = archive.extractfile("quick_results/receipt.json")
        if info is None or json.load(info)["source"] != sha(code):
            raise ValueError("Remote code mismatch")
    context.outputs["fits"].write_bytes(proc.stdout)


@build(config=BuildConfig)
def score(context: StageContext[BuildConfig]) -> None:
    bundle = context.input_file("bundle").read_bytes()
    with tarfile.open(fileobj=io.BytesIO(bundle)) as archive:
        files = {
            p.name.split("/")[-1]: f.read()
            for p in archive
            if (f := archive.extractfile(p)) is not None and p.isfile()
        }
    receipt = json.loads(files["receipt.json"])
    if sha(files["axes.npz"]) != receipt["axes"]:
        raise ValueError("Axes changed")
    with np.load(io.BytesIO(files["axes.npz"])) as data:
        names = {k: data[k].tolist() for k in REFS}
        genes = data["genes"]
    modes = ("attention", "mean", "moments", "hybrid")
    result = {}
    for split, expected in REFS.items():
        raw = context.input_file(split).read_bytes()
        if sha(raw) != expected:
            raise ValueError(split)
        with np.load(io.BytesIO(raw)) as a:
            if split == "hold":
                np.testing.assert_array_equal(genes, a["genes"])
            ids = a["perts"].tolist()
            truth = unit(a["historical"][[ids.index(n) for n in names[split]]])
        sl = slice(0, 82) if split == "tune" else slice(82, 354)
        values = {}
        for key, row in receipt["records"].items():
            pred = files[key + ".npy"]
            if (
                sha(pred) != row["prediction_sha"]
                or sha(files[key + ".pt"]) != row["model_sha"]
            ):
                raise ValueError(key)
            values[key] = (unit(np.load(io.BytesIO(pred))[sl]) * truth).sum(1)
        x = {m: np.stack([values[f"{m}_{s}"] for s in (123464, 123465)]) for m in modes}
        indices = np.random.default_rng(1221).integers(0, len(ids), (20000, len(ids)))
        result[split] = {
            k: dict(
                mean=v.mean(),
                by_seed=v.mean(1).tolist(),
                versus_attention=compare(v - x["attention"], indices),
                versus_mean=compare(v - x["mean"], indices),
            )
            for k, v in x.items()
        }
    context.outputs["report"].write_text(
        json.dumps(dict(scores=result, receipt=receipt), allow_nan=False)
    )


def execute(name: str, files: dict[str, str], role: DataRole) -> str:
    training = name == "teacher_pilot"
    key = "fits" if training else "report"
    job = stage(
        fit if training else score,
        stage_id=name,
        inputs=tuple(input(k, path=v, data_role=role) for k, v in files.items()),
        outputs={
            key: output(
                relative_path="fits.tar" if training else "report.json", data_role=role
            )
        },
    )
    run = execution.run(
        plan(stage=job, seed=123464, output=key, framework="numpy"), timeout_seconds=500
    )
    rid = str(api.verify_run(run=run.path).run_id)
    print(name, rid, flush=True)
    return rid


def main() -> None:
    if len(sys.argv) == 4:
        Path("inputs/worker.json").write_text(json.dumps(sys.argv[1:]))
        with tarfile.open("../../rtx-live-src.tgz") as archive:
            for key in ("setup", "env"):
                member = archive.extractfile(key + ".sh")
                if member is None:
                    raise ValueError(key)
                Path(f"inputs/{key}.sh").write_bytes(member.read())
        rid = execute(
            "teacher_pilot",
            dict(
                worker="inputs/worker.json",
                trainer="quick_teacher.py",
                setup="inputs/setup.sh",
                env="inputs/env.sh",
            ),
            DataRole.TRAIN,
        )
    else:
        rid = sys.argv[1]
    Path("inputs/teacher_pilot.tar").write_bytes(
        artifact(rid, "fits", stage="teacher_pilot").read_bytes()
    )
    score_id = execute(
        "teacher_score",
        dict(
            bundle="inputs/teacher_pilot.tar",
            hold="inputs/cells_hold.npz",
            tune="inputs/cells_tune.npz",
        ),
        DataRole.BENCHMARK,
    )
    result = json.loads(
        artifact(score_id, "report", stage="teacher_score").read_bytes()
    )
    result.update(fit_run=rid, score_run=score_id)
    Path("../teacher_pilot.json").write_text(json.dumps(result, indent=2))
    print(result["scores"]["hold"])


if __name__ == "__main__":
    main()
