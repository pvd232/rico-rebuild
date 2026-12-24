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
from typing import Any

from viper import api, artifact, execution
from viper.authoring import input, plan, stage
from viper.config import BuildConfig
from viper.metrics import measure, metric
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, build

ROOT = Path("experiments/rico_information")
RECEIPTS = Path.home() / "Library/Application Support/RICO/info-1223/gem"
OT_SOURCE = (
    "gs://vp-7abedf2190d7f262fa7880e6b27ab921/vp/recovery/7abedf2190d7f262fa7880e6b27ab921/"
    "rico-info-1223/vp-gpu-1798016981-210799135731690/run_original_G"
)


def score_fields(
    rows: list[dict[str, Any]], seeds: tuple[int, ...]
) -> dict[str, float]:
    """Validate one remote Pearson-delta receipt and name every observation."""
    if tuple(row["seed"] for row in rows) != seeds:
        raise ValueError("The RTX returned an unexpected seed set")
    values = {}
    for row in rows:
        if (
            row.get("metric_id") != "pearson_delta"
            or row["epoch"] != 16
            or set(row["results"]) != {"tune", "hold"}
        ):
            raise ValueError("Unexpected same-GEM Pearson-delta scoring endpoint")
        for split in ("tune", "hold"):
            scores = row["results"][split]
            if set(scores) != {"same_gem", "unrestricted_ot", "difference"} or any(
                type(value) is not float or not math.isfinite(value)
                for value in scores.values()
            ):
                raise ValueError("Expected finite aggregate metrics")
            for method in ("same_gem", "unrestricted_ot", "difference"):
                values[f"seed_{row['seed']}_{split}_{method}"] = scores[method]
    return values


@metric(metric_id="pearson_delta")
def reported_pearson_delta(scores: tuple[tuple[str, float], ...]) -> dict[str, float]:
    """Record named scores computed by the declared remote Pearson scorer.

    This is a native observation of returned scores, not an independent
    recomputation of the predictions or a certified benchmark.
    """
    return dict(scores)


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
        for name, target in (
            ("scorer", "gpu_gem_score.py"),
            ("tune", "tune.npz"),
            ("hold", "hold.npz"),
        ):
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
            "gcloud",
            "compute",
            "ssh",
            "machina@" + vm,
            "--tunnel-through-iap",
            "--project=jep-casanare-03",
            "--zone=" + zone,
            "--ssh-flag=-T",
            "--account=pvd2112@columbia.edu",
            "--command=bash -c " + shlex.quote(command),
        ],
        input=payload,
        capture_output=True,
        timeout=120,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace")[-6000:])
    rows = json.loads(result.stdout)
    values = score_fields(rows, seeds)
    context.evaluate(reported_pearson_delta, tuple(values.items()), epoch=16)
    context.outputs["scores"].write_text(json.dumps(rows, indent=2, allow_nan=False))


# Both frozen score artifacts were produced by gpu_gem_score.py at
# a27299e07b737cd8de789d6dcd6e2284501c5690: row-centering, normalized
# inner products, then the equal-weight mean across perturbations.
HISTORICAL_SCORES = {
    "01MAHWNJSYNTJNP7WMFXXGKF51": (
        "ccfee34177d08f05cecab4d512ecdc45e9397bac0c874e3b0ee19cbf17400f66",
        (123464,),
    ),
    "01MAHWWB4W8SZ5B356D2PBX1B4": (
        "ff8adb95fd050c12e0b3de09dce8e30d48c9a783146da991995ac66c2bdce94a",
        (123465, 123466),
    ),
}


def identify_historical_scores(
    raw: bytes, expected: str, seeds: tuple[int, ...]
) -> list[dict[str, Any]]:
    """Identify only the pinned legacy receipts; never change their original bytes."""
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Historical score receipt differs from the reviewed source")
    rows = json.loads(raw)
    if any("metric_id" in row for row in rows):
        raise ValueError("Expected the anonymous historical score receipt")
    named = [dict(row, metric_id="pearson_delta") for row in rows]
    score_fields(named, seeds)
    return named


@build(config=BuildConfig)
def project_historical_scores(context: StageContext[BuildConfig]) -> None:
    """Publish a new observation sourced from the two immutable score artifacts."""
    rows = []
    for index, (digest, seeds) in enumerate(HISTORICAL_SCORES.values()):
        raw = context.input_file(f"receipt_{index}").read_bytes()
        rows.extend(identify_historical_scores(raw, digest, seeds))
    values = score_fields(rows, (123464, 123465, 123466))
    context.evaluate(reported_pearson_delta, tuple(values.items()), epoch=16)
    context.outputs["scores"].write_text(json.dumps(rows, indent=2, allow_nan=False))


def project_existing() -> None:
    """Record the declared metrics locally without training or scoring again."""
    inputs = []
    for index, run_id in enumerate(HISTORICAL_SCORES):
        path = (
            Path("experiments")
            / f"same_gem_cuda_scores_{run_id.lower()}"
            / "runs"
            / "baseline"
            / run_id
            / "resolved.yaml"
        )
        inputs.append(
            input(
                f"receipt_{index}",
                source=artifact(path, "scores", stage="same_gem_cuda_scores"),
                path=f"inputs/receipt_{index}/scores.json",
            )
        )
    job = stage(
        project_historical_scores,
        stage_id="same_gem_observed_scores",
        inputs=tuple(inputs),
        outputs={
            "scores": output(relative_path="scores.json", data_role=DataRole.BENCHMARK)
        },
        computations=(measure(reported_pearson_delta),),
    )
    run = execution.run(plan(stage=job, framework="numpy", seed=123464))
    print("Derived observation run:", api.verify_run(run=run.path).run_id)


def main(worker: str) -> None:
    receipt = json.loads((RECEIPTS / f"same-gem-{worker}.json").read_bytes())
    job = stage(
        collect,
        stage_id="same_gem_cuda_scores",
        inputs=(
            input(
                "fit",
                source=artifact(receipt["run"], "receipt", stage="same_gem_cuda_refit"),
            ),
            input(
                "scorer",
                path=str(ROOT / "gpu_gem_score.py"),
                data_role=DataRole.BENCHMARK,
            ),
            input(
                "tune", path="inputs/gem-control/tune.npz", data_role=DataRole.BENCHMARK
            ),
            input(
                "hold", path="inputs/gem-control/hold.npz", data_role=DataRole.BENCHMARK
            ),
        ),
        outputs={
            "scores": output(relative_path="scores.json", data_role=DataRole.BENCHMARK)
        },
        computations=(measure(reported_pearson_delta),),
    )
    run = execution.run(plan(stage=job, framework="numpy", seed=receipt["seeds"][0]))
    result = dict(
        run=str(api.verify_run(run=run.path).run_id),
        fit=receipt["run"],
        scores=json.loads(run.outputs["scores"].read_bytes()),
    )
    (RECEIPTS / f"same-gem-{worker}-scores.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    if sys.argv[1] == "project-existing":
        project_existing()
    else:
        main(sys.argv[1])
