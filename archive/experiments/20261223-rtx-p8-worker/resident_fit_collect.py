"""Verify and retain final GPU-resident P7 scores from a submitted VIPER run."""

import json
import math
import re
import shlex
import subprocess
import sys

from viper import api, artifact, execution
from viper.authoring import input, plan, stage
from viper.config import BuildConfig
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, build

ARMS = ("p7", "cross", "dropout", "cross_dropout")
SPLITS = ("tune", "hold")
ARCHIVED_P7 = {
    123464: (0.6715053300127352, 0.6326693943727352),
    123465: (0.6782580602437623, 0.6345082581535721),
    123466: (0.6730831778073706, 0.6338091685472849),
}


def check_score(result: dict[str, object], seed: int) -> None:
    """Accept only the preregistered aggregate outputs from a completed seed."""
    if result["seed"] != seed or result["epoch"] != 16 or result["pre_export_device_to_host_copies"] != 0:
        raise ValueError("Worker result differs from the resident fit request")
    scores = result["scores"]
    expected = {
        f"{name}/{split}" for split in SPLITS
        for name in (*ARMS, "combined_minus_cross", "interaction")
    }
    if (
        not isinstance(scores, dict)
        or set(scores) != expected
        or any(type(value) is not float or not math.isfinite(value) for value in scores.values())
    ):
        raise ValueError("Expected only the registered finite scalar scores")
    coverage = result["cuda_kernels_by_phase"]
    phases = {"p8_preparation", *(f"p8_fit/{arm}" for arm in ARMS), *(f"p8_score/{s}" for s in SPLITS)}
    if (
        not isinstance(coverage, dict)
        or set(coverage) != phases
        or any(type(count) is not int or count <= 0 for count in coverage.values())
    ):
        raise ValueError("Required CUDA trace phase is missing")


@build(config=BuildConfig)
def collect(context: StageContext[BuildConfig]) -> None:
    job = json.loads(context.input_file("submission").read_bytes())
    vm, zone, instance, directory = (
        job["instance"], job["zone"], job["instance_id"], job["directory"],
    )
    if (
        not re.fullmatch(r"vp-gpu-\d+-\d+", vm)
        or not re.fullmatch(r"[a-z0-9-]+", zone)
        or not re.fullmatch(r"\d+", instance)
        or directory != f"p8/resident-fit-{job['request_sha256']}"
        or not re.fullmatch(r"p8/resident-fit-[0-9a-f]{64}", directory)
    ):
        raise ValueError("Invalid resident job identity")
    script = f"""set -euo pipefail
test "$(hostname -s)" = {vm}
test "$(curl -fsS -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/id)" = {instance}
cd "$HOME/{directory}"
if ! test -s exit; then tail -8 fit.log >&2; exit 12; fi
if ! grep -qx 0 exit; then tail -24 fit.log >&2; exit 13; fi
cat result.json
"""
    result = subprocess.run(
        [
            "gcloud", "compute", "ssh", "machina@" + vm, "--tunnel-through-iap",
            "--project=jep-casanare-03", "--zone=" + zone,
            "--account=pvd2112@columbia.edu", "--command=bash -c " + shlex.quote(script),
        ],
        capture_output=True, text=True, timeout=40, check=False,
    )
    if result.returncode:
        raise RuntimeError(f"Worker result unavailable (exit {result.returncode}): {result.stderr[-6000:]}")
    report = json.loads(result.stdout)
    check_score(report, job["seed"])
    report.update(instance=vm, instance_id=instance, request_sha256=job["request_sha256"])
    archived = dict(zip(SPLITS, ARCHIVED_P7[job["seed"]], strict=True))
    report["archived_p7"] = archived
    report["p7_minus_archived"] = {
        split: report["scores"][f"p7/{split}"] - score for split, score in archived.items()
    }
    context.outputs["scores"].write_text(json.dumps(report, allow_nan=False, indent=2))


def main(run_id: str) -> None:
    job = stage(
        collect, stage_id="p8_resident_fit_scores",
        inputs=(
            input(
                "submission", source=artifact(run_id, "submission", stage="p8_resident_actual_fit"),
            ),
        ),
        outputs={"scores": output(relative_path="scores.json", data_role=DataRole.BENCHMARK)},
        reuse="never",
    )
    run = execution.run(plan(stage=job, framework="numpy", seed=123466))
    print(api.verify_run(run=run.path).run_id)
    print(run.outputs["scores"].read_text())


if __name__ == "__main__":
    main(sys.argv[1])
