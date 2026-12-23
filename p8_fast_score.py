"""Grade completed cross/dropout races against their matched archived controls."""

import io
import json
import math
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

from viper import api, execution
from viper.authoring import input, plan, stage
from viper.config import BuildConfig
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, build

from p8_score import BUCKET, GC, REFS, check_packet, paired, unpack

ROOT = Path("../p8")
ACTIVE = Path("../fast-active")
ARMS = ("p7", "cross", "dropout", "cross_dropout")
ARCHIVED = {123464: 4, 123465: 1, 123466: 6}


def inspect(
    packet: bytes, trial: dict[str, Any], job: dict[str, Any], arm: str, seed: int,
) -> tuple[dict[str, Any], bytes]:
    """Bind the outer arm metadata to the actual training specification."""
    raw = unpack(unpack(packet)["evidence.tgz"])
    spec = json.loads(raw["spec.json"])
    if (
        spec["experiment"] != trial
        or trial["router"] != arm
        or trial["seed"] != seed
        or arm not in job["arms"]
    ):
        raise ValueError(f"Unexpected P8 packet: {seed}/{arm}")
    return check_packet(packet, trial, job)


@build(config=BuildConfig)
def score(context: StageContext[BuildConfig]) -> None:
    predictions = {}
    evidence = {}
    with zipfile.ZipFile(io.BytesIO(context.input_file("bundle").read_bytes())) as archive:
        jobs = json.loads(archive.read("jobs.json"))
        seed = jobs["cross_dropout"]["seed"]
        for arm in ARMS:
            trial = json.loads(archive.read(f"{arm}/trial.json"))
            evidence[arm], predictions[arm] = inspect(
                archive.read(f"{arm}/packet.tar"), trial, jobs[arm], arm, seed,
            )
    if len({item["checks"] for item in evidence.values()}) != 1:
        raise ValueError("FIT draws, keys and optimizer rates differ across the paired arms")
    results = {}
    for split in REFS:
        means = {name: float(value) for name, value in paired(
            predictions, context.input_file(split).read_bytes(), split,
        )["means"].items()}
        if not all(math.isfinite(value) for value in means.values()):
            raise ValueError(f"Nonfinite {split} score")
        results[split] = dict(
            means=means,
            combined_minus_cross=means["cross_dropout"] - means["cross"],
            combined_minus_p7=means["cross_dropout"] - means["p7"],
            interaction=means["cross_dropout"] - means["cross"] - means["dropout"] + means["p7"],
        )
    context.outputs["result"].write_text(json.dumps({
        "seed": seed,
        "results": results,
        "dispatches": {arm: job["run"] for arm, job in jobs.items()},
        "prediction_sha256": {arm: item["prediction_sha"] for arm, item in evidence.items()},
    }, allow_nan=False, indent=2))


def load_packets(seed: int) -> Path:
    combined = json.loads((ACTIVE / f"{seed}.json").read_bytes())
    archived = json.loads((ROOT / f"job{ARCHIVED[seed]}.json").read_bytes())
    cross = json.loads((ROOT / "job2.json").read_bytes()) if seed == 123465 else combined
    jobs = {"p7": archived, "cross": cross, "dropout": archived, "cross_dropout": combined}
    path = Path(f"inputs/p8-fast-{seed}.zip")
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(zipfile.ZipInfo("jobs.json"), json.dumps(jobs))
        for arm, job in jobs.items():
            folder = ROOT / "packets" / job["key"] / arm
            folder.mkdir(parents=True, exist_ok=True)
            for filename in ("trial.json", "packet.tar"):
                file = folder / filename
                if not file.is_file():
                    url = f"{BUCKET}/p8/{job['key']}/{arm}/{filename}"
                    subprocess.run([*GC, "cp", url, str(file)], check=True)
                archive.writestr(zipfile.ZipInfo(f"{arm}/{filename}"), file.read_bytes())
    return path


def main(seed: int) -> None:
    bundle = load_packets(seed)
    files = {"bundle": str(bundle), "tune": "inputs/cells_tune.npz", "hold": "inputs/cells_hold.npz"}
    stage_spec = stage(
        score, stage_id="p8_fast_cross_dropout_scores",
        inputs=tuple(input(name, path=path, data_role=DataRole.BENCHMARK) for name, path in files.items()),
        outputs={"result": output(relative_path="result.json", data_role=DataRole.BENCHMARK)},
        file_access="declared",
    )
    run = execution.run(plan(stage=stage_spec, framework="numpy", seed=seed))
    report = json.loads(run.outputs["result"].read_text())
    report["run"] = str(api.verify_run(run=run.path).run_id)
    output_path = ACTIVE / f"{seed}-scores.json"
    temporary = output_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(output_path)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(int(sys.argv[1]))
