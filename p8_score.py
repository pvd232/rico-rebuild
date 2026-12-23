"""Check P7 routing pairs, lock predictions and report the complete screen."""

import hashlib
import io
import json
import subprocess
import tarfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from viper import api, artifact, execution
from viper.authoring import input, plan, stage
from viper.config import BuildConfig
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, build

from p8_dispatch import ROOT
from p8_router import ARMS
from score_cells import REFS, compare, unit

BUCKET = "gs://vp-7abedf2190d7f262fa7880e6b27ab921/rico-rebuild"
GC = [
    "gcloud",
    "storage",
    "--account=pvd2112@columbia.edu",
    "--project=jep-casanare-03",
]


def unpack(data: bytes) -> dict[str, bytes]:
    files = {}
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        for item in tar:
            f = tar.extractfile(item)
            if f is None or item.name in files or item.size > 16000000:
                raise ValueError(item.name)
            files[item.name] = f.read()
    return files


def check_packet(
    packet: bytes, trial: dict[str, Any], job: dict[str, Any]
) -> tuple[dict[str, Any], bytes]:
    pair = unpack(packet)
    remote = json.loads(pair["remote.json"])
    files = unpack(pair["evidence.tgz"])
    hashes = {
        f: h for h, f in map(str.split, files["receipt.sha"].decode().splitlines())
    }
    for file, raw in files.items():
        if file != "receipt.sha" and hashlib.sha256(raw).hexdigest() != hashes[file]:
            raise ValueError(file)
    if (
        remote["sha256"] != hashes["model-16.pt"]
        or remote["uri"]
        != f"{BUCKET}/process_readout/checkpoints/{remote['sha256']}.pt"
    ):
        raise ValueError("Checkpoint identity")
    if any(trial[k] != v for k, v in job["parent"].items() if k != "driver"):
        raise ValueError("P7 parent drift")
    train = json.loads(files["training.json"])
    spec = json.loads(files["spec.json"])
    if (
        spec["patches"]["p8_router"] != job["router"]
        or train["HOLD_outcome_access"] is not False
    ):
        raise ValueError("Driver or split")
    if (
        train["seed"] != job["parent"]["seed"]
        or train["selected_epoch"] != 16
        or train["completed_passes"] != 16
    ):
        raise ValueError("Budget")
    cal = train["initialization"]["calibration"]
    np.testing.assert_allclose(cal["achieved"], 0.05, atol=2e-5)
    np.testing.assert_allclose(
        np.array(cal["gain"]) / sum(cal["gain"]),
        [0.12, 0.05, 0.01, 0.78, 0.02, 0.02],
        atol=2e-5,
    )
    checks = paired_checks(files, train, spec)
    metrics = gate_metrics(files["gates.npz"], trial["router"])
    return dict(
        checks=checks,
        remote=remote,
        metrics=metrics,
        calibration=cal,
        dispatch=job["run"],
        prediction_sha=hashes["predictions.npz"],
    ), files["predictions.npz"]


def paired_checks(
    files: dict[str, bytes], train: dict[str, Any], spec: dict[str, Any]
) -> str:
    steps = list(map(json.loads, files["steps.jsonl"].splitlines()))
    epochs = list(map(json.loads, files["epochs.jsonl"].splitlines()))
    if len(steps) != 224 or len(epochs) != 16:
        raise ValueError("Trace incomplete")
    init = json.loads(files["init.json"])
    values = dict(
        rows=[[s[k] for k in ("rows", "hidden", "noise", "lr")] for s in steps],
        draws=[e["draws"] for e in epochs],
        keys=init["keys"],
        manifest=spec["manifest"],
        core=train["initialization"]["common_core_sha256"],
        config=spec["config"],
        initial={k: v for k, v in init["initial"].items() if "gate." not in k},
    )
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def gate_metrics(raw: bytes, arm: str) -> dict[str, Any]:
    with np.load(io.BytesIO(raw)) as a:
        g = a["gate"].astype(np.float64)
        support = a["support"].astype(bool)
        n = support.sum(1)
        active = n > 0
        mass = g * support
        p = mass / mass.sum(1, keepdims=True).clip(1e-12)
        return dict(
            tune=float(a["score"].mean()),
            mean_gate=g[support].mean(),
            gain=a["gain"].tolist(),
            entropy=-(p * np.log(p.clip(1e-12))).sum(1)[active].mean(),
            null_mass=float((1 - mass.sum(1)[active] / n[active]).mean())
            if arm == "null"
            else None,
        )


def paired(predictions: dict[str, bytes], raw: bytes, split: str) -> dict[str, Any]:
    if hashlib.sha256(raw).hexdigest() != REFS[split]:
        raise ValueError("Reference digest")
    with np.load(io.BytesIO(raw)) as a:
        ids = a["perts"].tolist()
        y = unit(a["historical"])
    scores = {}
    for arm, packet in predictions.items():
        with np.load(io.BytesIO(packet)) as data:
            names = data[split + "_names"].tolist()
            if len(names) != len(ids) or set(names) != set(ids):
                raise ValueError("Axis mismatch")
            x = unit(data[split][[names.index(i) for i in ids]])
            scores[arm] = (x * y).sum(1)
    draws = np.random.default_rng(1221).integers(0, len(ids), (20000, len(ids)))
    return dict(
        means={k: v.mean() for k, v in scores.items()},
        versus_p7={
            k: compare((v - scores["p7"])[None, :], draws) for k, v in scores.items()
        },
        null_minus_competitive=compare(
            (scores["null"] - scores["competitive"])[None, :], draws
        )
        if {"null", "competitive"} <= scores.keys()
        else None,
        names=ids,
        rows={k: v.tolist() for k, v in scores.items()},
    )


@build(config=BuildConfig)
def evaluate(context: StageContext[BuildConfig]) -> None:
    packet = context.input_file("packet").read_bytes()
    info = {}
    predictions = {}
    with zipfile.ZipFile(io.BytesIO(packet)) as z:
        jobs = json.loads(z.read("jobs.json"))
        for arm in ARMS:
            trial = json.loads(z.read(arm + "/trial.json"))
            if trial["router"] != arm or arm not in jobs[arm]["arms"]:
                raise ValueError(arm)
            info[arm], predictions[arm] = check_packet(
                z.read(arm + "/packet.tar"), trial, jobs[arm]
            )
    if len({v["checks"] for v in info.values()}) != 1:
        raise ValueError("Paired traces differ")
    results = {
        s: paired(predictions, context.input_file(s).read_bytes(), s) for s in REFS
    }
    for arm in ARMS:
        np.testing.assert_allclose(
            info[arm]["metrics"]["tune"], results["tune"]["means"][arm], atol=1e-7
        )
    context.outputs["report"].write_text(
        json.dumps(dict(results=results, info=info), allow_nan=False)
    )
    context.outputs["evidence"].write_bytes(packet)


def collect() -> dict[str, Any]:
    jobs = {}
    for slot in (1, 2, 3):
        rid = json.loads((ROOT / f"job{slot}.json").read_text())["run"]
        spec = json.loads(
            artifact(rid, "receipt", stage=f"p8_dispatch_{slot}").read_bytes()
        )
        for arm in spec["arms"]:
            jobs[arm] = dict(spec, run=rid)
    if set(jobs) != set(ARMS):
        raise ValueError("Invalid arm set")
    if any(
        not (ROOT / "packets" / job["key"] / arm / name).is_file()
        for arm, job in jobs.items()
        for name in ("trial.json", "packet.tar")
    ):
        subprocess.run(
            [*GC, "rsync", "--recursive", BUCKET + "/p8/", str(ROOT / "packets")],
            check=True,
        )
    return jobs


def main() -> None:
    jobs = collect()
    path = Path("inputs/p8_screen.zip")
    with zipfile.ZipFile(path, "w") as z:
        for arm, job in jobs.items():
            folder = ROOT / "packets" / job["key"] / arm
            for name in ("trial.json", "packet.tar"):
                z.writestr(
                    zipfile.ZipInfo(arm + "/" + name), (folder / name).read_bytes()
                )
        z.writestr(zipfile.ZipInfo("jobs.json"), json.dumps(jobs))
    files = dict(
        packet=str(path), tune="inputs/cells_tune.npz", hold="inputs/cells_hold.npz"
    )
    role = DataRole.BENCHMARK
    job = stage(
        evaluate,
        stage_id="p8_paired_screen",
        inputs=tuple(input(k, path=v, data_role=role) for k, v in files.items()),
        outputs={
            "report": output(relative_path="report.json", data_role=role),
            "evidence": output(relative_path="evidence.zip", data_role=role),
        },
        file_access="declared",
    )
    result = execution.run(
        plan(stage=job, seed=123465, output="report", framework="numpy")
    )
    rid = str(api.verify_run(run=result.path).run_id)
    report = json.loads(result.outputs["report"].read_bytes())
    report["run"] = rid
    (ROOT / "results.json").write_text(json.dumps(report, indent=2))
    print(
        rid,
        report["results"]["hold"]["means"],
        report["results"]["hold"]["null_minus_competitive"],
    )


if __name__ == "__main__":
    main()
