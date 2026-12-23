"""Grade the complete production teacher comparison after checking paired traces."""

import hashlib
import io
import json
import subprocess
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

from register import DATA, PREFIX
from score_cells import REFS, SEEDS, compare, unit
from teacher_dispatch import ARMS

FILES = (
    "init.json",
    "epochs.jsonl",
    "steps.jsonl",
    "spec.json",
    "training.json",
    "predictions.npz",
    "replay.json",
)


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def check_fit(z: zipfile.ZipFile, key: str, row: dict[str, Any]) -> dict[str, Any]:
    raw = {f: z.read(key + "/" + f) for f in FILES}
    for f in FILES:
        if sha(raw[f]) != row["files"][f]:
            raise ValueError(f"Receipt mismatch: {key}/{f}")
    job = row["job"]
    spec = json.loads(raw["spec.json"])
    if (
        spec["manifest"] != job["manifest"]
        or job["vm"] != row["worker"]
        or spec["patches"]["full_teacher"] != job["code_sha"]
        or spec["seed"] != job["seed"]
    ):
        raise ValueError("Submission mismatch: " + key)
    report = json.loads(raw["training.json"])
    if not (
        report["fresh_teacher"]
        and report["fresh_predictor"]
        and report["deterministic_algorithms"]
        and report["completed_passes"] == 16
        and len(report["teacher_history"]) == 41
        and not report["HOLD_outcome_access"]
    ):
        raise ValueError("Training scope: " + key)
    init = json.loads(raw["init.json"])
    steps = [json.loads(s) for s in raw["steps.jsonl"].splitlines()]
    epochs = [json.loads(s) for s in raw["epochs.jsonl"].splitlines()]
    if [s["step"] for s in steps] != list(range(1, 225)) or [
        e["epoch"] for e in epochs
    ] != list(range(1, 17)):
        raise ValueError("Incomplete trace: " + key)
    replay = json.loads(raw["replay.json"])
    if not replay["unadjusted_tune_reproduced"] or replay["ppi"] != 112:
        raise ValueError("Replay mismatch: " + key)
    pairing = dict(
        config=spec["config"],
        driver=spec["driver"],
        prior=spec["prior"],
        patches={k: v for k, v in spec["patches"].items() if k != "teacher"},
        student_core=report["initialization"]["common_core_sha256"],
        owners=init["owners"],
        draws=[init["draws"]] + [e["draws"] for e in epochs],
        batches=[[s[k] for k in ("rows", "hidden", "noise", "lr")] for s in steps],
        basis=report["basis_sha256"],
        noise=replay["noise"],
        active=replay["active"],
    )
    return dict(
        paired_sha=sha(json.dumps(pairing, sort_keys=True).encode()),
        teacher=spec["patches"]["teacher"],
        adjusted=epochs[-1]["adjusted"],
        seconds=sum(s["pass_seconds"] for s in report["history"]),
        calibration=report["initialization"]["calibration"],
    )


def summary(values: dict[str, np.ndarray], n: int) -> dict[str, Any]:
    idx = np.random.default_rng(1221).integers(0, n, size=(20000, n))
    x = {arm: np.stack([values[f"{arm}_{s}"] for s in SEEDS]) for arm in ARMS}
    return dict(
        means={k: v.mean() for k, v in x.items()},
        by_seed={k: v.mean(1).tolist() for k, v in x.items()},
        moments_minus_attention=compare(x["moments"] - x["attention"], idx),
        moments_minus_mean=compare(x["moments"] - x["mean"], idx),
        mean_minus_attention=compare(x["mean"] - x["attention"], idx),
    )


def grade_split(
    z: zipfile.ZipFile, split: str, truth: bytes, checks: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    if sha(truth) != REFS[split]:
        raise ValueError("Target digest mismatch")
    with np.load(io.BytesIO(truth), allow_pickle=False) as target:
        labels = target["perts"].tolist()
        y = unit(target["historical"])
    values = {}
    for key, record in checks.items():
        with np.load(
            io.BytesIO(z.read(key + "/predictions.npz")), allow_pickle=False
        ) as pred:
            ids = pred[split + "_names"].tolist()
            if set(ids) != set(labels) or len(ids) != len(labels):
                raise ValueError(key)
            x = unit(pred[split][[ids.index(i) for i in labels]])
            values[key] = (x * y).sum(1)
            if split == "tune" and abs(values[key].mean() - record["adjusted"]) > 1e-6:
                raise ValueError("Adjusted TUNE replay mismatch: " + key)
    return dict(
        scores=summary(values, len(labels)),
        labels=labels,
        correlations={k: v.tolist() for k, v in values.items()},
    )


@build(config=BuildConfig)
def evaluate(context: StageContext[BuildConfig]) -> None:
    payload = context.input_file("bundle").read_bytes()
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        ledger = json.loads(z.read("ledger.json"))
        if set(ledger) != {f"{a}_{s}" for a in ARMS for s in SEEDS}:
            raise ValueError("Expected all nine fits")
        checks = {k: check_fit(z, k, r) for k, r in ledger.items()}
        for seed in SEEDS:
            group = [checks[f"{arm}_{seed}"] for arm in ARMS]
            if (
                len({g["paired_sha"] for g in group}) != 1
                or len({g["teacher"] for g in group}) != 3
            ):
                raise ValueError(f"Pairing failed: {seed}")
        splits = {
            k: grade_split(z, k, context.input_file(k).read_bytes(), checks)
            for k in REFS
        }
    context.outputs["report"].write_text(
        json.dumps(
            dict(
                comparisons={k: s.pop("scores") for k, s in splits.items()},
                fits=ledger,
                checks=checks,
                sha256=sha(payload),
            ),
            allow_nan=False,
        )
    )
    context.outputs["rows"].write_text(json.dumps(splits, allow_nan=False))


def inventory() -> dict[str, Any]:
    jobs = {}
    for seed in SEEDS:
        rid = Path(f"../production_{seed}.run").read_text().strip()
        job = json.loads(
            artifact(rid, "submission", stage=f"production_teacher_{seed}").read_bytes()
        )
        jobs[seed] = dict(job, run=rid)
    rows = {}
    for parent in sorted(Path("verified").glob("*.json")):
        data = json.loads(parent.read_text())["fits"]
        for name, record in data.items():
            if not record["condition"].startswith("run_teacher_v1_"):
                continue
            actual = json.loads(
                artifact(
                    parent.stem, "ledger", stage="rico_cell_information"
                ).read_bytes()
            )["fits"][name]
            if record != actual or name in rows:
                raise ValueError(name)
            rows[name] = dict(actual, job=jobs[record["seed"]], parent=parent.stem)
    return rows


def main() -> None:
    records = inventory()
    print("Verified captures", len(records), flush=True)
    if len(records) != 9:
        raise SystemExit("Pending fits")
    objects = subprocess.check_output(
        [
            "gcloud",
            "storage",
            "ls",
            "-l",
            "--account=pvd2112@columbia.edu",
            "--project=jep-casanare-03",
            PREFIX + "**/checkpoint.tar",
        ],
        text=True,
    )
    cloud = {
        r.split()[-1]
        for r in objects.splitlines()
        if "gs://" in r and int(r.split()[0]) > 0
    }
    ledger = {}
    path = Path("inputs/production_fits.zip")
    with zipfile.ZipFile(path, "w") as z:
        for name, row in records.items():
            key = (
                row["condition"].removeprefix("run_teacher_v1_").removesuffix("_G")
                + "_"
                + str(row["seed"])
            )
            if key in ledger or row["checkpoint"] not in cloud:
                raise ValueError(key)
            ledger[key] = row
            for file in FILES:
                z.writestr(
                    zipfile.ZipInfo(key + "/" + file), (DATA / name / file).read_bytes()
                )
        z.writestr(zipfile.ZipInfo("ledger.json"), json.dumps(ledger, sort_keys=True))
    files = dict(
        bundle=str(path), tune="inputs/cells_tune.npz", hold="inputs/cells_hold.npz"
    )
    role = DataRole.BENCHMARK
    job = stage(
        evaluate,
        stage_id="production_teacher_score",
        inputs=tuple(input(k, path=p, data_role=role) for k, p in files.items()),
        outputs={
            k: output(relative_path=k + ".json", data_role=role)
            for k in ("report", "rows")
        },
        file_access="declared",
    )
    run = execution.run(plan(stage=job, seed=1221, output="report", framework="numpy"))
    rid = str(api.verify_run(run=run.path).run_id)
    print("VIPER VERIFIED", rid)
    for k in ("report", "rows"):
        data = json.loads(run.outputs[k].read_bytes())
        data["run"] = rid
        Path(f"../production_teacher_{k}.json").write_text(json.dumps(data, indent=2))
        if k == "report":
            print(data["comparisons"]["hold"])


if __name__ == "__main__":
    main()
