"""Collect paired RTX replicas and score once. This command never starts fits."""

import fcntl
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

from p8_dispatch import ROOT
from p8_score import BUCKET, GC, check_packet, paired
from score_cells import REFS, SEEDS, compare

ARMS = ("p7", "dropout")
REPORT = ROOT / "dropout_results.json"


def collect() -> dict[str, Any]:
    jobs = {}
    for slot in (4, 1, 6):
        rid = json.loads((ROOT / f"job{slot}.json").read_text())["run"]
        job = json.loads(
            artifact(rid, "receipt", stage=f"p8_dispatch_{slot}").read_bytes()
        )
        jobs[job["parent"]["seed"]] = dict(job, run=rid)
    if set(jobs) != set(SEEDS) or len({j["router"] for j in jobs.values()}) != 1:
        raise ValueError("Router or seed mismatch")
    missing = [
        f"{seed}/{arm}"
        for seed, job in jobs.items()
        for arm in ARMS
        if not complete(job, arm)
    ]
    if missing:
        subprocess.run(
            [*GC, "rsync", "--recursive", BUCKET + "/p8/", str(ROOT / "packets")],
            stdout=subprocess.DEVNULL,
            check=True,
        )
    return jobs


def complete(job: dict[str, Any], arm: str) -> bool:
    folder = ROOT / "packets" / job["key"] / arm
    return all((folder / f).is_file() for f in ("packet.tar", "trial.json"))


def read_pair(
    z: zipfile.ZipFile, seed: int, job: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, bytes]]:
    info = {}
    predictions = {}
    for arm in ARMS:
        trial = json.loads(z.read(f"{seed}/{arm}/trial.json"))
        if trial["router"] != arm or trial["seed"] != seed or arm not in job["arms"]:
            raise ValueError("Arm mismatch")
        info[arm], predictions[arm] = check_packet(
            z.read(f"{seed}/{arm}/packet.tar"), trial, job
        )
    if info["p7"]["checks"] != info["dropout"]["checks"]:
        raise ValueError(f"Unmatched traces: {seed}")
    return info, predictions


@build(config=BuildConfig)
def score(context: StageContext[BuildConfig]) -> None:
    raw = context.input_file("bundle").read_bytes()
    refs = {k: context.input_file(k).read_bytes() for k in REFS}
    results = {}
    evidence = {}
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        jobs = json.loads(z.read("jobs.json"))
        for seed in SEEDS:
            info, pred = read_pair(z, seed, jobs[str(seed)])
            evidence[seed] = info
            results[seed] = {k: paired(pred, data, k) for k, data in refs.items()}
            for arm in ARMS:
                np.testing.assert_allclose(
                    info[arm]["metrics"]["tune"],
                    results[seed]["tune"]["means"][arm],
                    atol=1e-7,
                )
    summary = {}
    for split in refs:
        scores = {
            arm: np.array([results[s][split]["rows"][arm] for s in SEEDS])
            for arm in ARMS
        }
        delta = scores["dropout"] - scores["p7"]
        n = delta.shape[1]
        draws = np.random.default_rng(1221).integers(0, n, (20000, n))
        summary[split] = dict(
            p7=scores["p7"].mean(),
            dropout=scores["dropout"].mean(),
            all_seeds=compare(delta, draws),
            new_only=compare(delta[[0, 2]], draws),
        )
    context.outputs["report"].write_text(
        json.dumps(
            dict(summary=summary, results=results, evidence=evidence), allow_nan=False
        )
    )
    context.outputs["evidence"].write_bytes(raw)


def evaluate(jobs: dict[str, Any]) -> None:
    path = Path("inputs/dropout_replicas.zip")
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(zipfile.ZipInfo("jobs.json"), json.dumps(jobs))
        for seed, job in jobs.items():
            for arm in ARMS:
                for name in ("trial.json", "packet.tar"):
                    z.writestr(
                        zipfile.ZipInfo(f"{seed}/{arm}/{name}"),
                        (ROOT / "packets" / job["key"] / arm / name).read_bytes(),
                    )
    files = dict(
        bundle=str(path), tune="inputs/cells_tune.npz", hold="inputs/cells_hold.npz"
    )
    role = DataRole.BENCHMARK
    job_spec = stage(
        score,
        stage_id="p8_dropout_replicas",
        file_access="declared",
        inputs=tuple(input(k, path=p, data_role=role) for k, p in files.items()),
        outputs={
            "report": output(relative_path="summary.json", data_role=role),
            "evidence": output(relative_path="packets.zip", data_role=role),
        },
    )
    run = execution.run(
        plan(stage=job_spec, seed=1221, output="report", framework="numpy")
    )
    data = json.loads(run.outputs["report"].read_bytes())
    data["run"] = str(api.verify_run(run=run.path).run_id)
    tmp = REPORT.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(REPORT)


def main() -> None:
    if not REPORT.exists():
        jobs = collect()
        pending = [
            f"{s}/{a}" for s, j in jobs.items() for a in ARMS if not complete(j, a)
        ]
        if pending:
            print(
                f"{6 - len(pending)}/6 fit packets ready. Pending: {', '.join(pending)}"
            )
            print("\n".join((ROOT / "live.log").read_text().splitlines()[-5:]))
            return
        evaluate(jobs)
    report = json.loads(REPORT.read_text())
    print("VIPER verified:", report["run"])
    for split, summary in report["summary"].items():
        print(f"{split.upper()}     P7       Dropout   Delta")
        for seed in SEEDS:
            m = report["results"][str(seed)][split]["means"]
            print(
                f"{seed}  {m['p7']:.6f} {m['dropout']:.6f}  {m['dropout'] - m['p7']:+.6f}"
            )
        print(f"Mean    {summary['p7']:.6f} {summary['dropout']:.6f}")
        for label, k in (("All seeds", "all_seeds"), ("New seeds only", "new_only")):
            d = summary[k]
            lo, hi = d["interval"]
            print(f"{label}: {d['mean']:+.6f}  paired 95% CI [{lo:+.6f}, {hi:+.6f}]")
    print(REPORT.resolve())


if __name__ == "__main__":
    with (ROOT / "score.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        main()
