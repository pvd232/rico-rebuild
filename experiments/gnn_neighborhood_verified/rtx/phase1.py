"""Phase 1: run one G control, validate its optimized prefix, then screen 19 recipes."""

import argparse
import csv
import fcntl
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from typing import Any

from .recipe import CHECKPOINTS, DEFAULT, LEVELS, resolve
from .render import sha

CODE = Path(__file__).resolve().parent
HOME = Path.home() / "Library/Application Support/RICO"
SOURCE = HOME / "g-opt-1223/stage"
PROJECT = "jep-casanare-03"
SEED = 123464
DATA = f"b_{SEED}"
CONTROL = "d2-r1000"
PIN = {
    "source.sha": "68a1c6db0cb23836c77909116942136187c2f9cb09f433bb06787ae7047fe9a0",
    "expected-spec.json": "62340909095b3c906b124330757634eacb0a8e1519e0876af2009e9709bfe847",
    "hydrate.sh": "898fe37c7ca9c36456db5002ba2cb46eb03c71624ecc4c0ab9da32b4415c796a",
}


def ensure(ok: bool, reason: object) -> None:
    if not ok:
        raise ValueError(reason)


def read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def grid() -> dict[str, dict[str, float]]:
    recipes = {CONTROL: DEFAULT}
    for d, r in product(LEVELS["init_steps"], LEVELS["projection_lr"]):
        recipes[f"d{d}-r{round(r * 1e6)}"] = resolve(
            dict(init_steps=d, projection_lr=r)
        )
    ensure(len(recipes) == 20 and recipes[CONTROL] == DEFAULT, "grid drift")
    return recipes


def trial(key: str, revision: str) -> dict[str, Any]:
    from .refine import recipes

    return dict(
        commit=revision,
        seed=SEED,
        recipe=resolve(recipes()[key]) if key.startswith("x") else grid()[key],
        level=0 if key == CONTROL else 5,
        stop=32,
    )


def worker(key: str) -> None:
    from . import bench
    from .quick import compare_prefix

    revision = bench.COMMIT
    ensure(
        (CODE / "revision").read_text().strip() == revision
        and Path("inputs.checked").exists()
        and __debug__,
        "staging",
    )
    subprocess.run(["sha256sum", "-c", "bundle.sha", "--quiet"], cwd=CODE, check=True)
    spec = trial(key, revision)
    if key != CONTROL:
        # Sequential fits on one worker may share only a verified teacher.
        cache = bench.RUN / "cache-screen"
        cache.mkdir(parents=True, exist_ok=True)
        (bench.RUN / ("cache-" + key)).symlink_to(cache)
    bench.run(key, spec["level"], 32, spec["recipe"], SEED, key, screen=True)
    if key == CONTROL:
        # Use this exact control's teacher and compare on the same card and seed.
        (bench.RUN / "cache-probe").symlink_to(bench.RUN / ("cache-" + key))
        bench.run("probe", 5, 1, DEFAULT, SEED, "probe")
        base = bench.RUN / key / DATA
        probe = bench.RUN / "probe" / DATA
        result = compare_prefix(base, probe)
        bench.save(
            bench.RUN / key / "gate.json",
            dict(
                **result,
                commit=revision,
                seed=SEED,
                reference=sha(base / "receipt.sha"),
                probe=read(probe.parent / "pass.json"),
            ),
        )
    print("VERIFIED", key, flush=True)


def payload(path: Path, revision: str) -> None:
    for name, expected in PIN.items():
        ensure(sha(SOURCE / name) == expected, name)
    entries = {}
    for line in (SOURCE / "source.sha").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        ensure(sha(SOURCE / name) == digest, name)
        entries[name] = SOURCE / name
    entries.update({name: SOURCE / name for name in PIN})
    for name, src in entries.items():
        dst = path / name
        dst.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(src, dst)
    lib = path / "rtx"
    lib.mkdir()
    for src in [f for f in CODE.glob("*.py") if not f.name.startswith("test_")] + [
        CODE / "fit.sh"
    ]:
        shutil.copyfile(src, lib / src.name)
    (lib / "revision").write_text(revision + "\n")
    (lib / "bundle.sha").write_text(
        "".join(f"{sha(f)}  {f.name}\n" for f in sorted(lib.iterdir()))
    )
    with tarfile.open(path.parent / "stage.tgz", "w:gz") as tar:
        tar.add(path, arcname=".")


def files(control: bool) -> list[str]:
    names = [
        "training.json",
        "spec.json",
        "epochs.jsonl",
        "steps.jsonl",
        "init.json",
        "replay.json",
        "receipt.sha",
    ]
    names += [
        f"{prefix}{e}.{suffix}"
        for e in CHECKPOINTS
        for prefix, suffix in (("model-", "pt"), ("epoch", "npz"))
    ]
    return (
        ["trial.json", "pass.json", "fit.log", "gpu.csv"]
        + (["gate.json"] if control else [])
        + [f"{DATA}/{n}" for n in names]
    )


def validate(folder: Path, key: str, revision: str) -> list[dict[str, Any]]:
    status = read(folder / "pass.json")
    spec = trial(key, revision)
    ensure(status["trial"] == read(folder / "trial.json") == spec, key)
    result = status["result"]
    data = folder / DATA
    receipt = data / "receipt.sha"
    ensure(result["steps"] == 448 and result["receipt"] == sha(receipt), key)
    digests = {
        n: h
        for h, n in (
            line.split(maxsplit=1) for line in receipt.read_text().splitlines()
        )
    }
    for f in files(key == CONTROL):
        ensure((folder / f).is_file(), f)
        if f.startswith(DATA + "/") and f != DATA + "/receipt.sha":
            ensure(sha(folder / f) == digests[Path(f).name], f)
    ensure(
        read(data / "spec.json")["experiment"] == spec
        and read(data / "training.json")["HOLD_outcome_access"] is False,
        key,
    )
    if key == CONTROL:
        gate = read(folder / "gate.json")
        ensure(
            gate["passed"]
            and gate["commit"] == revision
            and gate["seed"] == SEED
            and gate["reference"] == result["receipt"]
            and gate["probe"]["result"]["cache_hit"],
            "prefix gate",
        )
    epochs = [
        json.loads(line) for line in (data / "epochs.jsonl").read_text().splitlines()
    ]
    ensure([r["epoch"] for r in epochs] == list(range(1, 33)), key)
    scores = []
    for e in CHECKPOINTS:
        row = epochs[e - 1]
        ensure(all(math.isfinite(row[k]) for k in ("raw", "adjusted")), key)
        ensure(result["parity"]["weights"][str(e)] == digests[f"model-{e}.pt"], key)
        scores.append(
            dict(
                fit=key,
                seed=SEED,
                depth=spec["recipe"]["init_steps"],
                rate=spec["recipe"]["projection_lr"],
                epoch=e,
                raw=row["raw"],
                adjusted=row["adjusted"],
            )
        )
    best = max(scores, key=lambda x: x["adjusted"])
    ensure(
        result["candidate"] == dict(epoch=best["epoch"], adjusted=best["adjusted"]), key
    )
    return scores


def allocation(zone: str) -> list[str]:
    return [
        "vp",
        "gpu",
        "--bare",
        "--machine",
        "g4-standard-48",
        "--spot",
        "--duration",
        "2h",
        "--ssh",
        "--gcp",
        PROJECT,
        "--json",
        "--zone",
        zone,
    ]


def lane(root: Path, revision: str, zone: str, keys: list[str]) -> None:
    session = Path(tempfile.mkdtemp(prefix="vm-", dir=root))
    with (session / "worker.json").open("wb") as out:
        subprocess.run(allocation(zone), stdout=out, check=True)
    info = read(session / "worker.json")
    vm = info["name"]
    ensure(
        info["project"] == PROJECT and bool(re.fullmatch(r"vp-gpu-[0-9-]+", vm)),
        session,
    )
    try:
        ensure(
            info["zone"] == zone
            and info["machine"] == "g4-standard-48"
            and info["model"] == "SPOT",
            session,
        )
        ssh = [
            "gcloud",
            "compute",
            "ssh",
            vm,
            "--configuration=work",
            "--project=" + PROJECT,
            "--zone=" + zone,
            "--tunnel-through-iap",
            "--quiet",
            "--ssh-flag=-T",
            "--command",
        ]
        pre = f'set -euo pipefail; umask 077; test "$(hostname -s)" = {vm}; test "$(id -un)" = machina; '
        setup = (
            pre
            + f"""test "$(nvidia-smi -L | wc -l)" -eq 1
nvidia-smi -L | grep 'RTX PRO 6000'
mkdir gnn_retrieval
cd gnn_retrieval
tar xzf -
export VM={vm} INSTANCE={int(info["id"])} ZONE={zone}
bash hydrate.sh"""
        )
        print(vm, keys, flush=True)
        with (
            (root / "stage.tgz").open("rb") as archive,
            (session / "hydrate.log").open("wb") as log,
        ):
            subprocess.run(
                ssh + [setup],
                stdin=archive,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        for key in keys:
            print("START", vm, key, flush=True)
            command = (
                pre
                + f"cd gnn_retrieval; base=$PWD; source env.sh; export G_COMMIT={revision} PYTHONPATH=$base; env/bin/python -P -u -m rtx.phase1 worker {key}"
            )
            with (session / (key + ".log")).open("wb") as log:
                subprocess.run(
                    ssh + [command], stdout=log, stderr=subprocess.STDOUT, check=True
                )
            dest = session / key
            dest.mkdir()
            take = (
                pre
                + f"cd gnn_retrieval/runs/{revision}/{key}; tar cf - "
                + " ".join(files(key == CONTROL))
            )
            with subprocess.Popen(ssh + [take], stdout=subprocess.PIPE) as pull:
                assert pull.stdout
                with tarfile.open(fileobj=pull.stdout, mode="r|") as tar:
                    for item in tar:
                        ensure(
                            item.isfile() and item.name in files(key == CONTROL),
                            item.name,
                        )
                        tar.extract(item, dest, filter="data")
                ensure(pull.wait() == 0, "collection")
            scores = validate(dest, key, revision)
            dest.rename(root / key)
            print("PASS", key, max(x["adjusted"] for x in scores), flush=True)
    finally:
        with (session / "release.log").open("wb") as log:
            subprocess.run(
                ["vp", "release", vm], stdout=log, stderr=subprocess.STDOUT, check=True
            )


def compare_inputs(root: Path) -> None:
    """Pair the screen on the same query order, hidden donors and noise."""

    def signature(key: str) -> list[tuple[str, ...]]:
        records = (root / key / DATA / "steps.jsonl").read_text().splitlines()
        ensure(len(records) == 448, key)
        return [
            tuple(row[k] for k in ("rows", "hidden", "noise", "rng"))
            for row in map(json.loads, records)
        ]

    ref = signature(CONTROL)
    start = read(root / CONTROL / DATA / "init.json")
    for k, c in grid().items():
        test = read(root / k / DATA / "init.json")
        ensure(
            all(start[x] == test[x] for x in ("keys", "ids", "probabilities", "draws")),
            k,
        )
        changed = {
            name for name, v in start["initial"].items() if test["initial"][name] != v
        }
        ensure(
            changed
            == ({"step_weight"} if c["init_steps"] != DEFAULT["init_steps"] else set()),
            (k, changed),
        )
        ensure(signature(k) == ref, ("unpaired", k))


def report(root: Path, revision: str) -> None:
    compare_inputs(root)
    scores = [row for key in grid() for row in validate(root / key, key, revision)]
    by_fit = [
        max((x for x in scores if x["fit"] == key), key=lambda x: x["adjusted"])
        for key in grid()
    ]
    by_fit.sort(key=lambda x: (-x["adjusted"], x["epoch"], x["fit"]))
    for name, records in (("scores", scores), ("ranking", by_fit)):
        with (root / (name + ".csv")).open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    print("20 fits, 140 scores. Top adjusted TUNE", by_fit[0])


def main() -> None:
    if sys.argv[1:2] == ["worker"]:
        worker(sys.argv[2])
        return
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action", choices=["plan", "preview", "control", "grid", "status", "report"]
    )
    p.add_argument("--cards", type=int, choices=range(1, 17), default=16)
    p.add_argument("--zone", default="asia-east1-a")
    p.add_argument("--launch", action="store_true")
    args = p.parse_args()
    ensure(bool(re.fullmatch("[a-z0-9-]+", args.zone)), "zone")
    os.umask(0o077)
    rev = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=CODE, text=True
    ).strip()
    root = HOME / "phase1" / rev
    print(root, flush=True)
    if args.action == "status":
        print("Collected", sum((root / k).is_dir() for k in grid()), "of 20")
        return
    if args.action == "report":
        report(root, rev)
        return
    if args.action == "preview":
        subprocess.run(allocation(args.zone) + ["--plan"], check=True)
        return
    schedule(args, rev, root)


def schedule(args: argparse.Namespace, rev: str, root: Path) -> None:
    ensure(
        not subprocess.check_output(
            ["git", "status", "--porcelain", "--", "."], cwd=CODE
        ),
        "commit the RTX directory first",
    )
    root.mkdir(exist_ok=True, parents=True)
    with (root / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = {k: trial(k, rev) for k in grid()}
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            payload(Path(tmp), rev)
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        todo = []
        for k in manifest:
            if (root / k).exists():
                validate(root / k, k, rev)
            else:
                todo.append(k)
        if args.action == "plan":
            print(
                "20 fits, 140 checkpoints, 8960 updates. Control first.",
                len(todo),
                "remaining.",
            )
            print("Grid card limit", args.cards, ". No resources requested.")
            return
        ensure(args.launch, "paid commands require --launch")
        if args.action == "control":
            todo = [k for k in todo if k == CONTROL]
        else:
            ensure(CONTROL not in todo, "run control first")
        if not todo:
            print("Already collected")
            return
        ensure(
            shutil.disk_usage(root).free > (len(todo) * 650 + 2000) * 10**6,
            "free space for checkpoints",
        )
        ensure(
            shutil.which("vp") is not None and shutil.which("gcloud") is not None,
            "vp and gcloud required",
        )
        with ThreadPoolExecutor(max_workers=args.cards) as pool:
            # Bound each lease even on a one-card deployment.
            for start in range(0, len(todo), args.cards * 5):
                batch = todo[start : start + args.cards * 5]
                jobs = [
                    pool.submit(lane, root, rev, args.zone, batch[i :: args.cards])
                    for i in range(min(args.cards, len(batch)))
                ]
                for job in jobs:
                    job.result()


if __name__ == "__main__":
    main()
