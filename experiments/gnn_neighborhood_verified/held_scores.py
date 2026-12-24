"""Replay frozen sweep choices and score named TUNE and HOLD rows together."""

import csv
import hashlib
import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
from viper import api, artifact, execution
from viper.authoring import experiment, input, plan, replicate, stage, variant
from viper.config import DiagnosticConfig
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, diagnostic

from experiments.gnn_neighborhood_verified.phase1_viper import STORE, verify

HOME = STORE.parents[2]
SECOND = HOME / "phase2/54a37d99241558c3beb19869721750679e2e3921/viper"
OUT = HOME / "hold-rtx"
CODE = Path(__file__).parent
EXTRA = ("x1-r6000", "x2-r6000", "x3-r6000", "x2-r4500", "x1-r4500", "x1-r9000")


def sha(raw: bytes) -> str:
    """Hash exact source or prediction bytes."""
    return hashlib.sha256(raw).hexdigest()


def source(key: str) -> dict[str, Any]:
    """Read the original verified training receipt before choosing an epoch."""
    store = STORE if key.startswith("d") else SECOND
    record = json.loads((store / f"{key}.json").read_text())
    assert record["scores"] == verify(
        key, record["evidence"], record["request"]["trial"]["commit"]
    )
    return record


def execute(host: str, key: str, epoch: int) -> Path:
    """Collect a compact replay on a private worker, reusing completed packets."""
    dest = OUT / f"{key}-{epoch}.tar"
    if dest.exists() and dest.stat().st_size:
        return dest
    rec = source(key)
    evidence = rec["evidence"]
    folder = "b_123464/"
    hashes = {
        n: h for h, n in map(str.split, evidence[folder + "receipt.sha"].splitlines())
    }
    worker = json.loads((OUT / f"{host}.json").read_text())
    vm = worker["name"]
    ssh = [
        "gcloud",
        "compute",
        "ssh",
        vm,
        "--configuration=work",
        "--project=jep-casanare-03",
        "--zone=" + worker["zone"],
        "--tunnel-through-iap",
        "--quiet",
        "--ssh-flag=-T",
        "--command",
    ]
    pre = f"set -eu; umask 077; test $(hostname -s) = {vm}; cd gnn_retrieval; test -e inputs.checked; "
    if epoch == 10:
        assert key in EXTRA
        script = "peak_replay.sh"
        args = f"{key} {hashes['epoch10.npz']}"
    else:
        assert epoch == max(rec["scores"], key=lambda r: r["adjusted"])["epoch"]
        script = "held_replay.sh"
        args = f"{key} {epoch}"
        packet = io.BytesIO()
        with tarfile.open(fileobj=packet, mode="w") as tar:

            def put(name: str, raw: bytes) -> None:
                """Supply only the selected checkpoint and provenance sidecars."""
                entry = tarfile.TarInfo(name)
                entry.size = len(raw)
                tar.addfile(entry, io.BytesIO(raw))

            names = ["training.json", "epochs.jsonl", "spec.json"]
            for name in names:
                put(folder + name, evidence[folder + name].encode())
            files = [f"model-{epoch}.pt", f"epoch{epoch}.npz"]
            if "remote.json" in evidence:
                put("uri", json.loads(evidence["remote.json"])["uri"].encode())
            else:
                for name in files:
                    tar.add(STORE.parent / key / folder / name, arcname=folder + name)
            put(
                folder + "selected.sha",
                "".join(f"{hashes[n]}  {n}\n" for n in files + names).encode(),
            )
        subprocess.run(
            ssh + [pre + f"mkdir -p held/{key}; tar xf - -C held/{key}"],
            input=packet.getvalue(),
            check=True,
        )
    tmp = dest.with_suffix(".partial")
    with tmp.open("wb") as out:
        subprocess.run(
            ssh + [pre + "bash -s -- " + args],
            input=(CODE / script).read_bytes(),
            stdout=out,
            check=True,
        )
    with tarfile.open(tmp) as tar:
        assert "predictions.npz" in tar.getnames()
    tmp.replace(dest)
    return dest


def metric(y: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Give each perturbation equal weight after centering over genes."""

    def unit(x: np.ndarray) -> np.ndarray:
        """Center and normalize each response profile in float64."""
        a = x.astype(np.float64)
        a -= a.mean(1, keepdims=True)
        return a / np.linalg.norm(a, axis=1, keepdims=True)

    assert y.shape == t.shape and y.shape[1] == 5000
    return (unit(y) * unit(t)).sum(1)


def scores(
    packet: bytes, tune: bytes, hold: bytes, meta: dict[str, Any]
) -> dict[str, Any]:
    """Check prediction identity and frozen TUNE parity before reporting HOLD."""
    assert (
        sha(hold) == "574cda0b0d8f38dd2d47135819a3623ab3239ce3457e309b104e5937ab530ff8"
    )
    with tarfile.open(fileobj=io.BytesIO(packet)) as tar:

        def read(name: str) -> bytes:
            """Read one named member without extracting any files."""
            member = tar.extractfile(name)
            assert member is not None
            return member.read()

        if meta["epoch"] == 10:
            assert sha(read("epoch10.npz")) == meta["prediction"]
            meta["checkpoint"] = read("checkpoint.uri").decode().strip()
            assert json.loads(read("training.json"))["HOLD_outcome_access"] is False
        else:
            assert meta["prediction"] in read("selected.sha").decode()
            assert json.loads(read("replay.json"))["epoch"] == meta["epoch"]
        data = np.load(io.BytesIO(read("predictions.npz")), allow_pickle=False)
    result: dict[str, Any] = {**meta, "packet": sha(packet)}
    for split, truth, n in (("tune", tune, 82), ("hold", hold, 272)):
        ref = np.load(io.BytesIO(truth), allow_pickle=False)
        ids = ref["perts"].tolist()
        names = data[split + "_names"].tolist()
        assert len(names) == len(set(names)) == len(ids) == n and set(names) == set(ids)
        aligned = ref["historical"][[ids.index(q) for q in names]]
        for prefix, suffix in (("raw_", "_raw"), ("", "")):
            vals = metric(data[split + suffix], aligned)
            assert np.isfinite(vals).all()
            result[prefix + split] = float(vals.mean())
        if split == "tune":
            assert abs(result["tune"] - meta["expected"]) < 1e-7
            assert abs(result["raw_tune"] - meta["expected_raw"]) < 1e-7
    return result


def metadata(key: str, epoch: int) -> dict[str, Any]:
    """Link each replay to the original run and its recorded epoch digest."""
    rec = source(key)
    data = rec["evidence"]
    row = json.loads(data["b_123464/epochs.jsonl"].splitlines()[epoch - 1])
    digests = {
        n: h for h, n in map(str.split, data["b_123464/receipt.sha"].splitlines())
    }
    return dict(
        fit=key,
        epoch=epoch,
        run=rec["run"],
        expected=row["adjusted"],
        expected_raw=row["raw"],
        prediction=digests[f"epoch{epoch}.npz"],
        checkpoint=digests.get(f"model-{epoch}.pt"),
    )


TUNE = HOME / "activity-1223/p6/g/corrected/work/M/tune_truth.npz"
HOLD = HOME / "string112-1221-2106/refs/hold.npz"


def lane(host: str, keys: list[str]) -> None:
    """Run independently recoverable replays serially on a single GPU."""
    for key in keys:
        name = key.removesuffix(":10")
        epoch = (
            10
            if key.endswith(":10")
            else max(source(name)["scores"], key=lambda r: r["adjusted"])["epoch"]
        )
        path = execute(host, name, epoch)
        result = scores(
            path.read_bytes(),
            TUNE.read_bytes(),
            HOLD.read_bytes(),
            metadata(name, epoch),
        )
        path.with_suffix(".json").write_text(json.dumps(result, allow_nan=False))
        print(name, epoch, result["tune"], result["hold"], flush=True)


@diagnostic(config=DiagnosticConfig)
def grade(context: StageContext[DiagnosticConfig]) -> None:
    """Recompute all reported correlations from frozen packets and reference data."""
    meta = json.loads(context.input_file("manifest").read_bytes())
    tune = context.input_file("tune").read_bytes()
    hold = context.input_file("hold").read_bytes()
    rows = [
        scores(context.input_file(name).read_bytes(), tune, hold, item)
        for name, item in meta.items()
    ]
    context.outputs["report"].write_text(json.dumps(rows, allow_nan=False))


def publish() -> None:
    """Store the complete result in VIPER and export its TUNE-ordered table."""
    dest = Path("inputs/held_scores")
    dest.mkdir(parents=True, exist_ok=True)
    items = {}
    for file in sorted(OUT.glob("[dx]*-*.tar")):
        key, epoch = file.stem.rsplit("-", 1)
        items["case" + str(len(items))] = (file, metadata(key, int(epoch)))
    manifest = dest / "manifest.json"
    manifest.write_text(json.dumps({k: v[1] for k, v in items.items()}))
    paths = dict(
        manifest=manifest, tune=TUNE, hold=HOLD, **{k: v[0] for k, v in items.items()}
    )
    inputs = []
    for name, path in paths.items():
        target = dest / path.name
        if path != target and not target.exists():
            target.hardlink_to(path)
        assert target.samefile(path)
        inputs.append(
            input(
                name,
                path=target.as_posix(),
                data_role=DataRole.TUNE
                if name in ("tune", "manifest")
                else DataRole.TEST,
            )
        )
    job = stage(
        grade,
        stage_id="grade",
        inputs=tuple(inputs),
        outputs={
            "report": output(relative_path="scores.json", data_role=DataRole.TEST)
        },
        file_access="declared",
        reuse="never",
    )
    study = experiment(
        experiment_id="rtx_held_scores",
        variants=(variant("frozen", stages=(job,), estimator=job.outputs["report"]),),
        replicates=(replicate(seed=123464),),
    )
    run = execution.run(plan(experiment=study, framework="numpy"))
    api.verify_run(run=run.path)
    rows = json.loads(artifact(run.run_id, "report", stage="grade").read_bytes())
    with (CODE / "rtx/held_scores.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: -r["tune"]))
    print(run.run_id, len(rows))


if __name__ == "__main__":
    if sys.argv[1] == "publish":
        publish()
    else:
        lane(sys.argv[1], sys.argv[2:])
