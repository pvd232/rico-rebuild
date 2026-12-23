"""Compare three locked G configurations using the same three fresh seeds."""

import hashlib
import io
import json
import re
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

from experiments.gnn_neighborhood_verified.held_scores import (
    HOLD,
    OUT,
    TUNE,
    metric,
    source,
)

CONFIGS = {"d2-r1000": 12, "x2-r6000": 8, "x1-r6000": 10}
SEEDS = (123467, 123468, 123469)
SCRIPT = Path(__file__).with_name("peak_replay.sh")


def digest(raw: bytes) -> str:
    """Hash the original transferred bytes before analysis."""
    return hashlib.sha256(raw).hexdigest()


def inspect_packet(raw: bytes, req: dict[str, Any]) -> dict[str, Any]:
    """Check the training record and capture the per-update matching signature."""
    epoch = CONFIGS[req["fit"]]
    with tarfile.open(fileobj=io.BytesIO(raw)) as tar:

        def read(name: str) -> bytes:
            """Read a single regular evidence file in memory."""
            stream = tar.extractfile(name)
            assert stream is not None
            return stream.read()

        hashes = {
            name: h
            for h, name in map(str.split, read("receipt.sha").decode().splitlines())
        }
        for name in (
            "spec.json",
            "steps.jsonl",
            "epochs.jsonl",
            "training.json",
            "predictions.npz",
            f"epoch{epoch}.npz",
        ):
            assert digest(read(name)) == hashes[name]
        spec = json.loads(read("spec.json"))["experiment"]
        assert spec == req["trial"]
        tr = json.loads(read("training.json"))
        assert tr["HOLD_outcome_access"] is False and tr["seed"] == req["seed"]
        assert tr["completed_passes"] == tr["selected_epoch"] == epoch
        ck = read("checkpoint.uri").decode().strip()
        assert ck.endswith("/" + hashes[f"model-{epoch}.pt"] + ".pt")
        log = list(map(json.loads, read("epochs.jsonl").splitlines()))
        steps = list(map(json.loads, read("steps.jsonl").splitlines()))
        assert len(steps) == 14 * epoch and len(log) == epoch
        with (
            np.load(io.BytesIO(read("predictions.npz"))) as pred,
            np.load(io.BytesIO(read(f"epoch{epoch}.npz"))) as saved,
        ):
            np.testing.assert_allclose(
                pred["tune"], saved["adjusted"], atol=1e-6, rtol=1e-5
            )
        pairing = [
            digest(
                json.dumps(
                    [row[k] for k in ("rows", "hidden", "noise", "rng")], sort_keys=True
                ).encode()
            )
            for row in steps
        ]
        return dict(
            fit=req["fit"],
            seed=req["seed"],
            epoch=epoch,
            checkpoint=ck,
            expected=log[-1]["adjusted"],
            expected_raw=log[-1]["raw"],
            pairing=pairing,
            draws=[r["draws"] for r in log],
            packet=digest(raw),
        )


@diagnostic(config=DiagnosticConfig)
def measure(context: StageContext[DiagnosticConfig]) -> None:
    """Persist a seed-specific checkpoint and its predictions before scoring HOLD."""
    req = json.loads(context.input_file("recipe").read_bytes())
    vm, zone, seed, name = req["vm"], req["zone"], req["seed"], req["fit"]
    assert seed in SEEDS and name in CONFIGS
    assert re.fullmatch(r"vp-gpu-\d+-\d+", vm) and re.fullmatch("[a-z0-9-]+", zone)
    script = SCRIPT.read_bytes()
    assert digest(script) == req["script"]
    command = [
        "gcloud",
        "compute",
        "ssh",
        vm,
        "--configuration=work",
        "--project=jep-casanare-03",
        "--zone=" + zone,
        "--tunnel-through-iap",
        "--quiet",
        "--ssh-flag=-T",
        "--command",
        f"test $(hostname -s) = {vm} && cd gnn_retrieval && bash -s -- {name} replicate {seed}",
    ]
    raw = subprocess.check_output(command, input=script)
    receipt = inspect_packet(raw, req)
    context.outputs["packet"].write_bytes(raw)
    context.outputs["receipt"].write_text(json.dumps(receipt, allow_nan=False))


def run(host: str, seed: int, name: str) -> None:
    """Register a fresh training seed or reuse its verified VIPER packet."""
    worker = json.loads((OUT / f"{host}.json").read_text())
    key = f"fresh_{seed}_{name.replace('-', '_')}"
    ref = source(name)
    trial = dict(
        ref["request"]["trial"],
        commit="54a37d99241558c3beb19869721750679e2e3921",
        seed=seed,
        level=5,
        stop=CONFIGS[name],
    )
    dest = OUT / "fresh"
    dest.mkdir(exist_ok=True)
    record = dest / f"{key}.json"
    if not record.exists():
        path = Path("inputs") / f"{key}.json"
        path.write_text(
            json.dumps(
                dict(
                    vm=worker["name"],
                    zone=worker["zone"],
                    seed=seed,
                    fit=name,
                    trial=trial,
                    parent=ref["run"],
                    script=digest(SCRIPT.read_bytes()),
                )
            )
        )
        job = stage(
            measure,
            stage_id="fit",
            inputs=(input("recipe", path=path.as_posix(), data_role=DataRole.TUNE),),
            outputs={
                "packet": output(relative_path="packet.tar", data_role=DataRole.TEST),
                "receipt": output(
                    relative_path="receipt.json", data_role=DataRole.TUNE
                ),
            },
            reuse="never",
        )
        study = experiment(
            experiment_id=key,
            variants=(
                variant("locked", stages=(job,), estimator=job.outputs["receipt"]),
            ),
            replicates=(replicate(seed=seed),),
        )
        result = execution.run(plan(experiment=study, framework="numpy"))
        api.verify_run(run=result.path)
        receipt = json.loads(
            artifact(result.run_id, "receipt", stage="fit").read_bytes()
        )
        receipt["run"] = str(result.run_id)
        record.write_text(json.dumps(receipt))
    r = json.loads(record.read_text())
    raw = artifact(r["run"], "packet", stage="fit").read_bytes()
    assert digest(raw) == r["packet"]
    with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
        stream = tar.extractfile("predictions.npz")
        assert stream is not None
        pred = np.load(io.BytesIO(stream.read()))
    assert (
        digest(HOLD.read_bytes())
        == "574cda0b0d8f38dd2d47135819a3623ab3239ce3457e309b104e5937ab530ff8"
    )
    for split, truth, count in (("tune", TUNE, 82), ("hold", HOLD, 272)):
        with np.load(truth) as data:
            ids = data["perts"].tolist()
            names = pred[split + "_names"].tolist()
            assert len(set(names)) == len(names) == len(ids) == count and set(
                names
            ) == set(ids)
            order = [names.index(n) for n in ids]
            for suffix, prefix in (("", ""), ("_raw", "raw_")):
                values = metric(pred[split + suffix][order], data["historical"])
                r[prefix + split] = float(values.mean())
                r[prefix + split + "_rows"] = values.tolist()
    assert (
        abs(r["tune"] - r["expected"]) < 1e-7
        and abs(r["raw_tune"] - r["expected_raw"]) < 1e-7
    )
    record.write_text(json.dumps(r, allow_nan=False))
    print(name, seed, r["tune"], r["hold"], r["run"], flush=True)


if __name__ == "__main__":
    for fit in CONFIGS:
        run(sys.argv[1], int(sys.argv[2]), fit)
