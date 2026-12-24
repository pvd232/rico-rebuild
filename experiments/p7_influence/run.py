"""Dispatch each P7 calibration cell once and retain its TUNE interventions."""

import hashlib
import io
import json
import re
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
from viper import api, artifact, execution
from viper.authoring import experiment, input, plan, replicate, stage, variant
from viper.config import DiagnosticConfig
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, diagnostic

ROOT = Path.home() / "Library/Application Support/RICO"
SOURCE = ROOT / "activity-1223/gated-retry"
STORE = ROOT / "p7-influence"
SCRIPT = Path(__file__).with_name("worker.sh")


def unpack(data: bytes, names: set[str]) -> dict[str, bytes]:
    """Accept only explicitly listed diagnostic files, excluding checkpoints."""
    result = {}
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        for item in archive:
            if (
                item.name not in names
                or item.name in result
                or not item.isfile()
                or item.size > 16_000_000
            ):
                raise ValueError(item.name)
            stream = archive.extractfile(item)
            if stream is None:
                raise ValueError(item.name)
            result[item.name] = stream.read()
    if set(result) != names:
        raise ValueError("Incomplete diagnostic archive")
    return result


def sha(data: bytes) -> str:
    """Bind a remote packet or trial to the bytes actually received."""
    return hashlib.sha256(data).hexdigest()


@diagnostic(config=DiagnosticConfig)
def fit(context: StageContext[DiagnosticConfig]) -> None:
    """Execute one matched trial and certify its calibration, draws and score."""
    req = json.loads(context.input_file("request").read_bytes())
    seed, dose = req["seed"], req["dose"]
    vm, zone = req["vm"], req["zone"]
    assert re.fullmatch(r"vp-gpu-\d+-\d+", vm) and re.fullmatch("[a-z0-9-]+", zone)
    assert seed in (123464, 123465, 123466) and dose in (5, 10, 20)
    script = SCRIPT.read_bytes()
    assert sha(script) == req["worker"]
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
        f"test $(hostname -s) = {vm} && cd influence && bash -s -- {seed} {dose}",
    ]
    raw = subprocess.check_output(command, input=script)
    prefix = f"p7_{dose}/"
    packet = unpack(raw, {prefix + "packet.tar", prefix + "trial.json"})
    spec = json.loads(packet[prefix + "trial.json"])
    original = req["original"]
    assert spec["parent_driver"] == original["driver"]
    assert all(spec[k] == v for k, v in original.items() if k != "driver")
    assert (
        spec["calibration_target"] == dose / 100
        and spec["activity_rms_fraction"] == 1.0
    )
    outer = unpack(packet[prefix + "packet.tar"], {"remote.json", "evidence.tgz"})
    remote = json.loads(outer["remote.json"])
    data = unpack(
        outer["evidence.tgz"],
        {
            "receipt.sha",
            "steps.jsonl",
            "epochs.jsonl",
            "training.json",
            "replay.json",
            "gates.npz",
            "predictions.npz",
        },
    )
    hashes = {
        n: h for h, n in map(str.split, data["receipt.sha"].decode().splitlines())
    }
    assert all(sha(v) == hashes[k] for k, v in data.items() if k != "receipt.sha")
    assert remote["sha256"] == hashes["model-16.pt"] and remote["uri"].endswith(
        "/" + remote["sha256"] + ".pt"
    )
    training = json.loads(data["training.json"])
    assert training["seed"] == seed and training["HOLD_outcome_access"] is False
    assert training["selected_epoch"] == training["completed_passes"] == 16
    assert len(data["steps.jsonl"].splitlines()) == 224
    rows = list(map(json.loads, data["epochs.jsonl"].splitlines()))
    assert [r["draws"] for r in rows] == req["draws"]
    cal = training["initialization"]["calibration"]
    assert abs(cal["achieved"] - dose / 100) < 2e-5
    np.testing.assert_allclose(
        np.array(cal["gain"]) / sum(cal["gain"]),
        [0.12, 0.05, 0.01, 0.78, 0.02, 0.02],
        atol=2e-5,
    )
    with np.load(io.BytesIO(data["gates.npz"])) as gates:
        assert gates["gate"].shape == (82, 6) and gates["score"].shape == (82,)
        assert abs(gates["score"].mean() - rows[-1]["adjusted"]) < 1e-7
        result = {k: gates[k].tolist() for k in gates.files}
    result.update(
        spec=spec,
        remote=remote,
        calibration=cal,
        tune=rows[-1]["adjusted"],
        receipt=sha(data["receipt.sha"]),
    )
    context.outputs["receipt"].write_text(json.dumps(result, allow_nan=False))
    context.outputs["packet"].write_bytes(raw)


def run(seed: int, dose: int) -> None:
    """Verify the completed VIPER stage before exposing the cell to comparison."""
    folder = STORE / str(seed)
    worker = json.loads((folder / "worker.json").read_text())
    target = folder / f"score-{dose}.json"
    if target.exists():
        return
    original = json.loads((folder / "original.json").read_text())
    assert original["seed"] == seed and original["variant"] == "P7"
    old = SOURCE / "scores" / f"P7{seed % 10}" / f"b_{seed}" / "epochs.jsonl"
    draws = [json.loads(r)["draws"] for r in old.read_text().splitlines()]
    assert len(draws) == 16
    key = f"p7_influence_{dose}_{seed}"
    path = Path("inputs") / (key + ".json")
    path.write_text(
        json.dumps(
            dict(
                original=original,
                draws=draws,
                seed=seed,
                dose=dose,
                vm=worker["name"],
                zone=worker["zone"],
                worker=sha(SCRIPT.read_bytes()),
            )
        )
    )
    job = stage(
        fit,
        stage_id="fit",
        inputs=(input("request", path=path.as_posix(), data_role=DataRole.TUNE),),
        outputs={
            "receipt": output(relative_path="receipt.json", data_role=DataRole.TUNE),
            "packet": output(relative_path="packet.tar", data_role=DataRole.TEST),
        },
        reuse="never",
    )
    study = experiment(
        experiment_id=key,
        variants=(variant("matched", stages=(job,), estimator=job.outputs["receipt"]),),
        replicates=(replicate(seed=seed),),
    )
    result = execution.run(plan(experiment=study, framework="numpy"))
    api.verify_run(run=result.path)
    receipt = json.loads(artifact(result.run_id, "receipt", stage="fit").read_bytes())
    receipt["run"] = str(result.run_id)
    temp = target.with_suffix(".tmp")
    temp.write_text(json.dumps(receipt))
    temp.replace(target)
    print(seed, dose, result.run_id, receipt["tune"], flush=True)


if __name__ == "__main__":
    for level in (10, 5, 20):
        run(int(sys.argv[1]), level)
