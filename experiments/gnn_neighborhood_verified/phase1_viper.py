"""Register archived G fits and dispatch missing fits through VIPER."""

import hashlib
import io
import json
import re
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any

from viper import api, artifact, execution
from viper.authoring import experiment, input, plan, replicate, stage, variant
from viper.config import DiagnosticConfig
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, diagnostic

from experiments.gnn_neighborhood_verified.rtx import phase1 as p

REV = "c2cdf7cb808367a0159aa5887825f69e42d0c392"
ROOT = p.HOME / "phase1" / REV
STORE = ROOT / "viper"
PAYLOAD = "04cb643ecf77b0d1d9f1982144d9f9cc469377463d114bd9814021388add90aa"
META = (
    "training.json",
    "spec.json",
    "epochs.jsonl",
    "steps.jsonl",
    "init.json",
    "replay.json",
    "receipt.sha",
)


def digest(text: str) -> str:
    """Hash original UTF-8 evidence bytes before parsing."""
    return hashlib.sha256(text.encode()).hexdigest()


def evidence(key: str) -> dict[str, str]:
    """Check archived checkpoints locally and retain compact source records."""
    folder = ROOT / key
    p.validate(folder, key, REV)
    names = ["trial.json", "pass.json", *(p.DATA + "/" + n for n in META)]
    if key == p.CONTROL:
        names.append("gate.json")
    return {name: (folder / name).read_text() for name in names}


def verify(
    key: str, files: dict[str, str], revision: str = REV
) -> list[dict[str, Any]]:
    """Bind all seven TUNE checkpoints to the fit specification and receipt."""
    spec = p.trial(key, revision)
    status = json.loads(files["pass.json"])
    p.ensure(status["trial"] == json.loads(files["trial.json"]) == spec, key)
    data = {name: files[p.DATA + "/" + name] for name in META}
    result = status["result"]
    p.ensure(digest(data["receipt.sha"]) == result["receipt"], key)
    hashes = {
        n: h for h, n in (line.split() for line in data["receipt.sha"].splitlines())
    }
    for name in META[:-1]:
        p.ensure(digest(data[name]) == hashes[name], name)
    p.ensure(json.loads(data["training.json"])["HOLD_outcome_access"] is False, key)
    p.ensure(json.loads(data["spec.json"])["experiment"] == spec, key)
    p.ensure(len(data["steps.jsonl"].splitlines()) == result["steps"] == 448, key)
    epochs = list(map(json.loads, data["epochs.jsonl"].splitlines()))
    p.ensure([r["epoch"] for r in epochs] == list(range(1, 33)), key)
    for e in p.CHECKPOINTS:
        p.ensure(hashes[f"model-{e}.pt"] == result["parity"]["weights"][str(e)], key)
    rows = [dict(epoch=e, adjusted=epochs[e - 1]["adjusted"]) for e in p.CHECKPOINTS]
    p.ensure(max(rows, key=lambda r: r["adjusted"]) == result["candidate"], key)
    return rows


def remote(key: str, request: dict[str, Any]) -> dict[str, str]:
    """Submit once to a hydrated worker and collect its retained evidence."""
    vm, zone = request["vm"], request["zone"]
    revision = request["trial"]["commit"]
    p.ensure(bool(re.fullmatch("[0-9a-f]{40}", revision)), key)
    p.ensure(
        bool(re.fullmatch(r"vp-gpu-\d+-\d+", vm) and re.fullmatch("[a-z0-9-]+", zone)),
        vm,
    )
    command = [
        "gcloud",
        "compute",
        "ssh",
        vm,
        "--configuration=work",
        "--project=" + p.PROJECT,
        "--zone=" + zone,
        "--tunnel-through-iap",
        "--quiet",
        "--ssh-flag=-T",
        "--command",
        f"test $(hostname -s) = {vm} && cd gnn_retrieval && bash -s -- {key} {revision}",
    ]
    script = Path(__file__).with_name("phase1_remote.sh").read_bytes()
    p.ensure(hashlib.sha256(script).hexdigest() == request["script"], key)
    raw = subprocess.check_output(command, input=script)
    with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
        files = {}
        for member in tar:
            stream = tar.extractfile(member)
            if stream is None or not member.isfile():
                raise ValueError(member.name)
            files[member.name] = stream.read().decode()
    return files


@diagnostic(config=DiagnosticConfig)
def screen(context: StageContext[DiagnosticConfig]) -> None:
    """Import evidence or run the pinned remote fit, then certify its TUNE log."""
    request = json.loads(context.input_file("request").read_bytes())
    key = request["key"]
    revision = request["trial"]["commit"] if key.startswith("x") else REV
    p.ensure(request["trial"] == p.trial(key, revision), key)
    if key.startswith("x"):
        p.ensure(
            set(request["parents"]) == set(p.grid()) and "archive" not in request, key
        )
    else:
        p.ensure(request["payload"] == PAYLOAD, key)
    files = request["archive"] if "archive" in request else remote(key, request)
    scores = verify(key, files, revision)
    report = dict(request=request, scores=scores, evidence=files)
    context.outputs["receipt"].write_text(json.dumps(report, allow_nan=False))


def run(key: str) -> None:
    """Verify the VIPER run before publishing its local lookup receipt."""
    refined = key.startswith("x")
    phase = "rtx_phase2" if refined else "rtx_phase1"
    revision = (
        subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        if refined
        else REV
    )
    root = p.HOME / "phase2" / revision if refined else ROOT
    store = root / "viper"
    path = Path("inputs") / phase / f"{key}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    store.mkdir(exist_ok=True)
    target = store / f"{key}.json"
    if target.exists():
        print("Registered", key, p.read(target)["run"], flush=True)
        return
    request: dict[str, Any] = dict(
        key=key, trial=p.trial(key, revision), payload=PAYLOAD
    )
    if refined:
        request.update(
            parents=p.read(root / "parents.json"), payload=p.sha(root / "stage.tgz")
        )
        p.ensure(
            request["trial"] == p.read(root / "manifest.json")[key]
            and request["payload"] == (root / "stage.sha").read_text(),
            key,
        )
    if not refined and (ROOT / key).exists():
        request.update(archive=evidence(key))
    else:
        worker = p.read(store / key / "worker.json")
        request.update(
            vm=worker["name"],
            zone=worker["zone"],
            script=p.sha(Path(__file__).with_name("phase1_remote.sh")),
        )
    path.write_text(json.dumps(request, sort_keys=True))
    job = stage(
        screen,
        stage_id="import_fit" if "archive" in request else "dispatch_fit",
        inputs=(input("request", path=path.as_posix(), data_role=DataRole.TUNE),),
        outputs={
            "receipt": output(relative_path="receipt.json", data_role=DataRole.TUNE)
        },
        reuse="never",
    )
    study = experiment(
        experiment_id=phase + "_" + key.replace("-", "_"),
        variants=(variant("screen", stages=(job,), estimator=job.outputs["receipt"]),),
        replicates=(replicate(seed=p.SEED),),
    )
    result = execution.run(plan(experiment=study, framework="numpy"))
    api.verify_run(run=result.path)
    receipt = json.loads(
        artifact(result.run_id, "receipt", stage=job.stage_id).read_bytes()
    )
    p.ensure(receipt["request"] == request, key)
    receipt["run"] = str(result.run_id)
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(receipt))
    tmp.replace(target)
    print(key, result.run_id, max(r["adjusted"] for r in receipt["scores"]), flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        run(name)
