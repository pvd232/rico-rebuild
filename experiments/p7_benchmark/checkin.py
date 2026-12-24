"""Verify the selected P7 checkpoint receipt and score held-out predictions locally."""

import hashlib
import io
import json
import tarfile
from typing import BinaryIO

import numpy as np
from viper import api, execution
from viper.authoring import input, plan, stage
from viper.config import BuildConfig
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, build

from experiments.p7_checkin.score import TARGETS, _score, pearson_delta

FILES = {
    "receipt.sha",
    "selection.sha",
    "remote.json",
    "training.json",
    "steps.jsonl",
    "epochs.jsonl",
    "predictions.npz",
    "replay.json",
    "gates.npz",
    "spec.json",
}
RULE = "best_adjusted_tune_min8_patience5_max32"


def sha(raw: bytes) -> str:
    """Return the payload identity."""
    return hashlib.sha256(raw).hexdigest()


def read_packet(stream: BinaryIO) -> dict[str, bytes]:
    """Read only explicitly declared compact evidence; never accept checkpoints."""
    evidence = {}
    with tarfile.open(fileobj=stream, mode="r") as archive:
        for member in archive:
            if (
                member.name not in FILES
                or member.name in evidence
                or not member.isfile()
                or member.size > 32_000_000
            ):
                raise ValueError(member.name)
            payload = archive.extractfile(member)
            if payload is None:
                raise ValueError(member.name)
            evidence[member.name] = payload.read()
    if set(evidence) != FILES:
        raise ValueError("incomplete evidence")
    return evidence


def hashes(raw: bytes) -> dict[str, str]:
    """Parse a GNU sha256sum receipt, failing on duplicate names."""
    entries = [line.split() for line in raw.decode().splitlines()]
    result = {name: digest for digest, name in entries}
    if len(entries) != len(result):
        raise ValueError("duplicate receipt identity")
    return result


@build(config=BuildConfig)
def checkin(context: StageContext[BuildConfig]) -> None:
    """Validate the frozen selection before independently scoring both splits."""
    with context.input_file("packet").open() as stream:
        files = read_packet(stream)
    receipt = hashes(files["receipt.sha"])
    if set(receipt) != FILES - {"receipt.sha"} or any(
        sha(files[name]) != digest for name, digest in receipt.items()
    ):
        raise ValueError("evidence digest mismatch")
    selected = hashes(files["selection.sha"])
    remote = json.loads(files["remote.json"])
    if (
        selected["model.pt"] != remote["sha256"]
        or not remote["uri"].endswith("/" + remote["sha256"] + ".pt")
        or selected["training.json"] != sha(files["training.json"])
    ):
        raise ValueError("checkpoint receipt mismatch")
    training = json.loads(files["training.json"])
    spec = json.loads(files["spec.json"])
    scores = [row["metrics"]["pearson_delta"] for row in training["history"]]
    best_epoch = max(range(len(scores)), key=scores.__getitem__) + 1
    if (
        training["HOLD_outcome_access"]
        or training["seed"] != 123465
        or training["selection"]["rule"] != RULE
        or training["selected_epoch"] != best_epoch
        or training["selection"]["value"] != max(scores)
        or training["completed_passes"] != len(scores)
        or len(scores) > 32
        or spec["experiment"]["variant"] != "P7"
    ):
        raise ValueError("invalid training/selection record")
    if len(scores) < 32 and (len(scores) < 8 or len(scores) - best_epoch < 5):
        raise ValueError("early termination outside declared patience")
    rows = [json.loads(line) for line in files["epochs.jsonl"].splitlines()]
    if len(rows) != len(scores) or any(
        abs(row["adjusted"] - s) > 1e-12 for row, s in zip(rows, scores, strict=True)
    ):
        raise ValueError("selection trace differs from adjusted validation metrics")
    result = {}
    with np.load(io.BytesIO(files["predictions.npz"]), allow_pickle=False) as pred:
        for split, expected in TARGETS.items():
            truth = context.input_file(split).read_bytes()
            if sha(truth) != expected:
                raise ValueError("target identity drift")
            with np.load(io.BytesIO(truth), allow_pickle=False) as target:
                result[split] = _score(pred, target, split)
    if abs(result["tune"] - max(scores)) > 1e-7:
        raise ValueError(
            "selected score does not match independently measured prediction"
        )
    context.evaluate(pearson_delta, tuple(result.items()), epoch=best_epoch)
    context.outputs["scores"].write_text(
        json.dumps(
            dict(
                seed=training["seed"],
                selected_epoch=best_epoch,
                completed_passes=len(scores),
                selection_rule=RULE,
                checkpoint=remote,
                prediction_sha256=sha(files["predictions.npz"]),
                target_sha256=TARGETS,
                **result,
            ),
            indent=2,
        )
        + "\n"
    )


def main() -> None:
    """Publish native observed score evidence from the exact collected packet."""
    declaration = stage(
        checkin,
        stage_id="p7_benchmark_tune",
        inputs=(
            input(
                "packet",
                path="inputs/recovered/p7_benchmark/packet.tar",
                data_role=DataRole.TEST,
            ),
            input(
                "tune",
                path="inputs/recovered/p7_benchmark/tune.npz",
                data_role=DataRole.TUNE,
            ),
            input(
                "hold",
                path="inputs/recovered/p7_benchmark/hold.npz",
                data_role=DataRole.TEST,
            ),
        ),
        outputs={
            "scores": output(relative_path="scores.json", data_role=DataRole.TEST)
        },
        computations=(pearson_delta,),
        file_access="declared",
    )
    result = execution.run(plan(stage=declaration, framework="numpy", seed=123465))
    api.verify_run(run=result.path)
    print(result.run_id, result.path, flush=True)


if __name__ == "__main__":
    main()
