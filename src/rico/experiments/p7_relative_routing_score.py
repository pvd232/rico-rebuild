"""Native VIPER score and source verification for the relative-routing P7 fit."""

import io
import json
import os
import tarfile
import zipfile
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
from viper import api, execution
from viper.authoring import input, plan, stage
from viper.config import BuildConfig
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, build

from experiments.p7_benchmark.checkin import FILES, RULE, hashes, sha
from experiments.p7_checkin.score import TARGETS, _score, pearson_delta
from rico.experiments.p7_relative_routing import COMMIT

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "inputs/recovered/p7_relative_routing"
REPAIR = ROOT / ".viper/repair/p7_relative_routing"
PACKET_FILES = FILES | {"routing_preflight.json"}
SOURCES = {
    "selected_driver.py": "driver",
    "relative_routing.py": "routing_source_sha256",
    "decoder.py": "decoder_source_sha256",
    "decoder_prior.py": "decoder_prior_sha256",
    "worker.sh": "worker_sha256",
}


def read_packet(stream: BinaryIO) -> dict[str, bytes]:
    """Read exact bounded evidence members, without any checkpoint payload."""
    result = {}
    with tarfile.open(fileobj=stream, mode="r") as archive:
        for item in archive:
            if (
                item.name not in PACKET_FILES
                or item.name in result
                or not item.isfile()
                or item.size > 32_000_000
            ):
                raise ValueError(item.name)
            payload = archive.extractfile(item)
            if payload is None:
                raise ValueError(item.name)
            result[item.name] = payload.read()
    if set(result) != PACKET_FILES:
        raise ValueError("incomplete packet")
    return result


def verify_source(raw: bytes, trial: dict[str, Any]) -> None:
    """Bind exact worker driver, source adapter and committed decoder to the trial."""
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        names = archive.namelist()
        if len(set(names)) != len(names) or set(names) != set(SOURCES) | {"trial.json"}:
            raise ValueError("source snapshot members")
        if (
            json.loads(archive.read("trial.json")) != trial
            or trial["routing_commit"] != COMMIT
        ):
            raise ValueError("source trial differs")
        for name, key in SOURCES.items():
            if sha(archive.read(name)) != trial[key]:
                raise ValueError((name, "source hash mismatch"))


def diagnostics(
    files: dict[str, bytes], reference: dict[str, Any]
) -> dict[str, object]:
    """Validate matched initialization/draws and actual redistributed weights."""
    training = json.loads(files["training.json"])
    epochs = [json.loads(line) for line in files["epochs.jsonl"].splitlines()]
    draws = [row["draws"] for row in epochs]
    prior = reference["draws"]
    common = min(len(draws), len(prior))
    if (
        draws[:common] != prior[:common]
        or training["initialization"]["calibration"] != reference["calibration"]
    ):
        raise ValueError("frozen baseline pairing mismatch")
    preflight = json.loads(files["routing_preflight.json"])
    if (
        not preflight["passed"]
        or preflight["neutral_max_abs"] > 1e-5
        or preflight["logit_gradient_norm"] <= 0
    ):
        raise ValueError("decoder neutral/budget/gradient test failed")
    gradients = [
        {"step": row["step"], "parameters": row["process_gate"]}
        for line in files["steps.jsonl"].splitlines()
        if "process_gate" in (row := json.loads(line))
    ]
    if not gradients or not all(row["parameters"] for row in gradients):
        raise ValueError("gate gradient trace missing")
    with np.load(io.BytesIO(files["gates.npz"]), allow_pickle=False) as values:
        weights = values["weights"].astype(float)
        logits = values["logits"].astype(float)
        global_weights = values["global_weights"].astype(float)
        support = values["support"].astype(bool)
        if (
            weights.shape != (82, 6)
            or logits.shape != weights.shape
            or support.shape != weights.shape
        ):
            raise ValueError("routing axes")
        if not np.isfinite(weights).all() or not np.isfinite(logits).all():
            raise ValueError("nonfinite routing")
        mass = np.abs(global_weights).sum()
        if mass <= 0:
            raise ValueError("empty learned routing budget")
        prob = np.exp(logits - logits.max(1, keepdims=True))
        weighted = prob * global_weights
        expected = weighted / np.abs(weighted).sum(1, keepdims=True) * mass
        np.testing.assert_allclose(weights, expected, rtol=1e-5, atol=1e-7)
        np.testing.assert_allclose(np.abs(weights).sum(1), mass, rtol=1e-5, atol=1e-7)
        shares = np.abs(weights) / mass
        entropy = -(shares * np.log(np.maximum(shares, 1e-30))).sum(1)
        return dict(
            preflight=preflight,
            calibration=training["initialization"]["calibration"],
            matched_draws=common,
            draws=draws,
            global_weights=global_weights.tolist(),
            budget=float(mass),
            budget_max_error=float(np.abs(np.abs(weights).sum(1) - mass).max()),
            weights_mean=weights.mean(0).tolist(),
            weights_std=weights.std(0).tolist(),
            weights_min=weights.min(0).tolist(),
            weights_max=weights.max(0).tolist(),
            support_count=support.sum(0).tolist(),
            supported_share_std=[
                float(shares[support[:, j], j].std()) if support[:, j].any() else None
                for j in range(6)
            ],
            relative_share_mean=shares.mean(0).tolist(),
            relative_share_std=shares.std(0).tolist(),
            dominant_field_counts=np.bincount(shares.argmax(1), minlength=6).tolist(),
            entropy_mean=float(entropy.mean()),
            entropy_std=float(entropy.std()),
            logits_mean=logits.mean(0).tolist(),
            logits_std=logits.std(0).tolist(),
            tune=float(values["score"].mean()),
            neutral=float(values["neutral"].mean()),
            constant=float(values["constant"].mean()),
            mean_logits_constant=float(values["mean_logits_constant"].mean()),
            process_zero=float(values["process_zero"].mean()),
            field_zero=values["field_zero"].mean(0).tolist(),
            field_effect_rms=values["field_effect_rms"].mean(0).tolist(),
            weighted_input_rms=values["weighted_input_rms"].mean(0).tolist(),
            gradients=gradients,
        )


@build(config=BuildConfig)
def checkin(context: StageContext[BuildConfig]) -> None:
    """Verify source, checkpoint selection and exact local TUNE/HOLD targets."""
    with context.input_file("packet").open() as stream:
        files = read_packet(stream)
    receipt = hashes(files["receipt.sha"])
    if set(receipt) != PACKET_FILES - {"receipt.sha"} or any(
        sha(files[k]) != v for k, v in receipt.items()
    ):
        raise ValueError("evidence hash mismatch")
    spec = json.loads(files["spec.json"])["experiment"]
    verify_source(context.input_file("source_snapshot").read_bytes(), spec)
    selected = hashes(files["selection.sha"])
    remote = json.loads(files["remote.json"])
    training = json.loads(files["training.json"])
    values = [row["metrics"]["pearson_delta"] for row in training["history"]]
    best = max(range(len(values)), key=values.__getitem__) + 1
    if (
        selected["model.pt"] != remote["sha256"]
        or not remote["uri"].endswith("/" + remote["sha256"] + ".pt")
        or selected["training.json"] != sha(files["training.json"])
        or training["HOLD_outcome_access"]
        or training["seed"] != 123465
        or training["selection"]["rule"] != RULE
        or training["selected_epoch"] != best
        or training["selection"]["value"] != max(values)
        or training["completed_passes"] != len(values)
        or len(values) > 32
        or (len(values) < 32 and (len(values) < 8 or len(values) - best < 5))
    ):
        raise ValueError("selection record invalid")
    epochs = [json.loads(line) for line in files["epochs.jsonl"].splitlines()]
    if len(epochs) != len(values) or any(
        abs(row["adjusted"] - v) > 1e-12 for row, v in zip(epochs, values, strict=True)
    ):
        raise ValueError("epoch trace differs")
    diag = diagnostics(
        files, json.loads(context.input_file("frozen_reference").read_bytes())
    )
    result = {}
    with np.load(io.BytesIO(files["predictions.npz"]), allow_pickle=False) as pred:
        for split, digest in TARGETS.items():
            raw = context.input_file(split).read_bytes()
            if sha(raw) != digest:
                raise ValueError("target identity mismatch")
            with np.load(io.BytesIO(raw), allow_pickle=False) as target:
                result[split] = _score(pred, target, split)
    if abs(result["tune"] - max(values)) > 1e-7:
        raise ValueError("score differs from selected checkpoint")
    context.evaluate(pearson_delta, tuple(result.items()), epoch=best)
    context.outputs["scores"].write_text(
        json.dumps(
            dict(
                seed=123465,
                selected_epoch=best,
                completed_passes=len(values),
                selection_rule=RULE,
                checkpoint=remote,
                prediction_sha256=sha(files["predictions.npz"]),
                target_sha256=TARGETS,
                frozen_reference="01MAKRYX6EZ14PBB2EGSRE1F77",
                **result,
            ),
            indent=2,
        )
        + "\n"
    )
    context.outputs["diagnostics"].write_text(
        json.dumps(diag, indent=2, allow_nan=False) + "\n"
    )


def publish() -> None:
    """Create a native stage with a declared immutable source snapshot."""
    DATA.mkdir(parents=True, exist_ok=True)
    snapshot = DATA / "source_snapshot.zip"
    if not snapshot.exists():
        with zipfile.ZipFile(
            snapshot, "w", compression=zipfile.ZIP_DEFLATED
        ) as archive:
            for name in (*SOURCES, "trial.json"):
                archive.write(REPAIR / name, name)
    for split, digest in TARGETS.items():
        source = ROOT / ".viper/store/objects" / digest[:2] / digest
        if sha(source.read_bytes()) != digest:
            raise ValueError("target hash")
        dest = DATA / f"{split}.npz"
        if not dest.exists():
            os.link(source, dest)
    relative = DATA.relative_to(ROOT).as_posix()
    declaration = stage(
        checkin,
        stage_id="p7_relative_routing",
        inputs=(
            input("packet", path=f"{relative}/packet.tar", data_role=DataRole.TEST),
            input(
                "source_snapshot",
                path=f"{relative}/source_snapshot.zip",
                data_role=DataRole.TEST,
            ),
            input(
                "frozen_reference",
                path="experiments/p7_gate_ablation/evidence/frozen/diagnostics.json",
                data_role=DataRole.TEST,
            ),
            input("tune", path=f"{relative}/tune.npz", data_role=DataRole.TUNE),
            input("hold", path=f"{relative}/hold.npz", data_role=DataRole.TEST),
        ),
        outputs={
            "scores": output(relative_path="scores.json", data_role=DataRole.TEST),
            "diagnostics": output(
                relative_path="diagnostics.json", data_role=DataRole.TEST
            ),
        },
        computations=(pearson_delta,),
        file_access="declared",
    )
    result = execution.run(plan(stage=declaration, output="scores", framework="numpy", seed=123465))
    api.verify_run(run=result.path)
    (DATA / "native_run.json").write_text(
        json.dumps({"run_id": str(result.run_id), "path": str(result.path)}) + "\n"
    )
    print(result.run_id, result.path, flush=True)
