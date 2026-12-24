"""Verify each gate arm's exact evidence and publish the identical native score."""

import io
import json
import os
from pathlib import Path

import numpy as np
from viper import api, execution
from viper.authoring import input, plan, stage
from viper.outputs import output
from viper.roles import DataRole

from experiments.p7_benchmark.checkin import checkin, hashes, read_packet, sha
from experiments.p7_checkin.score import TARGETS, pearson_delta

ROOT = Path(__file__).resolve().parents[2]
ARMS = ("centered", "frozen")


def diagnostics(data: Path, arm: str) -> dict[str, object]:
    """Check arm identity, exact compact receipt, gate gradients and interventions."""
    with (data / "packet.tar").open("rb") as stream:
        files = read_packet(stream)
    receipt = hashes(files["receipt.sha"])
    if set(receipt) != set(files) - {"receipt.sha"} or any(
        sha(files[key]) != digest for key, digest in receipt.items()
    ):
        raise ValueError("packet identity drift")
    spec = json.loads(files["spec.json"])["experiment"]
    trial = json.loads(
        (ROOT / ".viper/repair/p7_gate_ablation" / arm / "trial.json").read_text()
    )
    if spec != trial or spec["gate_arm"] != arm:
        raise ValueError("arm identity mismatch")
    training = json.loads(files["training.json"])
    epochs = [json.loads(line) for line in files["epochs.jsonl"].splitlines()]
    gradients = [
        {"step": row["step"], "parameters": row["process_gate"]}
        for line in files["steps.jsonl"].splitlines()
        if "process_gate" in (row := json.loads(line))
    ]
    if not gradients or not all(x["parameters"] for x in gradients):
        raise ValueError("gate gradient diagnostics absent")
    with np.load(io.BytesIO(files["gates.npz"]), allow_pickle=False) as gates:
        gate, logits, support = gates["gate"], gates["logits"], gates["support"]
        if (
            gate.shape != (82, 6)
            or logits.shape != gate.shape
            or support.shape != gate.shape
        ):
            raise ValueError("gate diagnostic axes differ")
        expected = (
            2 / (1 + np.exp(-logits)) if arm == "centered" else np.ones_like(gate)
        )
        np.testing.assert_allclose(gate, expected, rtol=2e-6, atol=2e-7)
        if arm == "frozen" and any(
            value["postclip_gradient_norm"] not in (None, 0.0)
            for row in gradients
            for value in row["parameters"].values()
        ):
            raise ValueError("frozen gate receives a gradient")
        return dict(
            arm=arm,
            packet_sha256=sha((data / "packet.tar").read_bytes()),
            gate_mean=gate.mean(0).tolist(),
            gate_std=gate.std(0).tolist(),
            gate_min=gate.min(0).tolist(),
            gate_max=gate.max(0).tolist(),
            logits_mean=logits.mean(0).tolist(),
            logits_std=logits.std(0).tolist(),
            support=support.sum(0).tolist(),
            gain=gates["gain"].tolist(),
            tune_score=float(gates["score"].mean()),
            tune_process_zero=float(gates["process_zero"].mean()),
            tune_gate_one=float(gates["one"].mean()),
            tune_gate_mean=float(gates["constant"].mean()),
            tune_field_zero=gates["zero"].mean(0).tolist(),
            tune_field_fixed=gates["fixed"].mean(0).tolist(),
            field_effect_rms=gates["field_effect_rms"].mean(0).tolist(),
            field_input_rms=gates["field_input_rms"].mean(0).tolist(),
            calibration=training["initialization"]["calibration"],
            selected_epoch=training["selected_epoch"],
            completed_passes=training["completed_passes"],
            draws=[row["draws"] for row in epochs],
            gradients=gradients,
        )


def publish(arm: str, data: Path) -> None:
    """Run the existing verified scoring stage under one unique arm identity."""
    if arm not in ARMS:
        raise ValueError(arm)
    diag = diagnostics(data, arm)
    (data / "diagnostics.json").write_text(
        json.dumps(diag, indent=2, allow_nan=False) + "\n"
    )
    for split, digest in TARGETS.items():
        source = ROOT / ".viper/store/objects" / digest[:2] / digest
        if sha(source.read_bytes()) != digest:
            raise ValueError("target identity drift")
        dest = data / f"{split}.npz"
        if not dest.exists():
            os.link(source, dest)
    relative = data.relative_to(ROOT).as_posix()
    declaration = stage(
        checkin,
        stage_id=f"p7_gate_{arm}",
        inputs=(
            input("packet", path=f"{relative}/packet.tar", data_role=DataRole.TEST),
            input("tune", path=f"{relative}/tune.npz", data_role=DataRole.TUNE),
            input("hold", path=f"{relative}/hold.npz", data_role=DataRole.TEST),
        ),
        outputs={
            "scores": output(relative_path="scores.json", data_role=DataRole.TEST)
        },
        computations=(pearson_delta,),
        file_access="declared",
    )
    result = execution.run(plan(stage=declaration, framework="numpy", seed=123465))
    api.verify_run(run=result.path)
    (data / "native_run.json").write_text(
        json.dumps({"run_id": str(result.run_id), "path": str(result.path)}) + "\n"
    )
    print(arm, result.run_id, result.path, flush=True)
