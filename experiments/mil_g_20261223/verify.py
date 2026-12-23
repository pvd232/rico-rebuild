"""Verify a fresh locked G training run and an independent native CLI replay."""

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch
from viper import api, artifact, execution
from viper.authoring import experiment, input, plan, replicate, stage, variant
from viper.config import DiagnosticConfig
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, diagnostic

from rico.metrics.pearson import pearson_delta_torch

HERE = Path("experiments/mil_g_20261223")
DATA = Path("inputs/g_verify")


def digest(data: bytes) -> str:
    """Return the byte identity of a retained release input."""
    return hashlib.sha256(data).hexdigest()


@diagnostic(config=DiagnosticConfig)
def verify(context: StageContext[DiagnosticConfig]) -> None:
    """Check both split axes and every prediction against the TUNE-locked reference."""
    torch.set_num_threads(1)
    lock = json.loads(context.input_file("lock").read_bytes())
    baseline = context.input_file("reference").read_bytes()
    if lock["tune_choice"] != "G" or lock["epoch"] != 16:
        raise ValueError("Expected the epoch-16 G selection")
    expected = lock["files"]["G123464"]
    trace = context.input_file("trace").read_bytes()
    if digest(trace) != lock["tune_sha256"]:
        raise ValueError("The original training digest record changed")
    files = json.loads(trace)["runs"]["G123464"]["files"]
    reproduced = {
        n: h
        for h, n in map(
            str.split, context.input_file("repeat").read_bytes().decode().splitlines()
        )
    }
    for name in (
        "model.pt",
        "predictions.npz",
        "initial.pt",
        "teacher.pt",
        "epochs.jsonl",
        "tune_predictions.npz",
        *(f"epoch{i}.npz" for i in range(1, 17)),
    ):
        if reproduced[name] != files[name]:
            raise ValueError(f"Independent training differs: {name}")
    if (
        reproduced["model.pt"] != expected["model.pt"]
        or digest(baseline) != expected["predictions.npz"]
    ):
        raise ValueError(
            "Checkpoint or original predictions differ from the selection lock"
        )
    result: dict[str, object] = dict(
        retrained_checkpoint=reproduced["model.pt"],
        retrained_predictions=reproduced["predictions.npz"],
    )
    compare_updates(context, files, reproduced)
    result.update(
        exact_steps=224, exact_epochs=16, excluded_telemetry=["seconds", "peak_gib"]
    )
    result.update(
        compare_predictions(
            context, baseline, expected["model.pt"], json.loads(trace)["truth_sha256"]
        )
    )
    context.outputs["report"].write_text(json.dumps(result, allow_nan=False))


def compare_updates(
    context: StageContext[DiagnosticConfig],
    files: dict[str, str],
    reproduced: dict[str, str],
) -> None:
    """Require identical scientific records while allowing hardware timings to vary."""
    epochs = context.input_file("epochs").read_bytes()
    if digest(epochs) != files["epochs.jsonl"] or len(epochs.splitlines()) != 16:
        raise ValueError("Expected 16 matching epochs")
    original_steps = context.input_file("original_steps").read_bytes()
    repeat_steps = context.input_file("steps").read_bytes()
    if (
        digest(original_steps) != files["steps.jsonl"]
        or digest(repeat_steps) != reproduced["steps.jsonl"]
    ):
        raise ValueError("Unexpected step log identity")
    # Elapsed seconds and allocated memory are hardware telemetry, not model state.
    for left, right in zip(
        original_steps.splitlines(), repeat_steps.splitlines(), strict=True
    ):
        a, b = json.loads(left), json.loads(right)
        for field in ("seconds", "peak_gib"):
            a.pop(field, None)
            b.pop(field, None)
        if a != b:
            raise ValueError(f"Training update differs at step {a['step']}")
    if len(original_steps.splitlines()) != 224:
        raise ValueError("Expected 224 matching student updates")


def compare_predictions(
    context: StageContext[DiagnosticConfig],
    baseline: bytes,
    checkpoint: str,
    tune_sha: str,
) -> dict[str, object]:
    """Score only exact CLI replays on the locked gene and perturbation axes."""
    result: dict[str, object] = {}
    genes: np.ndarray | None = None
    for split, n in (("tune", 82), ("hold", 272)):
        raw = context.input_file(split).read_bytes()
        truth = context.input_file(split + "_truth").read_bytes()
        expected_truth = (
            tune_sha
            if split == "tune"
            else "574cda0b0d8f38dd2d47135819a3623ab3239ce3457e309b104e5937ab530ff8"
        )
        if digest(truth) != expected_truth:
            raise ValueError(f"Unexpected {split} reference")
        with (
            np.load(io.BytesIO(raw)) as actual,
            np.load(io.BytesIO(truth)) as ref,
            np.load(io.BytesIO(baseline)) as original,
        ):
            if (
                str(actual["split"]) != split
                or str(actual["checkpoint_sha256"]) != checkpoint
            ):
                raise ValueError(
                    "CLI prediction belongs to a different checkpoint or split"
                )
            np.testing.assert_array_equal(actual["perts"], original[split + "_names"])
            np.testing.assert_array_equal(actual["perts"], ref["perts"])
            np.testing.assert_array_equal(actual["prediction"], original[split])
            if split == "tune":
                genes = actual["genes"].copy()
            else:
                np.testing.assert_array_equal(actual["genes"], ref["genes"])
                np.testing.assert_array_equal(actual["genes"], genes)
            if actual["prediction"].shape != (n, 5000):
                raise ValueError("Wrong response axes")
            result[split] = dict(
                exact=True,
                shape=[n, 5000],
                prediction_sha256=digest(raw),
                truth_sha256=digest(truth),
                pearson_delta=pearson_delta_torch(
                    actual["prediction"], ref["historical"], device="cpu"
                ),
            )
    return result


def main() -> None:
    """Seal the independent verification as a VIPER diagnostic, preserving the raw inputs."""
    paths = {
        "lock": "lock.json",
        "trace": "tune.json",
        "reference": "predictions.npz",
        "repeat": "receipt.sha",
        "steps": "steps.jsonl",
        "original_steps": "original_steps.jsonl",
        "epochs": "epochs.jsonl",
        "tune": "native_tune.npz",
        "hold": "native_hold.npz",
        "tune_truth": "tune_truth.npz",
        "hold_truth": "hold_truth.npz",
    }
    job = stage(
        verify,
        stage_id="verify_g",
        inputs=tuple(
            input(
                name,
                path=(DATA / file).as_posix(),
                data_role=DataRole.TEST
                if name in ("hold", "hold_truth", "reference", "repeat")
                else DataRole.TUNE,
            )
            for name, file in paths.items()
        ),
        outputs={
            "report": output(relative_path="verification.json", data_role=DataRole.TEST)
        },
        file_access="declared",
        reuse="never",
    )
    study = experiment(
        experiment_id="mil_g_20261223",
        variants=(variant("release", stages=(job,), estimator=job.outputs["report"]),),
        replicates=(replicate(seed=123464),),
    )
    run = execution.run(plan(experiment=study, framework="numpy"))
    api.verify_run(run=run.path)
    result = json.loads(artifact(run.run_id, "report", stage="verify_g").read_bytes())
    result["run"] = str(run.run_id)
    (HERE / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)
