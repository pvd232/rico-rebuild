"""Verify a compact selected P7 control packet and score it locally."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from viper import api, execution
from viper.authoring import input, plan, stage
from viper.metrics import FloatComparator, MetricDependency, measure
from viper.outputs import output
from viper.roles import DataRole
from viper.storage import workflow

from rico.domain.mil.serialization import file_sha256
from rico.metrics.pearson import pearson_delta_torch
from rico.stages.mil.hold_scoring import hold_pearson, score_hold_predictions

TRUTH_SHA = {
    "hold.npz": "574cda0b0d8f38dd2d47135819a3623ab3239ce3457e309b104e5937ab530ff8",
    "split.npz": "4050f9ca4f295682304f74809dd15c21bc1d134d730023ccf4f36d4aba7d2a35",
    "tune.npz": "f30203e556c7fef4f01e24d6635870518f25777e0488d6b72e9d286c7d1b125d",
}
MEMBERS = {
    "tune_predictions.npz",
    "training.json",
    "tune_diagnostics.json",
    "hold_predictions.npz",
    "selected.json",
    "resolved.yaml",
    "attempt.yaml",
    "train-stage.json",
    "replay-stage.json",
    "selected-model.sha",
}


def verify_packet(packet: Path, refs: Path) -> dict:
    """Check all compact member identities; check canonical TUNE target before HOLD."""
    hashes = dict(
        reversed(line.split(maxsplit=1))
        for line in (packet / "receipt.sha").read_text().splitlines()
    )
    if set(hashes) != MEMBERS or any(
        file_sha256(packet / n) != h for n, h in hashes.items()
    ):
        raise ValueError("Compact packet member identity differs")
    if any(file_sha256(refs / n) != h for n, h in TRUTH_SHA.items()):
        raise ValueError("Scoring references differ from pinned bank")
    training = json.loads((packet / "training.json").read_text())
    diag = json.loads((packet / "tune_diagnostics.json").read_text())
    selected_sha = (packet / "selected-model.sha").read_text().split()[0]
    if (
        diag["checkpoint_sha256"] != selected_sha
        or diag["selected_epoch"] != training["selected_epoch"]
        or training["HOLD_outcome_access"]
        or diag["HOLD_outcome_access"]
    ):
        raise ValueError("Checkpoint or selection evidence differs")
    if not training["architecture"]["program_enabled"]:
        if np.count_nonzero(diag["effective_weights"]) or not np.array_equal(
            diag["tune_raw"], diag["tune_all_process_zero"]
        ):
            raise ValueError("Locked-zero control changed its selected prediction")
    with (
        np.load(packet / "tune_predictions.npz", allow_pickle=False) as pred,
        np.load(refs / "tune.npz", allow_pickle=False) as truth,
    ):
        np.testing.assert_array_equal(
            pred["perts"].astype(str), truth["perts"].astype(str)
        )
        np.testing.assert_array_equal(pred["target"], truth["historical"])
        tune = pearson_delta_torch(
            pred["prediction"], truth["historical"], device="cpu"
        )
    np.testing.assert_allclose(tune, diag["selection_tune"], atol=2e-6, rtol=0)
    return {
        "checkpoint_sha256": selected_sha,
        "tune": tune,
        "selected_epoch": training["selected_epoch"],
        "completed_passes": training["completed_passes"],
        "architecture": training["architecture"],
        "seed": training["seed"],
    }


def score(root: Path, packet: Path, refs: Path, label: str) -> dict:
    """Use the existing score stage and metric under local-only storage."""
    result = verify_packet(root / packet, root / refs)
    computation = measure(
        hold_pearson,
        dependencies=(
            MetricDependency(
                source="input", name="predictions", data_role=DataRole.TEST
            ),
            MetricDependency(
                source="input", name="truth", data_role=DataRole.BENCHMARK
            ),
            MetricDependency(
                source="input", name="split", data_role=DataRole.BENCHMARK
            ),
        ),
        comparator=FloatComparator(mode="exact"),
    )
    declaration = stage(
        score_hold_predictions,
        stage_id=f"score_p7_control_{label}",
        inputs={
            "predictions": input(
                "predictions",
                path=(packet / "hold_predictions.npz").as_posix(),
                data_role=DataRole.TEST,
            ),
            "truth": input(
                "truth",
                path=(refs / "hold.npz").as_posix(),
                data_role=DataRole.BENCHMARK,
            ),
            "split": input(
                "split",
                path=(refs / "split.npz").as_posix(),
                data_role=DataRole.BENCHMARK,
            ),
        },
        outputs={
            "score": output(relative_path="score.json", data_role=DataRole.BENCHMARK)
        },
        computations=(computation,),
        file_access="declared",
        reuse="never",
    )
    with workflow(root, destination="local"):
        run = execution.run(
            plan(
                stage=declaration,
                output="score",
                framework="torch",
                seed=result["seed"],
            ),
            root=root,
        )
        verified = api.verify_run(run=run.path)
        if run.status != "succeeded" or verified.status != "ok":
            raise RuntimeError("Native score did not verify")
        result.update(
            json.loads(run.outputs["score"].read_bytes()),
            native_hold_score_run=verified.run_id,
            native_hold_score_path=str(run.path.relative_to(root)),
            native_hold_verification=str(verified),
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--refs", type=Path, required=True)
    parser.add_argument(
        "--label",
        required=True,
        choices=(
            "prepared_family_locked_zero",
            "prepared_family_enabled",
            "learned_g_locked_zero",
            "learned_g_enabled",
            "go_identity_baseline",
            "go_identity_shared",
        ),
    )
    args = parser.parse_args()
    print(
        json.dumps(
            score(args.root.resolve(), args.packet, args.refs, args.label), indent=2
        )
    )


if __name__ == "__main__":
    main()
