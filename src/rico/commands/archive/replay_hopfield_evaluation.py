"""Replay a RICO Hopfield evaluation report from retained prediction bytes.

This command calls `rico.stages.hopfield.evaluate_hopfield` with a selected
candidate prediction artifact, the canonical global-control scoring truth, and
the response-target metadata used to validate perturbation and gene ordering.

Top-level functions:
    `replay_hopfield_evaluation` builds the StageContext and runs the evaluator.
    `_parser` declares the command-line interface.
    `main` parses arguments and prints the replay report path and score.

Example:
    python -m rico.commands.replay_hopfield_evaluation \
      --root . \
      --run experiments/k562_cluster64_hopfield_v10_ctrl19_k064_whitened/runs/cluster64_reported_sota_lockdown/01M31AZJBJF3H3NSZYAM3DNJQ5
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Literal, cast

from viper.stages import StageContext

from rico.domain.hopfield.types import HopfieldEvaluationConfig
from rico.paths import CanonicalWorkspacePaths as Paths
from rico.stages.hopfield import evaluate_hopfield

DEFAULT_PREDICTION_ARTIFACT = Path(
    "archive/exports/evaluate_hopfield/predictions/hopfield/evaluation/"
    "candidate_hold_predictions.npz"
)
DEFAULT_REPLAY_OUTPUT = Path("replay/evaluate_hopfield")
EvaluatorName = Literal[
    "auto",
    "src/rico/eval/metrics.py::pearson_delta",
    "src/rico/eval/metrics.py::pearson_delta_torch",
    "src/mantra/eval/eval.py::pearson_delta",
]
EVALUATOR_CHOICES: tuple[EvaluatorName, ...] = (
    "auto",
    "src/rico/eval/metrics.py::pearson_delta",
    "src/rico/eval/metrics.py::pearson_delta_torch",
    "src/mantra/eval/eval.py::pearson_delta",
)


def replay_hopfield_evaluation(
    *,
    root: Path,
    run: Path,
    prediction_artifact: Path = DEFAULT_PREDICTION_ARTIFACT,
    output: Path = DEFAULT_REPLAY_OUTPUT,
    evaluator: EvaluatorName = "auto",
) -> dict[str, Any]:
    """Run the canonical Hopfield evaluator against one retained prediction file."""
    root = root.resolve()
    run_dir = run if run.is_absolute() else root / run
    prediction_path = (
        prediction_artifact
        if prediction_artifact.is_absolute()
        else run_dir / prediction_artifact
    )
    output_dir = output if output.is_absolute() else run_dir / output
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "pearson_delta.json"
    predictions_path = output_dir / "candidate_hold_predictions.npz"

    context = StageContext(
        run_id=run_dir.name,
        attempt_id=1,
        stage_id="evaluate_hopfield_replay",
        config=HopfieldEvaluationConfig(evaluator=evaluator),
        inputs={
            "candidate_predictions": prediction_path,
            "scoring_truth": root / Paths.GLOBAL_CONTROL_SCORING_TRUTH,
            "response_targets_metadata": root / Paths.RESPONSE_TARGET_BUNDLE_JSON,
        },
        outputs={
            "predictions": predictions_path,
            "evaluation_report": report_path,
        },
        metrics={},
        numpy_generators={},
    )
    evaluate_hopfield(context)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    return {
        "evaluation_report": str(report_path.relative_to(root)),
        "predictions": str(predictions_path.relative_to(root)),
        "pearson_delta": report["candidate"]["pearson_delta"],
        "scoring_function": report["scoring_function"],
        "scoring_device": report["scoring_device"],
        "prediction_file_sha256": report["candidate"]["prediction_file_sha256"],
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Replay a retained Hopfield prediction artifact through RICO evaluation."
    )
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--run",
        type=Path,
        required=True,
        help="Run directory containing the retained prediction artifact.",
    )
    parser.add_argument(
        "--prediction-artifact",
        type=Path,
        default=DEFAULT_PREDICTION_ARTIFACT,
        help="Prediction artifact path relative to --run, or an absolute path.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_REPLAY_OUTPUT,
        help="Replay output directory relative to --run, or an absolute path.",
    )
    parser.add_argument(
        "--evaluator",
        default="auto",
        choices=EVALUATOR_CHOICES,
    )
    return parser


def main() -> None:
    args = _parser().parse_args()
    result = replay_hopfield_evaluation(
        root=args.root,
        run=args.run,
        prediction_artifact=args.prediction_artifact,
        output=args.output,
        evaluator=cast(EvaluatorName, args.evaluator),
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
