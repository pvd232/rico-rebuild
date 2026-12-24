"""Score frozen P7 predictions on a separate authorized CPU HOLD scorer."""

from __future__ import annotations

import argparse
from pathlib import Path

from viper import execution
from viper.artifacts import artifact
from viper.authoring import plan, stage
from viper.metrics import FloatComparator, MetricDependency, measure
from viper.outputs import output
from viper.roles import DataRole

from rico.plans.model_inputs import read_references
from rico.stages.mil.hold_scoring import hold_pearson, score_hold_predictions


def score(root: Path, selection: Path, model_inputs: Path) -> Path:
    """The scorer resolves the compact prediction, never the model checkpoint."""
    selected = read_references(root / selection)
    bank = read_references(root / model_inputs)
    if any(selected[k] != bank[k] for k in ("response_data", "manifest")):
        raise ValueError("Selected model and scorer bank differ")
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
        stage_id="score_p7_hold",
        inputs={
            "predictions": artifact(selected["hold_predictions"], root=root),
            "truth": artifact(bank["benchmark_truth"], root=root),
            "split": artifact(bank["benchmark_split"], root=root),
        },
        outputs={
            "score": output(relative_path="score.json", data_role=DataRole.BENCHMARK)
        },
        computations=(computation,),
        file_access="declared",
        reuse="never",
    )
    return execution.run(
        plan(stage=declaration, output="score", framework="torch"), root=root
    ).path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--model-inputs", type=Path, required=True)
    args = parser.parse_args()
    print(score(args.root.resolve(), args.selection, args.model_inputs), flush=True)


if __name__ == "__main__":
    main()
