"""Check that VIPER reproduces six historical Hopfield validation scores."""

from __future__ import annotations

import json
from math import isclose

from viper import execution
from viper.authoring import input, plan, stage
from viper.outputs import output
from viper.roles import DataRole

from rico.metrics.pearson_delta import pearson_delta
from rico.stages.replay_pearson import replay_pearson

# Paths match the two historical archives. Seeds are paired across arms.
ARMS = {"global": "hop/Global", "matched": "sensitivity/R1_100/fixed"}
SEEDS = (123457, 123458, 123459)
EXPECTED = {
    "global_123457": 0.6510744912076977,
    "global_123458": 0.6521726803490295,
    "global_123459": 0.6491426966554454,
    "matched_123457": 0.6526031242793408,
    "matched_123458": 0.6519218420157044,
    "matched_123459": 0.6549224518592326,
}


def main() -> None:
    """Compare each control method and seed with its original CPU score.

    Declare only TUNE prediction files. Checking each seed separately catches
    opposing errors that would cancel in the mean. Raise ValueError
    if the set of runs differs or any absolute error exceeds 1e-12.
    """
    inputs = tuple(
        input(
            f"{arm}_{seed}",
            path=f"inputs/tune/{folder}/{seed}/tune_predictions.npz",
            data_role=DataRole.TUNE,
        )
        for arm, folder in ARMS.items()
        for seed in SEEDS
    )
    task = stage(
        replay_pearson,
        stage_id="replay_pearson",
        inputs=inputs,
        outputs={
            "scores": output(relative_path="scores.json", data_role=DataRole.TUNE)
        },
        computations=(pearson_delta,),
        file_access="declared",
    )
    run = execution.run(plan(stage=task, compute="cpu"))
    print(run.status, run.path)
    scores = json.loads(run.output.read_text())
    if scores.keys() != EXPECTED.keys():
        raise ValueError("Unexpected set of arm and seed pairs")
    for name, expected in EXPECTED.items():
        value = scores[name]
        print(name, value)
        if not isclose(value, expected, rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"{name} scored {value}, expected {expected}")


if __name__ == "__main__":
    main()
