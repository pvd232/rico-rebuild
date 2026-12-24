import json
from pathlib import Path
from typing import Any

import numpy as np

from rico.domain.mil.fit_folds import fold_partition
from rico.experiments.region_alignment import SEEDS
from rico.experiments.region_alignment_summary import summarize


def test_paired_aggregate_requires_all_seeds_and_preserved_region():
    axis = json.loads(
        Path("experiments/graph_diagnostics/fit_fold_axis.json").read_text()
    )
    results: dict[str, Any] = {}
    for fold in range(3):
        perts = fold_partition(axis, fold)["hold"][:-354]
        for seed in SEEDS:
            for arm in ("control", "aligned"):
                on = 0.60 if arm == "control" else 0.61
                results[f"fold{fold}_{seed}_{arm}"] = dict(
                    perts=perts,
                    inner_pearson=0.60,
                    epoch=8,
                    run_id=f"{fold}_{seed}_{arm}",
                    measurements=dict(
                        on=dict(pearson=[on] * len(perts)),
                        off=dict(pearson=[0.59] * len(perts)),
                    ),
                )
    result = summarize(dict(axis=axis, results=results))
    assert result["advance"]
    np.testing.assert_allclose(result["paired_delta"], 0.01)
    for fold in range(3):
        r = results[f"fold{fold}_{SEEDS[0]}_aligned"]
        r["measurements"]["on"]["pearson"] = [0.59] * len(r["perts"])
    assert not summarize(dict(axis=axis, results=results))["advance"]
