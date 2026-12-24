import json
from pathlib import Path
from typing import cast

import numpy as np
import torch

from rico.domain.mil.fit_folds import OUTER_COUNTS, fold_partition, validate_fold
from rico.domain.mil.tensors import PreparedDataFields
from rico.stages.mil.published_fit import refit_partition, training_targets


def axis():
    return json.loads(
        Path("experiments/graph_diagnostics/fit_fold_axis.json").read_text()
    )


def test_folds_cover_exact_fit_only_without_self_donors():
    original = axis()
    all_outer = []
    for fold, count in enumerate(OUTER_COUNTS):
        split = fold_partition(original, fold)
        assert validate_fold(split, fold) == count
        outer = split["hold"][:count]
        assert not (set(outer) & set(split["fit"]))
        assert not (set(outer) & set(split["tune"]))
        assert not (
            set(original["hold"] + original["tune"])
            & set(split["fit"] + split["tune"] + outer)
        )
        all_outer.extend(outer)
    assert len(all_outer) == 1703
    assert set(all_outer) == set(original["fit"])


def test_outer_response_mutation_changes_only_sealed_score_target(tmp_path: Path) -> None:
    original = axis()
    # Actual identity order, tiny synthetic gene axis; no external data needed.
    values = torch.arange(1703 * 3, dtype=torch.float32).reshape(1703, 3)
    fields = cast(
        PreparedDataFields,
        dict(
            perturbations=original,
            gene_ids=["a", "b", "c"],
            fit_truth=values.clone(),
            response_deltas=values.clone(),
            fit_loss_targets=values.clone(),
        ),
    )
    outputs = {k: tmp_path / f"{k}.npz" for k in ("tune_truth", "outer_truth")}
    _, perts, order, count = refit_partition(fields, {}, outputs, 0, "cpu")
    nfit = len(perts["fit"])
    training = training_targets(fields, torch.from_numpy(order[:nfit]))
    assert set(perts["fit"]) == {original["fit"][i] for i in order[:nfit]}
    with np.load(outputs["tune_truth"]) as f:
        inner = f["historical"].copy()
    with np.load(outputs["outer_truth"]) as f:
        outer = f["historical"].copy()
    idx = int(order[nfit + 82])
    for k in ("fit_truth", "response_deltas", "fit_loss_targets"):
        fields[k][idx] += 1234
    _, new_perts, new_order, new_count = refit_partition(fields, {}, outputs, 0, "cpu")
    assert perts == new_perts and count == new_count
    np.testing.assert_array_equal(new_order, order)
    for a, b in zip(
        training,
        training_targets(fields, torch.from_numpy(new_order[:nfit])),
        strict=True,
    ):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    with np.load(outputs["tune_truth"]) as f:
        np.testing.assert_array_equal(f["historical"], inner)
    with np.load(outputs["outer_truth"]) as f:
        assert np.all(f["historical"][0] == outer[0] + 1234)
        np.testing.assert_array_equal(f["historical"][1:], outer[1:])
