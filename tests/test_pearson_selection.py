"""Protect precision at the point where a TUNE score changes the model."""

import pytest
import torch

from rico.domain.hopfield.asymmetric.training import select_policy
from rico.metrics.correlation import row_correlation
from rico.metrics.hopfield.measurements import hopfield_selection_pearson
from rico.metrics.pearson import pearson_delta_torch, selection_pearson


def test_float64_resolves_a_float32_policy_tie() -> None:
    """Averaging two FIT profiles cancels opposite errors in the middle gene."""
    target = torch.tensor([[0.0, 1.0, 2.0]])
    values = torch.tensor([[0.0, 1.0001, 2.0], [0.0, 0.9999, 2.0]])
    history = []
    policy, prediction = select_policy(
        torch.tensor([[0.001, 0.0]]),
        values,
        torch.zeros_like(target),
        target,
        epoch=1,
        counts=(1, 2),
        scores=history,
    )
    assert prediction.dtype == torch.float32
    assert row_correlation(values[:1], target) == row_correlation(prediction, target)
    assert policy["topk"] == 2
    assert policy["tune_PD"] > history[0]["tune_PD"]
    expected = pearson_delta_torch(prediction, target, device="cpu")
    assert (
        policy["tune_PD"] == hopfield_selection_pearson(prediction, target) == expected
    )


def test_exact_tie_preserves_first_candidate() -> None:
    """An exact tie retains the first policy in the existing grid order."""
    y = torch.tensor([[0.0, 1.0, 2.0]])
    history = []
    policy, _ = select_policy(
        torch.zeros(1, 1), y, torch.zeros_like(y), y, 1, counts=(1,), scores=history
    )
    assert policy == history[0]


def test_invalid_policy_cannot_win_on_a_subset() -> None:
    """Reject an invalid row even when the other row is a perfect prediction."""
    y = torch.tensor([[0.0, 1.0, 2.0], [0.0, 1.0, 2.0]])
    shift = torch.zeros_like(y)
    shift[1, 0] = torch.nan
    with pytest.raises(ValueError, match="Nonfinite TUNE prediction"):
        select_policy(torch.zeros(2, 1), y[:1], shift, y, 1, counts=(1,))


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA unavailable"
            ),
        ),
    ],
)
def test_selection_matches_saved_score(device: str) -> None:
    """Compare the score used during training with CPU replay, including a constant row."""
    target = torch.tensor([[1.0, 3.0, 2.0], [1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
    prediction = torch.tensor([[1.0, 2.0, 4.0], [0.0, 1.0, 2.0], [2.0, 1.0, 3.0]])
    assert selection_pearson(prediction.to(device), target.to(device)) == pytest.approx(
        pearson_delta_torch(prediction, target), abs=1e-12, rel=0
    )


def test_selection_requires_complete_targets() -> None:
    """A missing TUNE measurement must invalidate checkpoint selection."""
    y = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    target = y.clone()
    target[0, 1] = torch.inf
    with pytest.raises(ValueError, match="Nonfinite"):
        selection_pearson(y, target)
    with pytest.raises(ValueError, match="nonempty"):
        selection_pearson(y[:0], y[:0])
