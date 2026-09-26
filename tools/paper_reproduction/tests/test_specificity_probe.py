"""Small counterexamples for the frozen FIT-versus-validation diagnostic."""

import torch

from tools.paper_reproduction.sprints.specificity_probe import (
    input_view,
    reference_delta,
    residual_metrics,
)


def test_prediction_view_excludes_response_labels() -> None:
    """Input construction removes both individual responses and aggregated truth."""
    source = {
        key: torch.zeros(1)
        for key in (
            "group_node",
            "group_control",
            "controls",
            "group_count",
            "group_truth",
            "x",
        )
    }
    assert set(input_view(source)) == {
        "group_node",
        "group_control",
        "controls",
        "group_count",
    }


def test_fit_reference_is_cell_weighted_and_excludes_controls() -> None:
    """The control row cannot contaminate the treated-cell-average response."""
    source = {
        "group_node": torch.tensor([0, 1, 2]),
        "group_control": torch.tensor([0, 0, 0]),
        "controls": torch.tensor([[1.0, 1.0]]),
        "group_count": torch.tensor([1, 3, 100]),
        "group_truth": torch.tensor([[2.0, 3.0], [4.0, 5.0], [100.0, 100.0]]),
    }
    torch.testing.assert_close(
        reference_delta(source, 2), torch.tensor([2.5, 3.5], dtype=torch.float64)
    )


def test_null_and_perfect_predictions_bound_residual_error() -> None:
    """Mean-null prediction yields zero error improvement, exact truth yields one."""
    truth = torch.tensor([[1.0, 2.0, 3.0], [3.0, 1.0, 2.0]])
    reference = torch.ones_like(truth)
    assert (
        residual_metrics(reference, truth, reference)[
            "residual_SSE_improvement_over_FIT_mean"
        ]
        == 0
    )
    assert (
        residual_metrics(truth, truth, reference)[
            "residual_SSE_improvement_over_FIT_mean"
        ]
        == 1
    )
