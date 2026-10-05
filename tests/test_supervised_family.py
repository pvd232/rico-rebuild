"""Check FIT-only ridge fitting against a direct primal solution."""

import pytest
import torch

from rico.priors.supervised_family import fit_grouped


def test_grouped_family_matches_primal_ridge_and_preserves_fit_frame() -> None:
    """Query annotations affect query predictions without changing FIT coordinates."""
    blocks = {
        "annotations": torch.tensor([[0.0, 1.0], [1.0, 3.0], [3.0, 2.0], [5.0, 4.0]]),
        "other": torch.tensor([[1.0], [3.0], [2.0], [8.0]]),
    }
    rows = torch.tensor([2, 0, 1])
    target = torch.tensor([[2.0, 0.0], [-1.0, 1.0], [0.0, 3.0]])
    penalties = {"annotations": 1.0, "other": 0.125}
    result, parts, metadata = fit_grouped(blocks, rows, target, penalties)
    columns = []
    diagonal = []
    for name, block in blocks.items():
        block = block.double()
        deviation = block[rows].std(0, unbiased=False)
        floor = max(1e-6, 0.01 * float(deviation.square().mean().sqrt()))
        columns.append((block - block[rows].mean(0)) / deviation.clamp_min(floor))
        diagonal.extend([100000.0 * penalties[name]] * block.shape[1])
    design = torch.cat(columns, 1)
    design -= design[rows].mean(0)
    support = design[rows]
    beta = torch.linalg.solve(
        support.T @ support + torch.diag(torch.tensor(diagonal, dtype=torch.float64)),
        support.T @ (target.double() - target.double().mean(0)),
    )
    prediction = design @ beta
    expected = (prediction - prediction[rows].mean(0)) / prediction[rows].std(
        0, unbiased=False
    ).clamp_min(1e-6)
    torch.testing.assert_close(result, expected.float())
    torch.testing.assert_close(parts["annotations"] + parts["other"], result)
    changed = {name: value.clone() for name, value in blocks.items()}
    changed["annotations"][3] = torch.tensor([100.0, -100.0])
    alternate, _, alternate_metadata = fit_grouped(changed, rows, target, penalties)
    torch.testing.assert_close(alternate[rows], result[rows], rtol=0, atol=0)
    assert not torch.equal(alternate[3], result[3])
    assert metadata["operator_sha256"] == alternate_metadata["operator_sha256"]


@pytest.mark.parametrize(
    ("rows", "penalties", "message"),
    [
        (torch.tensor([0.5, 1.0]), {"annotations": 1.0}, "integer indices"),
        (torch.tensor([0, 0]), {"annotations": 1.0}, "unique"),
        (torch.tensor([0, 3]), {"annotations": 1.0}, "outside"),
        (torch.tensor([0, 1]), {"annotations": 0.0}, "positive"),
        (torch.tensor([0, 1]), {}, "one ridge penalty"),
    ],
)
def test_grouped_family_rejects_invalid_fit_contract(
    rows: torch.Tensor, penalties: dict[str, float], message: str
) -> None:
    """Reject invalid row identities and penalties before solving the ridge system."""
    with pytest.raises(ValueError, match=message):
        fit_grouped(
            {"annotations": torch.ones(3, 2)}, rows, torch.ones(2, 1), penalties
        )
