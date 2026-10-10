"""Check checkpoint-only prediction and biological-axis regression comparisons."""

from pathlib import Path

import numpy as np
import pytest
import torch

from experiments.viper_reuse_hopfield_20261010.prediction_stage import (
    predict_checkpoint,
)
from experiments.viper_reuse_hopfield_20261010.run_check import prediction_comparison
from rico.domain.hopfield.model import HopfieldEncoder


@pytest.mark.parametrize("device_name", ("cpu", "mps"))
def test_checkpoint_prediction_matches_saved_policy(
    tmp_path: Path, device_name: str
) -> None:
    """Observe both splits through explicit top-k attention without fitting weights."""
    torch.manual_seed(7)
    if device_name == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS hardware unavailable")
    device = torch.device(device_name)
    model = HopfieldEncoder(192, 16, 8).eval()
    checkpoint = tmp_path / "model.pt"
    torch.save(
        {
            "hidden_dim": 16,
            "latent_dim": 8,
            "state_dict": model.state_dict(),
            "policy": {"topk": 2, "regime": "fixed_070"},
        },
        checkpoint,
    )
    donor_keys = torch.randn(5, 64)
    donor_response = torch.randn(5, 4)
    queries = {
        "family_tune": torch.randn(3, 64),
        "family_hold": torch.randn(2, 64),
        "shift_tune": torch.randn(3, 4),
        "shift_hold": torch.randn(2, 4),
    }
    predictions = predict_checkpoint(
        checkpoint,
        {
            "values": donor_response,
            "unused_statistics": torch.ones(1, dtype=torch.float64),
        },
        queries,
        donor_keys,
        device,
    )
    with torch.no_grad():
        zero = torch.zeros_like(donor_keys)
        donors = model(torch.cat((zero, donor_keys, zero), dim=1))
        for split in ("tune", "hold"):
            family = queries["family_" + split]
            query = model(
                torch.cat(
                    (torch.zeros_like(family), torch.zeros_like(family), family), dim=1
                )
            )
            selected = torch.topk(query @ donors.T, 2, dim=1)
            weights = torch.softmax(selected.values / 0.07, dim=1)
            expected = (weights.unsqueeze(2) * donor_response[selected.indices]).sum(1)
            expected += queries["shift_" + split]
            np.testing.assert_allclose(
                predictions[split], expected.numpy(), rtol=1e-5, atol=1e-5
            )


def test_prediction_comparison_observes_arrays_and_axes(tmp_path: Path) -> None:
    """Require exact axes and distinguish near numeric agreement from exact reuse."""
    reference = tmp_path / "reference.npz"
    candidate = tmp_path / "candidate.npz"
    prediction = np.asarray([[1.0, 2.0, 4.0], [4.0, 1.0, 2.0]], dtype=np.float32)
    perts = np.asarray(["gene_a", "gene_b"])
    genes = np.asarray(["response_a", "response_b", "response_c"])
    np.savez(
        reference, prediction=prediction, target=prediction, perts=perts, genes=genes
    )
    np.savez(candidate, prediction=prediction, perts=perts, genes=genes)
    comparison = prediction_comparison(candidate, reference)
    assert comparison["prediction_arrays_exact"]
    assert comparison["score_difference"] == 0.0
    np.savez(candidate, prediction=prediction + 1e-5, perts=perts, genes=genes)
    comparison = prediction_comparison(candidate, reference)
    assert not comparison["prediction_arrays_exact"]
    assert comparison["prediction_allclose"]
    assert comparison["score_within_tolerance"]
    np.savez(candidate, prediction=prediction, perts=perts[::-1], genes=genes)
    with pytest.raises(AssertionError):
        prediction_comparison(candidate, reference)


def test_prediction_comparison_rejects_nonfinite_predictions(tmp_path: Path) -> None:
    """Reject an invalid output even when array shapes and named axes match."""
    reference = tmp_path / "reference.npz"
    candidate = tmp_path / "candidate.npz"
    prediction = np.asarray([[1.0, 2.0, 4.0]], dtype=np.float32)
    axes = {"perts": np.asarray(["gene_a"]), "genes": np.asarray(["a", "b", "c"])}
    np.savez(
        reference,
        prediction=prediction,
        target=prediction,
        perts=axes["perts"],
        genes=axes["genes"],
    )
    np.savez(
        candidate,
        prediction=prediction * np.nan,
        perts=axes["perts"],
        genes=axes["genes"],
    )
    with pytest.raises(ValueError, match="finiteness"):
        prediction_comparison(candidate, reference)
