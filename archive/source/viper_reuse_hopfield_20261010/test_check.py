"""Check checkpoint-only prediction and biological-axis regression comparisons."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from archive.source.viper_reuse_hopfield_20261010 import run_check as checker
from archive.source.viper_reuse_hopfield_20261010.prediction_stage import (
    predict_checkpoint,
)
from archive.source.viper_reuse_hopfield_20261010.run_check import (
    prediction_comparison,
    require_exact_parity,
)
from rico.domain.hopfield.model import HopfieldEncoder


@pytest.mark.parametrize("device_name", ("cpu", "mps", "cuda"))
def test_checkpoint_prediction_matches_saved_policy(
    tmp_path: Path, device_name: str
) -> None:
    """Observe both splits through explicit top-k attention with frozen weights."""
    torch.manual_seed(7)
    if device_name == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS hardware unavailable")
    if device_name == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA hardware unavailable")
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


@pytest.mark.parametrize("difference", ("one_bit", "signed_zero", "dtype"))
def test_prediction_comparison_rejects_any_bit_or_dtype_change(
    tmp_path: Path, difference: str
) -> None:
    """Reject changes that numeric equality or tolerance comparisons could conceal."""
    reference = tmp_path / "reference.npz"
    candidate = tmp_path / "candidate.npz"
    prediction = np.asarray([[0.0, 2.0, 4.0]], dtype=np.float32)
    changed = prediction.copy()
    if difference == "one_bit":
        changed[0, 1] = np.nextafter(changed[0, 1], np.float32(np.inf))
    elif difference == "signed_zero":
        changed[0, 0] = -0.0
    else:
        changed = changed.astype(np.float64)
    axes = {"perts": np.asarray(["gene_a"]), "genes": np.asarray(["a", "b", "c"])}
    np.savez(
        reference,
        prediction=prediction,
        target=prediction,
        perts=axes["perts"],
        genes=axes["genes"],
    )
    np.savez(candidate, prediction=changed, perts=axes["perts"], genes=axes["genes"])
    comparison = prediction_comparison(candidate, reference)
    assert not comparison["prediction_arrays_exact"]
    with pytest.raises(ValueError, match="Exact certification"):
        require_exact_parity({"certification_parity": False, "reuse_bytes_exact": True})


@pytest.mark.parametrize(
    "report",
    (
        {},
        {"certification_parity": False, "reuse_bytes_exact": True},
        {"certification_parity": True, "reuse_bytes_exact": False},
    ),
)
def test_parity_gate_fails_closed(report: dict[str, bool]) -> None:
    """Raise on absent or false parity results; reserve successful exits for passes."""
    with pytest.raises(ValueError, match="saved outputs retained"):
        require_exact_parity(report)


def test_parity_gate_accepts_exact_results() -> None:
    """Allow continuation only after both certification and repeat-byte checks pass."""
    require_exact_parity({"certification_parity": True, "reuse_bytes_exact": True})


@pytest.mark.parametrize(
    ("changed", "certificate_changed"),
    (
        (False, False),
        (True, False),
        (False, True),
    ),
)
def test_saved_recheck_never_repeats_measurement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    changed: bool,
    certificate_changed: bool,
) -> None:
    """Retain a new pass/fail report while leaving original outputs and timing intact."""
    monkeypatch.setattr(checker, "ROOT", tmp_path)
    monkeypatch.setattr(checker, "DIRECTORY", tmp_path)
    monkeypatch.setattr(checker, "SEEDS", (123457,))
    monkeypatch.setattr(
        checker, "read_source", lambda _: SimpleNamespace(commit="checker")
    )

    def forbidden_forward(*args: object, **kwargs: object) -> None:
        raise AssertionError("Saved-output comparison must not execute a model")

    monkeypatch.setattr(checker.execution, "run", forbidden_forward)
    monkeypatch.setattr(checker, "pearson_delta_torch", lambda *args, **kwargs: 1.0)
    predictions = (
        tmp_path / "runs/artifacts/predict_certified_hopfield/predictions/predictions"
    )
    predictions.mkdir(parents=True)
    prediction = np.asarray([[1.0, 2.0, 4.0]], dtype=np.float32)
    actual = prediction.copy()
    if changed:
        actual[0, 0] = np.nextafter(actual[0, 0], np.float32(np.inf))
    axes = {"perts": np.asarray(["gene_a"]), "genes": np.asarray(["a", "b", "c"])}
    model: dict[str, object] = {}
    for split in ("tune", "hold"):
        reference = tmp_path / f"{split}.npz"
        np.savez(
            reference,
            prediction=prediction,
            target=prediction,
            perts=axes["perts"],
            genes=axes["genes"],
        )
        np.savez(
            predictions / f"seed_123457_{split}.npz",
            prediction=actual,
            perts=axes["perts"],
            genes=axes["genes"],
        )
        model[split + "_predictions"] = {"path": reference.name}
        model[f"canonical_{split.upper()}_PD"] = (
            float(np.nextafter(1.0, np.inf)) if certificate_changed else 1.0
        )
    monkeypatch.setattr(checker, "certified_inputs", lambda _: ({}, {"seeds": [model]}))
    diagnostic = tmp_path / "diagnostics"
    diagnostic.mkdir()
    original = diagnostic / "candidate_cuda.json"
    original.write_text(
        json.dumps({"runs": [{"run": "runs/record.yaml", "wall_seconds": 7.0}]})
    )
    before = original.read_bytes()
    if changed or certificate_changed:
        with pytest.raises(ValueError, match="Exact certification"):
            checker.recheck_saved("candidate", "cuda")
    else:
        checker.recheck_saved("candidate", "cuda")
    assert original.read_bytes() == before
    report = json.loads(
        (diagnostic / "candidate_cuda_certified_scores_parity.json").read_bytes()
    )
    assert report["runs"][0]["wall_seconds"] == 7.0
    assert report["runs"][0]["certification_parity"] == (
        not changed and not certificate_changed
    )


@pytest.mark.parametrize("failed_score", (False, True))
def test_certification_scoring_restores_threads_on_success_and_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failed_score: bool
) -> None:
    """Match the original one-thread metric and restore the caller's thread count."""
    prediction = np.asarray([[1.0, 2.0, 4.0]], dtype=np.float32)
    reference = tmp_path / "reference.npz"
    candidate = tmp_path / "candidate.npz"
    perts, genes = np.asarray(["gene_a"]), np.asarray(["a", "b", "c"])
    np.savez(
        reference, prediction=prediction, target=prediction, perts=perts, genes=genes
    )
    np.savez(candidate, prediction=prediction, perts=perts, genes=genes)

    def observe_score(
        prediction: np.ndarray, target: np.ndarray, *, device: str
    ) -> float:
        assert torch.get_num_threads() == 1
        assert device == "cpu"
        if failed_score:
            raise ValueError("Scoring interrupted")
        return 1.0

    monkeypatch.setattr(checker, "pearson_delta_torch", observe_score)
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        if failed_score:
            with pytest.raises(ValueError, match="Scoring interrupted"):
                prediction_comparison(candidate, reference)
        else:
            assert prediction_comparison(candidate, reference)["score_exact"]
        assert torch.get_num_threads() == 2
    finally:
        torch.set_num_threads(previous_threads)
