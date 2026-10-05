"""Contract tests for metric identity and the data-only production boundary."""

import ast
import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
import torch
from viper.config import MetricConfig
from viper.metrics import MetricContext

from rico.domain.mil.inputs import PreparedResponseData, load_tensor_input
from rico.domain.mil.serialization import save_tensor_file, tensor_tree
from rico.domain.mil.tensors import InputManifest
from rico.loss.mil.objective import ObjectiveInputs
from rico.metrics.mil.measurements import mil_objective
from rico.metrics.pearson import pearson_delta_torch
from rico.metrics.pearson_delta import pearson_delta
from tests.mil_fixtures import dependency_state, prepared_episodes


def test_export_is_byte_stable_and_safe_to_load(tmp_path: Path) -> None:
    payload = {
        "epoch": 8,
        "model": {"weight": torch.arange(12).reshape(3, 4).float()},
        "seed": 123460,
    }
    a, b = tmp_path / "a.pt", tmp_path / "b.pt"
    save_tensor_file(a, payload)
    save_tensor_file(b, dict(reversed(list(payload.items()))))
    assert a.read_bytes() == b.read_bytes()
    torch.testing.assert_close(
        torch.load(a, weights_only=True)["model"]["weight"], payload["model"]["weight"]
    )
    with pytest.raises(TypeError, match="Unsupported"):
        tensor_tree(SimpleNamespace(weight=torch.ones(2)))


def test_tampering_rejected_before_loading(tmp_path: Path) -> None:
    p = tmp_path / "data.pt"
    p.write_bytes(b"original")
    manifest: InputManifest = {
        "schema_version": 2,
        "scope": {},
        "files": {
            "response_data": {
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                "bytes": p.stat().st_size,
            }
        },
    }
    p.write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_tensor_input("response_data", p, manifest, device="cpu")


def test_metric_matches_canonical_torch_for_live_and_artifact_inputs(
    tmp_path: Path,
) -> None:
    # Constant, near-zero and nonfinite rows distinguish the canonical behavior
    # from the removed +epsilon, native-dtype implementation.
    p = np.array(
        [[1, 2, 4], [1, 1, 1], [1e-10, 2e-10, 0], [np.nan, 0, 1]], dtype=np.float32
    )
    y = np.array([[2, 1, 0], [2, 2, 2], [0, 2e-10, 1e-10], [1, 2, 3]], dtype=np.float32)
    expected = pearson_delta_torch(p, y, device="cpu")
    path = tmp_path / "predictions.npz"
    np.savez(path, prediction=p, target=y)
    context = MetricContext(config=MetricConfig(), artifacts={"predictions": path})
    assert pearson_delta(context, predictions=p, targets=y) == expected
    assert pearson_delta(context) == expected
    with pytest.raises(ValueError):
        pearson_delta(context, predictions=p)


def test_active_source_has_no_experiment_backdoor():
    root = Path(__file__).resolve().parents[1] / "src" / "rico"
    paths = [
        p
        for folder in (
            root / "domain" / "mil",
            root / "domain" / "hopfield" / "asymmetric",
            root / "stages" / "mil",
            root / "stages" / "hopfield",
        )
        for p in folder.glob("*.py")
    ] + [root / "metrics" / "pearson_delta.py"]
    for path in paths:
        text = path.read_text()
        tree = ast.parse(text)
        assert (
            "sys.path" not in text
            and "__new__" not in text
            and "unittest.mock" not in text
        )
        assert "weights_only=False" not in text
        for node in ast.walk(tree):
            modules = (
                [node.module or ""]
                if isinstance(node, ast.ImportFrom)
                else [x.name for x in node.names]
                if isinstance(node, ast.Import)
                else []
            )
            assert not any(
                "experiments" in m
                or m.startswith(("tools", "run_full_basis", "full_basis_dependencies"))
                for m in modules
            ), path


def test_training_objective_rejects_precomputed_terms():
    with pytest.raises(TypeError, match="tensor-level"):
        mil_objective(
            MetricContext(config=MetricConfig()),
            cast(
                ObjectiveInputs,
                {
                    "coefficient": 0.1,
                    "gene_correlation": 0.2,
                    "metric_regularization": 0.3,
                    "alignment": 0.4,
                    "reconstruction": 0.5,
                },
            ),
        )


def test_fit_loss_targets_are_not_replaced_by_reference_targets():
    loss = torch.tensor([[0.1, 0.2]], dtype=torch.float32)
    reference = loss.double() + 1e-8
    data = PreparedResponseData(
        response_deltas=loss,
        fit_truth=reference,
        fit_loss_targets=loss,
        identity=torch.zeros(1, 176),
        split_rows={"fit": torch.tensor([0])},
        perturbations={"fit": ["A"]},
        gene_ids=["G1", "G2"],
        episodes=prepared_episodes(),
        templates={},
        mechanism_graph={},
        normalized_responses=loss,
        gene_mse_scale=torch.tensor(1.0),
        interaction_scalar=4.0,
        offsets={"fit": 0},
    )
    state = dependency_state(1, 2, 2)
    state.update(
        memory=loss,
        basis=torch.eye(2),
        memory_mean=loss,
        memory_std=torch.ones_like(loss),
        shift={"fit": loss},
        reliability=torch.ones(1),
        reliability_raw=torch.ones(1),
        family=torch.zeros(1, 64),
        control={"fit": torch.zeros(1, 64)},
    )
    fit = data.fit_view(state)
    assert fit["global_truth"] is loss
    assert data.fit_truth is reference
    assert (
        fit["global_truth"].dtype == torch.float32
        and data.fit_truth.dtype == torch.float64
    )
    assert not torch.equal(fit["global_truth"].double(), data.fit_truth)
