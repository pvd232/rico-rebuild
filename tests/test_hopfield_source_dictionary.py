"""Verify FIT-only dictionary fitting and centered-decoder response encoding."""

from pathlib import Path

import numpy as np
import pytest
import torch

from rico.config import ResponseProgramBankConfig
from rico.domain.control_state import PerturbationSplitOrder
from rico.domain.hopfield.dataset import fit_hopfield_dictionary


def test_hopfield_dictionary_ignores_tune_and_encodes_fit_means(tmp_path: Path) -> None:
    """Poison TUNE means while preserving the dictionary and observed FIT coefficients."""
    partitions = PerturbationSplitOrder(
        fit=("A", "B", "C", "D"), tune=("T",), hold=("H",)
    )
    path = tmp_path / "population.npz"
    residuals = np.random.default_rng(9).normal(size=(5, 6)).astype(np.float32)
    config = ResponseProgramBankConfig(
        refit_scope="fit_only", expected_gene_count=6, component_count=2
    )

    def fit() -> dict[str, object]:
        """Fit the current fixture without reading withheld response values."""
        np.savez(
            path,
            perturbation_labels=np.array(partitions.fit + partitions.tune),
            residuals=residuals,
            response_gene_ids=np.array([f"G{i}" for i in range(6)]),
        )
        return fit_hopfield_dictionary(path, partitions, config, device="cpu")

    first = fit()
    residuals[-1] = np.nan
    second = fit()
    for name in ("decoder", "coefficient_fit"):
        assert isinstance(first[name], torch.Tensor)
        assert isinstance(second[name], torch.Tensor)
        torch.testing.assert_close(first[name], second[name], rtol=0, atol=0)
    decoder = first["decoder"]
    assert isinstance(decoder, torch.Tensor)
    centered = decoder - decoder.mean(0)
    projection = centered @ torch.linalg.solve(
        centered.T @ centered + 0.001 * torch.eye(2), torch.eye(2)
    )
    torch.testing.assert_close(
        first["coefficient_fit"],
        torch.from_numpy(residuals[:4]) @ projection,
        rtol=0,
        atol=0,
    )
    assert first["population_sha256"] != second["population_sha256"]
    with pytest.raises(ValueError, match="FIT-only"):
        fit_hopfield_dictionary(
            path,
            partitions,
            config.model_copy(update={"refit_scope": "fit_and_tune"}),
            device="cpu",
        )
