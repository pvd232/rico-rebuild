"""Verify FIT-only dictionary fitting and centered-decoder response encoding."""

from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
import torch
from viper.config import BuildConfig
from viper.stages import StageContext

from rico.config import ResponseProgramBankConfig
from rico.domain.control_state import PerturbationSplitOrder
from rico.domain.hopfield.dataset import fit_hopfield_dictionary
from rico.domain.mil.serialization import file_sha256, save_tensor_file
from rico.stages.hopfield.sources import source_dataset
from tests.stage_inputs import LocalInput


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

    results = []
    for tune_row in (residuals[-1].copy(), np.full(6, np.nan)):
        residuals[-1] = tune_row
        np.savez(
            path,
            perturbation_labels=np.array(partitions.fit + partitions.tune),
            residuals=residuals,
            response_gene_ids=np.array([f"G{i}" for i in range(6)]),
        )
        results.append(
            fit_hopfield_dictionary(LocalInput(path), partitions, config, device="cpu")
        )

    first, second = results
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


@pytest.mark.parametrize("reordered", (False, True))
def test_hopfield_assembly_publishes_priors_and_excludes_hold_responses(
    tmp_path: Path,
    reordered: bool,
) -> None:
    """Copy prior bytes into declared outputs and keep response observations FIT-only."""
    partitions = PerturbationSplitOrder(fit=("A",), tune=("B",), hold=("C",))
    inputs = {
        name: tmp_path / name
        for name in (
            "partitions",
            "population_responses",
            "dictionary",
            "control_components",
            "family",
            "catalog",
        )
    }
    inputs["partitions"].write_text(partitions.model_dump_json())
    with inputs["population_responses"].open("wb") as stream:
        np.savez(
            stream,
            perturbation_labels=np.array(["B", "A"] if reordered else ["A", "B"]),
            residuals=np.ones((2, 3), np.float32),
            global_control_truth=np.ones((2, 3), np.float32),
            response_gene_ids=np.array(["X", "Y", "Z"]),
        )
    save_tensor_file(
        inputs["dictionary"],
        {
            "perturbations": ["A"],
            "gene_ids": ["X", "Y", "Z"],
            "population_sha256": file_sha256(inputs["population_responses"]),
            "coefficient_fit": torch.ones(1, 2),
            "decoder": torch.ones(3, 2),
        },
    )
    save_tensor_file(
        inputs["control_components"],
        {
            "perturbations": {
                s: list(getattr(partitions, s)) for s in ("fit", "tune", "hold")
            },
            "hopfield_shift": {s: torch.zeros(1, 3) for s in ("fit", "tune", "hold")},
        },
    )
    inputs["family"].write_bytes(b"family-source")
    inputs["catalog"].write_bytes(b"catalog-source")
    outputs = {
        name: tmp_path / (name + ".out")
        for name in (
            "responses",
            "queries",
            "validation",
            "split",
            "family",
            "catalog",
        )
    }
    context = cast(
        StageContext[BuildConfig],
        SimpleNamespace(inputs=inputs, input_file=inputs.__getitem__, outputs=outputs),
    )
    if reordered:
        with pytest.raises(ValueError, match="FIT and TUNE order"):
            source_dataset(context)
        return
    source_dataset(context)
    for name in ("family", "catalog"):
        assert outputs[name].read_bytes() == inputs[name].read_bytes()
    responses = torch.load(outputs["responses"], weights_only=True)
    assert responses["values"].shape == (1, 3)
    assert not any("hold" in name or "tune" in name for name in responses)
