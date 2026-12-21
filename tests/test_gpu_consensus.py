"""Check the CUDA consensus and the fixed-bank coefficient update."""

import subprocess
from dataclasses import replace

import numpy as np
import pytest
import torch

from rico.config import ControlProgramBankConfig
from rico.domain.control_programs import (
    _cluster_programs,
    _fit_consensus_reconstruction,
    _update_usages,
    configure_cuda_determinism,
)
from rico.solvers.exact_kmeans import certify_kmeans, exact_kmeans


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA consensus")
def test_gpu_consensus_and_lean_rejection() -> None:
    configure_cuda_determinism(9)
    rows = np.array([[1, 0], [1, 0.25], [0, 1], [0.25, 1]], dtype=np.float32)
    config = ControlProgramBankConfig(nominal_components=2, consensus_initializations=2)
    labels, centers = _cluster_programs(rows, config, torch.device("cuda"))
    np.testing.assert_array_equal(
        centers[labels], [[1, 0.125], [1, 0.125], [0.125, 1], [0.125, 1]]
    )
    points = torch.from_numpy(rows).cuda()
    result = exact_kmeans(points, points[[0, 2]])
    assert certify_kmeans(points, result) > 0
    with pytest.raises(subprocess.CalledProcessError):
        certify_kmeans(points, replace(result, centers=result.centers + 0.01))
    with pytest.raises(subprocess.CalledProcessError):
        certify_kmeans(points, replace(result, labels=1 - result.labels))


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"),
        ),
    ],
)
def test_fixed_products_preserve_refit(device: str) -> None:
    cells = torch.tensor([[1.0, 2.0, 3.0], [4.0, 1.0, 0.5]], device=device)
    programs = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]], dtype=np.float32)
    weights = torch.full((1, 2, 2), 0.1, device=device)
    basis = torch.from_numpy(programs.T).to(device).unsqueeze(0)
    for _ in range(9):
        weights = _update_usages(weights, basis, cells, 1e-9, 0.0, 0.0).clamp_(
            1e-9, 1e4
        )
    fitted, _ = _fit_consensus_reconstruction(
        cells, programs, max_iterations=9, epsilon=1e-9
    )
    np.testing.assert_array_equal(fitted, weights[0].cpu().numpy())
