"""Assert control-program import configures cuBLAS before CUDA starts."""

import os

import torch

from rico.cell_types.k562.control_programs import (
    DEFAULT_DETERMINISTIC_CUBLAS_WORKSPACE,
)


def main() -> None:
    """Check import-time deterministic-worker initialization."""
    assert (
        os.environ["CUBLAS_WORKSPACE_CONFIG"] == DEFAULT_DETERMINISTIC_CUBLAS_WORKSPACE
    )
    assert not torch.cuda.is_initialized()


if __name__ == "__main__":
    main()
