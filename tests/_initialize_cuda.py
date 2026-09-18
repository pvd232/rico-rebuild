"""Initialize CUDA before importing the control-program implementation."""

import torch

_WARMUP = torch.ones((2, 2), device="cuda")
torch.matmul(_WARMUP, _WARMUP)
CUDA_INITIALIZED = torch.cuda.is_initialized()
