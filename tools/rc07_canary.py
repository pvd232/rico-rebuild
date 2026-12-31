"""Publish only a small deterministic synthetic result from a fresh worker."""
import sys
from pathlib import Path

import torch
from viper.storage import ArtifactStore

from rico.metrics.pearson import pearson_delta_torch

run = sys.argv[1]
assert run in {"cold", "warm"}
assert "L4" in torch.cuda.get_device_name()
x = torch.arange(32, device="cuda", dtype=torch.float64).reshape(4, 8)
assert abs(pearson_delta_torch(x, x + 1) - 1.0) < 1e-10
torch.cuda.synchronize()
payload = b'{"synthetic":true,"correlation":1}\n'

ArtifactStore(Path.cwd()).write(
    {f"benchmarks/rc07/gpu/{run}.json": payload},
    destination="local",
)
