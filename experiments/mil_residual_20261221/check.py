"""Exercise projection, donor masking, gradients and both RICO code paths."""

import subprocess
import sys
import tempfile
from pathlib import Path

import torch

from .trial.build import build
from .trial.off_basis import recover, residual_bank

torch.manual_seed(123464)
truth = torch.randn(9, 13, dtype=torch.float64)
basis = torch.randn(13, 3, dtype=torch.float64)
bank = residual_bank(truth, basis)
expected = truth - truth @ basis @ torch.linalg.pinv(basis)
torch.testing.assert_close(bank, expected)
torch.testing.assert_close(bank @ basis, torch.zeros(9, 3, dtype=truth.dtype))
try:
    residual_bank(truth, basis[:, [0, 0]])
except ValueError:
    pass
else:
    raise AssertionError("Rank deficiency went undetected")

hidden = torch.arange(9) < 3
logits = torch.randn(3, 9, dtype=torch.float64, requires_grad=True)
weights = logits.masked_fill(hidden, -torch.inf).softmax(1)
base = torch.randn(3, 13, dtype=torch.float64)
y = recover(base, weights, bank)
alt = truth.clone()
alt[hidden] += 1000
torch.testing.assert_close(y, recover(base, weights, residual_bank(alt, basis)))
gradient = torch.autograd.grad((y - truth[:3]).square().mean(), logits)[0]
assert (
    torch.isfinite(gradient).all()
    and not gradient[:, hidden].any()
    and gradient[:, ~hidden].abs().sum() > 0
)
print("QR projection, deficient columns, masked donor invariance and gradients passed")
repo = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    source = root / "source"
    path = source / "rico/domain/mil"
    path.mkdir(parents=True)
    for name in ("training", "tensors", "inference", "inputs"):
        b = subprocess.check_output(
            [
                "git",
                "-C",
                str(repo),
                "show",
                f"ac30ea892c4b3db188b3168cf7c5bad07060e132:src/rico/domain/mil/{name}.py",
            ]
        )
        (path / (name + ".py")).write_bytes(b)
    a = build("selection", root / "a", source)
    b = build("joint", root / "b", source)
    assert [name for name in a if a[name] != b[name]] == ["training"]
    print(
        "Both source patches compiled. Only the training objective differs between arms."
    )
