"""Read-only CPU inspection of one selected checkpoint after its scores exist."""

import argparse
import json
from pathlib import Path

import torch

from rico.domain.shared_program.serialization import file_sha256, tensor_sha256

parser = argparse.ArgumentParser()
parser.add_argument("--arm", choices=("fixed", "learned"), required=True)
arm = parser.parse_args().arm
out = (
    Path("archive/reports/direct_mil_gap/regulatory_priors/architecture_cleanup")
    / f"learned_proxy_{arm}_20261004_s123464"
)
record = json.loads((out / "training.json").read_text())
result = json.loads((out / "result.json").read_text())
saved = torch.load(out / "model.pt", map_location="cpu", weights_only=True)
model = saved["model"]
assert saved["epoch"] == record["selected_epoch"] == result["selected_epoch"]
assert (
    saved["architecture"]["proxy_mode"] == arm
    and saved["architecture"]["interaction_bypass"] == "off"
)
expected = {
    "core.student.body.0.weight": (256, 176),
    "core.graph_input.weight": (256, 64),
    "core.unified.annotation": (6757, 176),
    "core.proxy_head.layers.0.weight": (128, 176),
    "core.proxy_head.layers.2.weight": (64, 128),
    "matrix": (304, 304),
}
for name, shape in expected.items():
    assert tuple(model[name].shape) == shape, (name, model[name].shape)
assert all(
    torch.isfinite(value).all() for value in model.values() if value.is_floating_point()
)
assert tensor_sha256(model["shared_decoder.basis"]) == record["basis_sha256"]
assert saved["input_manifest_sha256"] == file_sha256(
    Path("inputs/unified/manifest.json")
)
report = dict(
    passed=True,
    arm=arm,
    selected_epoch=saved["epoch"],
    shapes=expected,
    checkpoint_sha256=file_sha256(out / "model.pt"),
    fixed_basis=True,
    finite_model=True,
    input_manifest_sha256=saved["input_manifest_sha256"],
)
(out / "checkpoint_review.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report), flush=True)
