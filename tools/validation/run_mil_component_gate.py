"""Replay current MIL component boundaries against the frozen same-seed predictions."""

import copy
import gc
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from viper.config import MetricConfig
from viper.metrics import MetricContext

from rico.domain.shared_program.serialization import file_sha256, seed_all
from rico.metrics.pearson_delta import pearson_delta
from rico.metrics.shared_program_objective import shared_program_objective
from rico.stages.shared_program import SharedProgramTrainConfig
from rico.stages.shared_program.control import predict_control_state
from rico.stages.shared_program.preparation import (
    annotation_memberships,
    canonical_proxy_geometry,
    fit_annotation_family,
)
from rico.stages.shared_program.response import response_coordinates
from rico.stages.shared_program.teacher import initialize_cell_teacher
from rico.stages.shared_program.training import train_shared_program

base = Path("/home/machina/rico-gene-supervision/inputs/family64_no_corum_all")
out = Path("archive/reports/viper_components/mil_gate")
out.mkdir(parents=True, exist_ok=True)
config = SharedProgramTrainConfig(
    **json.loads(Path("configs/shared_program_modern_baseline.json").read_text())
)
paths = {
    k: base / f
    for k, f in dict(
        response_data="response_data.pt",
        dependency="dependency.pt",
        manifest="manifest.json",
        cell_pool="cell_pool.pt",
        tune_truth="tune_truth.npz",
    ).items()
}


def context(inputs, outputs):
    return SimpleNamespace(
        config=config,
        inputs=inputs,
        outputs={k: out / v for k, v in outputs.items()},
        numpy_generators={},
        metrics={},
    )


seed_all(config.seed)
ctx = context(
    {k: paths[k] for k in ("response_data", "dependency", "manifest")},
    {"response_components": "response_components.pt"},
)
response_coordinates(ctx)
print("RESPONSE_COMPONENT_EXACT", flush=True)
ctx = context(
    {k: paths[k] for k in ("response_data", "dependency", "manifest")},
    {"control_components": "control_components.pt"},
)
predict_control_state(ctx)
print("CONTROL_COMPONENT_EXACT", flush=True)
annot = Path("/home/machina/rico-gene-supervision/inputs/modern_annotation_sources")
ctx = context(
    dict(
        manifest=paths["manifest"],
        response_data=paths["response_data"],
        catalog=annot / "gene_catalog.json",
        memberships=annot / "memberships.npz",
    ),
    {"annotations": "annotations.pt"},
)
annotation_memberships(ctx)
ctx = context(
    dict(
        manifest=paths["manifest"],
        dependency=paths["dependency"],
        annotations=out / "annotations.pt",
    ),
    {
        "dependency": "dependency.pt",
        "manifest": "manifest.json",
        "fit_record": "family_fit.json",
    },
)
fit_annotation_family(ctx)
original = torch.load(paths["dependency"], map_location="cpu", weights_only=True)
rebuilt = torch.load(out / "dependency.pt", map_location="cpu", weights_only=True)
for name in ("family", "student_family", "proxy_family", "control_family"):
    assert torch.equal(original[name], rebuilt[name]), name
for name in ("control", "shift", "control_model"):
    for k in original[name]:
        assert torch.equal(original[name][k], rebuilt[name][k]), (name, k)
del original, rebuilt
gc.collect()
torch.cuda.empty_cache()
print("FAMILY_CONTROL_EXACT", flush=True)
paths.update(dependency=out / "dependency.pt", manifest=out / "manifest.json")
ctx = context(
    {k: paths[k] for k in ("response_data", "dependency", "manifest")},
    {"geometry": "proxy_geometry.pt"},
)
canonical_proxy_geometry(ctx)
ctx = context(
    {k: paths[k] for k in ("response_data", "dependency", "cell_pool", "manifest")},
    {
        "model": "teacher.pt",
        "resume_state": "teacher_resume.pt",
        "predictions": "teacher_predictions.npz",
    },
)
from rico.stages.shared_program.config import CellTeacherConfig

ctx.config = CellTeacherConfig(seed=config.seed)
initialize_cell_teacher(ctx)


class Metric:
    def __init__(self, fn):
        self.fn = fn

    def record(self, *a, epoch=None, step=None, **kw):
        return SimpleNamespace(
            value=self.fn(MetricContext(config=MetricConfig()), *a, **kw)
        )


ctx = context(
    dict(paths, teacher=out / "teacher.pt", proxy_geometry=out / "proxy_geometry.pt"),
    {
        "model": "model.pt",
        "selection_predictions": "tune_predictions.npz",
        "training_snapshot": "snapshot.pt",
        "resume_state": "resume.pt",
        "training_record": "training.json",
    },
)
ctx.metrics = {
    "pearson_delta": Metric(pearson_delta),
    "shared_program_objective": Metric(shared_program_objective),
}
train_shared_program(ctx)
reference = Path(
    "/home/machina/rico-gene-supervision/reports/direct_mil_gap/regulatory_priors/architecture_cleanup/family64_no_corum_all_20261004_s123464"
)
with (
    np.load(out / "tune_predictions.npz") as current,
    np.load(reference / "tune_predictions.npz") as old,
):
    key = "prediction" if "prediction" in old else "predictions"
    error = float(np.max(np.abs(current["prediction"] - old[key])))
cp = torch.load(out / "model.pt", map_location="cpu", weights_only=True)
oldcp = torch.load(reference / "model.pt", map_location="cpu", weights_only=True)
exact = all(torch.equal(v, oldcp["model"][k]) for k, v in cp["model"].items())
receipt = dict(
    tune_prediction_max_error=error,
    model_state_exact=exact,
    selected_epoch=cp["epoch"],
    family_exact=True,
    control_exact=True,
    response_coordinates_exact=True,
    scope="Actual CUDA component execution and full selected MIL training; native Viper validation is recorded separately.",
)
(out.parent / "mil_gate.json").write_text(json.dumps(receipt, indent=2) + "\n")
print("MIL_PARITY", json.dumps(receipt), flush=True)
assert error == 0 and exact
