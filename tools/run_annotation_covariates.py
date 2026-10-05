"""Run reviewed student-only annotation controls, holding upstream state fixed."""

import argparse
import gc
import json
import subprocess
from pathlib import Path

import torch
from run_modern_family import paths, run

from rico.domain.mil.config import ModelConfig
from rico.domain.mil.inference import predict_split
from rico.domain.mil.inputs import load_response_data, load_tensor_input, read_manifest
from rico.domain.mil.model import construct_model
from rico.domain.mil.serialization import file_sha256, seed_all, tensor_sha256
from rico.domain.mil.teacher import CellResponseTeacher, ResidentCellPool, cell_bank


def equal(a, b):
    if isinstance(a, torch.Tensor):
        return torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    return a == b


def gate(mode):
    folder, out = paths(mode, "annotation_covariate_")
    out.mkdir(parents=True, exist_ok=True)
    m = read_manifest(folder / "manifest.json")
    state = load_tensor_input("dependency", folder / "dependency.pt", m)
    base = next(
        p
        for p in (
            Path("/home/machina/rico-corum-isolation/inputs/corum_student_removed"),
            Path("/home/machina/rico-go-isolation/inputs/corum_student_removed"),
        )
        if (p / "manifest.json").exists()
    )
    bm = read_manifest(base / "manifest.json")
    # baseline input bundle may precede student CORUM removal; all other state must be identical.
    original = load_tensor_input("dependency", base / "dependency.pt", bm)
    ignored = {"student_family", "student_family_intervention", "annotation_covariate"}
    assert set(state) - ignored == set(original) - ignored
    for k in set(state) - ignored:
        assert equal(state[k], original[k]), k
    for k in ("response_data", "cell_pool", "tune_truth"):
        assert m["files"][k]["sha256"] == bm["files"][k]["sha256"]
    assert file_sha256(folder / "hold_truth.npz") == file_sha256(
        base / "hold_truth.npz"
    )
    data = load_response_data(folder / "response_data.pt", m)
    pool = ResidentCellPool(
        **load_tensor_input("cell_pool", folder / "cell_pool.pt", m)
    )
    seed_all(123464)
    teacher = CellResponseTeacher(128, 123464).eval()
    state["keys"], _ = cell_bank(teacher, data.fit_view(state), pool, "all")
    original["keys"] = state["keys"]
    torch.testing.assert_close(
        data.fit_view(state)["identity"],
        data.fit_view(original)["identity"],
        rtol=0,
        atol=0,
    )
    e0 = data.environment(original)
    hashes = [
        tensor_sha256(p["seed"])
        for s in e0.context["graph"].values()
        for p in s["packs"]
    ]
    e = data.environment(state)
    assert hashes == [
        tensor_sha256(p["seed"])
        for s in e.context["graph"].values()
        for p in s["packs"]
    ]
    model, _ = construct_model(
        data, e, 123464, architecture=ModelConfig(ag_context="affine")
    )
    pred = predict_split(model, e, "tune")
    assert torch.isfinite(pred).all()
    restored, _ = construct_model(
        data, e, 123464, architecture=ModelConfig(ag_context="affine")
    )
    restored.load_state_dict(model.state_dict(), strict=True)
    assert torch.equal(pred, predict_split(restored, e, "tune"))
    receipt = dict(
        passed=True,
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        intervention="student_family only",
        unchanged_dependency_keys=sorted(set(state) - ignored - {"keys"}),
        teacher_inputs_exact=True,
        canonical_proxy_seeds_exact=True,
        strict_reload=True,
        input_manifest_sha256=file_sha256(folder / "manifest.json"),
    )
    (out / "cuda_gate.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("GATE", mode, "student-only boundary and replay passed", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gate-only", action="store_true")
    p.add_argument(
        "modes",
        nargs="+",
        choices=("legacy", "no_hash", "no_flags", "uncapped", "modern", "modern_no_go"),
    )
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for mode in a.modes:
        gate(mode)
        gc.collect()
        torch.cuda.empty_cache()
        if not a.gate_only:
            run(mode, prefix="annotation_covariate_", require_matched_teacher=True)
