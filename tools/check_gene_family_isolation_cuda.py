"""Check intervention boundaries, full-data gradients, and checkpoint replay."""

import gc
import json
import time
from pathlib import Path

import torch

from rico.domain.shared_program.architecture import Architecture
from rico.domain.shared_program.inputs import (
    load_response_data,
    load_tensor_input,
    read_manifest,
)
from rico.domain.shared_program.model import (
    constrain,
    construct_model,
    optimizers,
    predict_split,
    prepare,
)
from rico.domain.shared_program.objective import compute_objective
from rico.domain.shared_program.serialization import seed_all, tensor_sha256
from rico.domain.shared_program.teacher import (
    CellResponseTeacher,
    ResidentCellPool,
    cell_bank,
)
from rico.domain.shared_program.training import objective_inputs


def main():
    root = Path.cwd()
    folder = root / "inputs/gene_family_student_removed"
    tick = time.monotonic()
    manifest = read_manifest(folder / "manifest.json")
    data = load_response_data(folder / "response_data.pt", manifest)
    state = load_tensor_input("dependency", folder / "dependency.pt", manifest)
    pool = ResidentCellPool(
        **load_tensor_input("cell_pool", folder / "cell_pool.pt", manifest)
    )
    baseline_folder = root / "inputs/corum_student_removed"
    original = load_tensor_input(
        "dependency",
        baseline_folder / "dependency.pt",
        read_manifest(baseline_folder / "manifest.json"),
    )
    assert torch.equal(
        data.fit_view(original)["identity"], data.fit_view(state)["identity"]
    )
    seed_all(123464)
    teacher = CellResponseTeacher(128, 123464).eval()
    state["keys"], _ = cell_bank(teacher, data.fit_view(state), pool, "all")
    original["keys"] = state["keys"]
    baseline = data.environment(original)
    graph_hashes = [
        tensor_sha256(p["seed"])
        for s in baseline.context["graph"].values()
        for p in s["packs"]
    ]
    env = data.environment(state)
    assert graph_hashes == [
        tensor_sha256(p["seed"])
        for s in env.context["graph"].values()
        for p in s["packs"]
    ]
    for split in data.perturbations:
        assert torch.equal(
            baseline.context["student_features"][split][:, 64:],
            env.context["student_features"][split][:, 64:],
        )
        assert not torch.equal(
            baseline.context["student_features"][split][:, :64],
            env.context["student_features"][split][:, :64],
        )
        assert torch.equal(baseline.shifts[split], env.shifts[split])
    assert torch.equal(
        env.context["student_family_noise_std"],
        baseline.context["student_family_noise_std"],
    )
    del teacher, baseline
    gc.collect()
    torch.cuda.empty_cache()
    model, _ = construct_model(
        data, env, 123464, architecture=Architecture(ag_context="affine")
    )
    optimizer, gain = optimizers(model)
    origin = tensor_sha256(model.shared_decoder.basis)
    model.train()
    rows = torch.arange(128, device="cuda")
    hidden = env.episodes.hide(rows, torch.Generator(device="cuda").manual_seed(18))
    with model.core.reuse_evidence():
        batch = objective_inputs(
            data,
            model,
            env,
            rows,
            prepare(env.episodes, env.episodes.roots["fit"][rows], hidden),
            hidden,
        )
        loss = compute_objective(batch)
    loss.total.backward()
    assert all(
        torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None
    )
    optimizer.step()
    gain.step()
    constrain(model)
    assert tensor_sha256(model.shared_decoder.basis) == origin
    del batch, loss
    gc.collect()
    torch.cuda.empty_cache()
    prediction = predict_split(model, env, "tune")
    restored, _ = construct_model(
        data, env, 123464, architecture=Architecture(ag_context="affine")
    )
    restored.load_state_dict(model.state_dict(), strict=True)
    assert torch.equal(
        prediction, predict_split(restored, data.environment(state), "tune")
    )
    report = dict(
        passed=True,
        teacher_input_identical=True,
        graph_seeds_identical=True,
        control_shifts_identical=True,
        interaction_inputs_identical=True,
        student_input_changed=True,
        noise_scale_identical=True,
        full_data_128_query_gradient=True,
        strict_reload=True,
        seconds=time.monotonic() - tick,
    )
    out = (
        root
        / "archive/reports/direct_mil_gap/regulatory_priors/architecture_cleanup/gene_family_student_isolation_20261004_s123464/cuda_gate.json"
    )
    import subprocess

    report["source"] = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    main()
