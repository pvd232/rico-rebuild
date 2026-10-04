"""Check intervention boundaries, full-data gradients, and checkpoint replay."""

import argparse
import gc
import json
import subprocess
import time
from pathlib import Path

import torch
from torch.nn import functional as F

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
    p = argparse.ArgumentParser()
    p.add_argument("--proxy-corum", choices=("retained", "removed"), required=True)
    mode = p.parse_args().proxy_corum
    root = Path.cwd()
    folder = root / ("inputs/modern_family_proxy_" + mode)
    tick = time.monotonic()
    manifest = read_manifest(folder / "manifest.json")
    data = load_response_data(folder / "response_data.pt", manifest)
    state = load_tensor_input("dependency", folder / "dependency.pt", manifest)
    pool = ResidentCellPool(
        **load_tensor_input("cell_pool", folder / "cell_pool.pt", manifest)
    )
    assert state["modern_family_receipt"]["hash_features"] is False
    original = dict(state)
    original.pop("proxy_family", None)
    original.pop("proxy_family_intervention", None)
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
    updated = [
        tensor_sha256(p["seed"])
        for s in env.context["graph"].values()
        for p in s["packs"]
    ]
    assert (graph_hashes == updated) == (mode == "retained")
    for split in data.perturbations:
        assert torch.equal(
            baseline.context["student_features"][split],
            env.context["student_features"][split],
        )
        assert torch.equal(baseline.shifts[split], env.shifts[split])
    descriptor = state.get("proxy_family", state["family"])
    gene = descriptor.new_zeros(env.episodes.gene_count, 64)
    for split, roots in env.episodes.roots.items():
        gene[roots] = descriptor[data.split_rows[split]]
    fit = gene[env.episodes.roots["fit"]]
    z = F.normalize(
        (gene - fit.mean(0)) / fit.std(0, unbiased=False).clamp_min(1e-6), dim=1
    )
    torch.testing.assert_close(
        env.episodes.similarity, z @ z[env.episodes.roots["fit"]].T, rtol=0, atol=0
    )
    if mode == "removed":
        torch.testing.assert_close(descriptor, state["student_family"], rtol=0, atol=0)
    del teacher, baseline
    gc.collect()
    torch.cuda.empty_cache()
    model, _ = construct_model(
        data, env, 123464, architecture=Architecture(ag_context="affine")
    )
    model.eval()
    initial = predict_split(model, env, "tune")
    old_identity = data.identity[:, :64].clone()
    data.identity[:, :64] = float("nan")
    assert torch.equal(
        initial, predict_split(model, data.environment(state), "tune")
    ), "Unused legacy identity became active"
    data.identity[:, :64] = old_identity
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
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        mode=mode,
        teacher_input_identical_between_proxy_arms=True,
        control_shifts_identical=True,
        student_inputs_identical=True,
        canonical_proxy_similarity_verified=True,
        proxy_seed_intervention_verified=True,
        modern_gene_identity_validated=True,
        full_data_128_query_gradient=True,
        strict_reload=True,
        seconds=time.monotonic() - tick,
    )
    folder = (
        root
        / "archive/reports/direct_mil_gap/regulatory_priors/architecture_cleanup"
        / ("modern_family_proxy_" + mode + "_20261004_s123464")
    )
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / "cuda_gate.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    main()
