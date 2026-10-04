"""Bounded full-data integration gate for complete student input replacement."""

import argparse
import gc
import json
import subprocess
import time
from dataclasses import replace
from pathlib import Path

import torch

from rico.commands.run_architecture_suite import write
from rico.domain.shared_program.architecture import Architecture
from rico.domain.shared_program.archive.biological import biological_environment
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
from rico.domain.shared_program.serialization import (
    seed_all,
    state_sha256,
    tensor_sha256,
)
from rico.domain.shared_program.teacher import (
    CellResponseTeacher,
    ResidentCellPool,
    cell_bank,
)
from rico.domain.shared_program.training import objective_inputs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=("real", "zero"), required=True)
    arm = p.parse_args().arm
    width = 288
    tick = time.monotonic()
    folder = Path("inputs/unified")
    manifest = read_manifest(folder / "manifest.json")
    data = load_response_data(folder / "response_data.pt", manifest)
    state = load_tensor_input("dependency", folder / "dependency.pt", manifest)
    pool = ResidentCellPool(
        **load_tensor_input("cell_pool", folder / "cell_pool.pt", manifest)
    )
    seed_all(123464)
    teacher = CellResponseTeacher(128, 123464).eval()
    state["keys"], _ = cell_bank(teacher, data.fit_view(state), pool, "all")
    del teacher, pool
    gc.collect()
    torch.cuda.empty_cache()
    env = data.environment(state)
    arch = Architecture(ag_context="affine", unified_width=176, interaction_bypass=arm)
    model, _ = construct_model(data, env, 123464, architecture=arch)
    assert model.core.student.body[0].in_features == width and tuple(
        model.matrix.shape
    ) == (128 + width, 128 + width)
    assert (
        model.core.unified.width == 176
        and model.core.unified.annotation.shape[1] == 176
    )
    assert not model.core.active[0] and not hasattr(
        model, "log_family_interaction_ratio"
    )
    sibling, sibling_init = construct_model(
        data,
        env,
        123464,
        architecture=replace(
            arch, interaction_bypass="zero" if arm == "real" else "real"
        ),
    )
    initial_sha = state_sha256(model.state_dict().items())
    assert initial_sha == state_sha256(sibling.state_dict().items()), (
        "Arm initialization differs"
    )
    del sibling
    gc.collect()
    torch.cuda.empty_cache()
    model.eval()
    initial = predict_split(model, env, "tune")
    # Check both direct input paths separately, using identical graph context.
    with (
        torch.no_grad(),
        biological_environment(model, env) as current,
        model.core.reuse_evidence(),
    ):
        x = current.context["student_features"]["tune"]
        prepared = prepare(current.episodes, current.episodes.roots["tune"])
        assert current.context["student_family_noise_std"].shape == (176,)
        expected = data.identity[data.split_rows["tune"], 64:]
        assert torch.equal(
            x[:, 176:], expected if arm == "real" else torch.zeros_like(expected)
        )
        zero = x.clone()
        zero[:, 176:] = 0
        query = model.query(x, prepared)
        without = model.query(zero, prepared)
        query_effect = float((query - without).abs().max())
        retrieval_effect = float(
            (model.embed(query, x) - model.embed(query, zero)).abs().max()
        )
        if arm == "real":
            assert query_effect > 0 and retrieval_effect > 0, (
                "Direct bypass route inactive"
            )
        else:
            assert query_effect == 0 and retrieval_effect == 0
    del x, zero, query, without, current, prepared

    # Old feature values must have no effect on any student-side prediction path.
    state["family"].fill_(float("nan"))
    data.identity[:, :64].fill_(float("nan"))
    poisoned = predict_split(model, data.environment(state), "tune")
    assert torch.equal(initial, poisoned), "Supervised Family64 dependency remains"
    if arm == "zero":
        data.identity[:, 64:].fill_(float("nan"))
        assert torch.equal(
            initial, predict_split(model, data.environment(state), "tune")
        ), "Zero arm reads Interaction112 values"
    rows = torch.arange(128, device="cuda")
    hidden = env.episodes.hide(rows, torch.Generator(device="cuda").manual_seed(18))

    def masked_query():
        with (
            torch.no_grad(),
            biological_environment(model, env) as current,
            model.core.reuse_evidence(),
        ):
            return model.query(
                current.context["student_features"]["fit"][rows],
                prepare(current.episodes, current.episodes.roots["fit"][rows], hidden),
            ).clone()

    query = masked_query()
    old = state["graph_values"][hidden].clone()
    state["graph_values"][hidden] = 1e6
    assert torch.equal(query, masked_query()), (
        "Hidden response entered query through graph"
    )
    state["graph_values"][hidden] = old
    optimizer, gain = optimizers(model)
    basis = tensor_sha256(model.shared_decoder.basis)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    gain.zero_grad(set_to_none=True)
    with (
        biological_environment(model, env, full_graph=True) as current,
        model.core.reuse_evidence(),
    ):
        assert current.context["student_features"]["fit"].shape == (1703, width)
        batch = objective_inputs(
            data,
            model,
            current,
            rows,
            prepare(current.episodes, current.episodes.roots["fit"][rows], hidden),
            hidden,
        )
        loss = compute_objective(batch)
    loss.total.backward()
    bypass_grad = float(model.core.student.body[0].weight.grad[:, 176:].abs().max())
    assert (bypass_grad > 0) if arm == "real" else (bypass_grad == 0)
    assert all(
        torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None
    )
    annotation = model.core.unified.annotation
    assert annotation.grad is not None and annotation.grad.abs().max() > 0
    live = {
        name: float(op.weight.grad.abs().max()) if op.weight.grad is not None else 0.0
        for name, op in model.core.unified.operators[0].items()
    }
    assert any(v > 0 for k, v in live.items() if k.startswith("physical_ppi")), (
        "No PPI gradient"
    )
    assert any(v > 0 for k, v in live.items() if k.startswith("reg_")), (
        "No existing regulatory-graph gradient"
    )
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
    optimizer.step()
    gain.step()
    constrain(model)
    assert tensor_sha256(model.shared_decoder.basis) == basis
    del batch, loss
    gc.collect()
    torch.cuda.empty_cache()
    prediction = predict_split(model, env, "tune")
    restored, _ = construct_model(data, env, 123464, architecture=arch)
    restored.load_state_dict(model.state_dict(), strict=True)
    assert torch.equal(prediction, predict_split(restored, env, "tune")), (
        "Strict replay differs"
    )
    report = dict(
        passed=True,
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        arm=arm,
        input_width=width,
        biological_width=176,
        identical_arm_initialization=True,
        initial_model_sha256=initial_sha,
        query_bypass_effect=query_effect,
        retrieval_bypass_effect=retrieval_effect,
        bypass_weight_gradient=bypass_grad,
        family64_poison_invariant=True,
        zero_arm_interaction_poison_invariant=arm == "zero",
        hidden_response_poison_invariant=True,
        annotation_gradient_nonzero=True,
        ppi_gradient_nonzero=True,
        regulatory_gradient_nonzero=True,
        optimizer_coverage=True,
        full_data_128_query_gradient=True,
        strict_reload=True,
        fixed_basis=True,
        trainable_parameters=sum(
            p.numel() for p in model.parameters() if p.requires_grad
        ),
        peak_gpu_bytes=torch.cuda.max_memory_allocated(),
        seconds=time.monotonic() - tick,
        relation_gradient_max=live,
    )
    out = (
        Path("archive/reports/direct_mil_gap/regulatory_priors/architecture_cleanup")
        / f"interaction_bypass_{arm}_20261004_s123464"
    )
    out.mkdir(parents=True, exist_ok=True)
    write(out / "cuda_gate.json", report)
    print("CUDA_GATE", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
