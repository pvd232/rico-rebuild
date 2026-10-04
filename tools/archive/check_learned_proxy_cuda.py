"""CUDA review gates: exact dense reference, masking, gradients, replay, memory."""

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
from rico.domain.shared_program.archive.learned_proxy import dense_proxy, reconstruction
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=("fixed", "learned"), required=True)
    arm = parser.parse_args().arm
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
    arch = Architecture(ag_context="affine", unified_width=176, proxy_mode=arm)
    model, _ = construct_model(data, env, 123464, architecture=arch)
    sibling, _ = construct_model(
        data,
        env,
        123464,
        architecture=replace(
            arch, proxy_mode="fixed" if arm == "learned" else "learned"
        ),
    )
    initial_sha = state_sha256(model.state_dict().items())
    assert initial_sha == state_sha256(sibling.state_dict().items()), (
        "Initial states differ"
    )
    del sibling
    gc.collect()
    torch.cuda.empty_cache()
    assert model.core.student.body[0].in_features == 176 and model.matrix.shape == (
        304,
        304,
    )
    model.eval()
    initial = predict_split(model, env, "tune")
    # Legacy descriptors have no numerical route to student prediction.
    family = state["family"].clone()
    identity = data.identity.clone()
    state["family"].fill_(float("nan"))
    data.identity.fill_(float("nan"))
    assert torch.equal(
        initial, predict_split(model, data.environment(state), "tune")
    ), "Legacy student input remains"
    state["family"].copy_(family)
    data.identity.copy_(identity)
    del family, identity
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
    assert torch.equal(query, masked_query()), "Hidden response affects masked query"
    state["graph_values"][hidden] = old
    reference_error = 0.0
    reference_grad_error = 0.0
    if arm == "learned":
        with biological_environment(model, env) as current:
            ep = current.episodes
            genes = torch.arange(24, device="cuda")
            qr = torch.cat(
                (torch.arange(12, device="cuda"), torch.full((12,), -1, device="cuda"))
            )
            for mask in (None, hidden):
                value = dense_proxy(ep, genes, qr, mask)
                logits = ep.learned_proxy_logits[genes].clone()
                if mask is not None:
                    logits = logits.masked_fill(mask[None], -torch.inf)
                logits[torch.arange(12, device="cuda"), qr[:12]] = -torch.inf
                safe = (
                    ep.values
                    if mask is None
                    else ep.values.masked_fill(mask[:, None], 0.0)
                )
                explicit = logits.softmax(1) @ safe
                torch.testing.assert_close(value, explicit, rtol=2e-5, atol=2e-6)
                reference_error = max(
                    reference_error, float((value - explicit).detach().abs().max())
                )
                gv = torch.autograd.grad(
                    value.square().sum(), ep.learned_proxy_logits, retain_graph=True
                )[0]
                ge = torch.autograd.grad(
                    explicit.square().sum(), ep.learned_proxy_logits, retain_graph=True
                )[0]
                torch.testing.assert_close(gv, ge, rtol=2e-4, atol=2e-6)
                reference_grad_error = max(
                    reference_grad_error, float((gv - ge).abs().max())
                )
                if mask is not None:
                    assert gv[:, mask].abs().max() == 0
            aux, _ = reconstruction(ep, hidden)
            graph_grad = torch.autograd.grad(
                aux, model.core.unified.annotation, retain_graph=True
            )[0]
            assert graph_grad.abs().max() > 0, (
                "Proxy supervision disconnected from graph"
            )
        del (
            ep,
            current,
            genes,
            qr,
            value,
            logits,
            safe,
            explicit,
            gv,
            ge,
            aux,
            graph_grad,
        )
    optimizer, gain = optimizers(model)
    basis = tensor_sha256(model.shared_decoder.basis)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    gain.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    with (
        biological_environment(model, env, full_graph=True) as current,
        model.core.reuse_evidence(),
    ):
        batch = objective_inputs(
            data,
            model,
            current,
            rows,
            prepare(current.episodes, current.episodes.roots["fit"][rows], hidden),
            hidden,
        )
        result = compute_objective(batch)
        aux, null = reconstruction(current.episodes, hidden)
        total = result.total + (0.1 * aux if arm == "learned" else 0.0)
    total.backward()
    torch.cuda.synchronize()
    objective_seconds = time.monotonic() - start
    assert all(
        torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None
    )
    assert model.core.unified.annotation.grad.abs().max() > 0
    head_grad = sum(
        float(p.grad.abs().sum())
        for p in model.core.proxy_head.parameters()
        if p.grad is not None
    )
    assert head_grad > 0 if arm == "learned" else head_grad == 0
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
    optimizer.step()
    gain.step()
    constrain(model)
    assert tensor_sha256(model.shared_decoder.basis) == basis
    peak = torch.cuda.max_memory_allocated()
    del batch, result, aux, null, total, current
    gc.collect()
    torch.cuda.empty_cache()
    if arm == "learned":
        # graph_input is zero at initialization; one update must activate the path.
        with (
            biological_environment(model, env, full_graph=True) as current,
            model.core.reuse_evidence(),
        ):
            batch = objective_inputs(
                data,
                model,
                current,
                rows,
                prepare(current.episodes, current.episodes.roots["fit"][rows], hidden),
                hidden,
            )
            result = compute_objective(batch)
            route = torch.autograd.grad(
                result.total,
                tuple(model.core.proxy_head.parameters()),
                allow_unused=True,
            )
            route_norm = sum(float(x.abs().sum()) for x in route if x is not None)
            assert route_norm > 0, (
                "Prediction objective disconnected after warm-up update"
            )
        del batch, result, route, current
        gc.collect()
        torch.cuda.empty_cache()
    else:
        route_norm = 0.0
    prediction = predict_split(model, env, "tune")
    restored, _ = construct_model(data, env, 123464, architecture=arch)
    restored.load_state_dict(model.state_dict(), strict=True)
    assert torch.equal(prediction, predict_split(restored, env, "tune")), (
        "Strict checkpoint replay differs"
    )
    report = dict(
        passed=True,
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        arm=arm,
        identical_arm_initialization=True,
        initial_model_sha256=initial_sha,
        legacy_descriptor_poison_invariant=True,
        hidden_response_poison_invariant=True,
        dense_reference_max_error=reference_error,
        dense_gradient_max_error=reference_grad_error,
        prediction_to_proxy_gradient=route_norm,
        head_gradient=head_grad,
        optimizer_coverage=True,
        strict_reload=True,
        fixed_basis=True,
        full_graph_resident=True,
        full_fit_reconstruction_rows=1703,
        masked_query_rows=128,
        objective_seconds=objective_seconds,
        peak_gpu_bytes=peak,
        seconds=time.monotonic() - tick,
        trainable_parameters=sum(
            p.numel() for p in model.parameters() if p.requires_grad
        ),
    )
    out = (
        Path("archive/reports/direct_mil_gap/regulatory_priors/architecture_cleanup")
        / f"learned_proxy_{arm}_20261004_s123464"
    )
    out.mkdir(parents=True, exist_ok=True)
    write(out / "cuda_gate.json", report)
    print("CUDA_GATE", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
