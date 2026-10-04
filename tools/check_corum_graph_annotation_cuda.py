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
    folder = root / "inputs/corum_student_removed"
    tick = time.monotonic()
    manifest = read_manifest(folder / "manifest.json")
    data = load_response_data(folder / "response_data.pt", manifest)
    state = load_tensor_input("dependency", folder / "dependency.pt", manifest)
    pool = ResidentCellPool(
        **load_tensor_input("cell_pool", folder / "cell_pool.pt", manifest)
    )
    seed_all(123464)
    teacher = CellResponseTeacher(128, 123464).eval()
    state["keys"], _ = cell_bank(teacher, data.fit_view(state), pool, "all")
    env = data.environment(state)
    del teacher
    gc.collect()
    torch.cuda.empty_cache()
    baseline, _ = construct_model(
        data, env, 123464, architecture=Architecture(ag_context="affine")
    )
    baseline_prediction = predict_split(baseline, env, "tune")
    model, _ = construct_model(
        data,
        env,
        123464,
        architecture=Architecture(ag_context="affine", corum_annotation="real"),
    )
    for key, value in baseline.state_dict().items():
        assert torch.equal(value, model.state_dict()[key]), key
    assert torch.equal(baseline_prediction, predict_split(model, env, "tune"))
    annotation = model.core.corum_annotation
    assert annotation.covered_genes == 1066 and annotation.memberships == 4221
    assert not annotation.incidence[-1].any()
    del baseline, baseline_prediction
    gc.collect()
    torch.cuda.empty_cache()
    optimizer, gain = optimizers(model)
    origin = tensor_sha256(model.shared_decoder.basis)
    model.train()
    rows = torch.arange(128, device="cuda")
    hidden = env.episodes.hide(rows, torch.Generator(device="cuda").manual_seed(18))
    # The baseline graph-to-query projection starts at zero. One update opens
    # that path; the second must deliver a live gradient to complex annotations.
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        gain.zero_grad(set_to_none=True)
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
            torch.isfinite(p.grad).all()
            for p in model.parameters()
            if p.grad is not None
        )
        if step == 1:
            assert (
                annotation.embedding.grad is not None
                and annotation.embedding.grad.abs().max() > 0
            )
        optimizer.step()
        gain.step()
        constrain(model)
        assert tensor_sha256(model.shared_decoder.basis) == origin
        del batch, loss
    assert annotation.embedding.abs().max() > 0
    gc.collect()
    torch.cuda.empty_cache()
    prediction = predict_split(model, env, "tune")
    restored, _ = construct_model(
        data,
        env,
        123464,
        architecture=Architecture(ag_context="affine", corum_annotation="real"),
    )
    restored.load_state_dict(model.state_dict(), strict=True)
    assert torch.equal(
        prediction, predict_split(restored, data.environment(state), "tune")
    )
    import subprocess

    report = dict(
        passed=True,
        source=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        initial_predictions_bitwise_identical=True,
        common_parameters_identical=True,
        annotation_gradient_nonzero=True,
        annotation_updated=True,
        region_messages_zero=True,
        full_data_128_query_gradient=True,
        strict_reload=True,
        seconds=time.monotonic() - tick,
        annotation=dict(
            complex_ids=annotation.complex_ids,
            covered_genes=annotation.covered_genes,
            memberships=annotation.memberships,
            parameters=annotation.embedding.numel(),
        ),
    )
    out = (
        root
        / "archive/reports/direct_mil_gap/regulatory_priors/architecture_cleanup/corum_graph_annotation_20261004_s123464_v2/cuda_gate.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps({k: v for k, v in report.items() if k != "annotation"}), flush=True
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    main()
