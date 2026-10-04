"""Full-data CUDA gate for the Family64-free candidate; no performance claims."""

import argparse
import gc
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from viper.config import MetricConfig
from viper.metrics import MetricContext

from rico.domain.shared_program.architecture import Architecture
from rico.domain.shared_program.archive.biological import (
    MembershipEncoder,
    biological_environment,
    replace_family_dependencies,
)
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
    teacher_terms,
)
from rico.domain.shared_program.training import objective_inputs
from rico.metrics.shared_program_objective import shared_program_objective


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--architecture-json", type=Path)
    args = parser.parse_args()
    selected = (
        json.loads(args.architecture_json.read_text())["architecture"]
        if args.architecture_json
        else {}
    )
    depth = selected.get("propagation_depth", 0)
    settings = {
        k: v
        for k, v in selected.items()
        if k not in ("propagation_depth", "identity_encoder")
    }
    root = args.root
    folder = root / "inputs/shared_program_external"
    tick = time.monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    manifest = read_manifest(folder / "manifest.json")
    results = []
    for mode in ("biological", "biological_shuffled"):
        data = load_response_data(folder / "response_data.pt", manifest)
        state = load_tensor_input("dependency", folder / "dependency.pt", manifest)
        inputs = load_tensor_input(
            "biological_inputs", folder / "biological_inputs.pt", manifest
        )
        pool = ResidentCellPool(
            **load_tensor_input("cell_pool", folder / "cell_pool.pt", manifest)
        )
        with np.load(folder / "tune_truth.npz") as z:
            data.tune_truth = torch.as_tensor(z["historical"], device="cuda")
        # Full 400-epoch control fit is part of the gate. Teacher gets one gradient
        # update only here; real experiments still use 25 initial teacher epochs.
        state = replace_family_dependencies(
            data, state, inputs, seed=123464, shuffled=mode.endswith("shuffled")
        )
        seed_all(123464)
        teacher = CellResponseTeacher(128, 123464)
        teacher.biological = MembershipEncoder(
            state["biological_inputs"], seed=132266, shuffled=mode.endswith("shuffled")
        )
        teacher.register_buffer(
            "biological_fit_rows", data.episodes.roots["fit"].clone()
        )
        fit = data.fit_view(state)
        teacher.eval()
        state["keys"], _ = cell_bank(teacher, fit, pool, "all")
        teacher.train()
        rows = torch.arange(4, device="cuda")
        bags, mask = pool.view(rows.cpu().numpy(), "farthest192")
        parts = teacher_terms(
            teacher, fit, state["keys"], rows, bags, mask, state["anchors"], 1
        )
        sum(parts.values()).backward()
        assert all(
            teacher.biological.messages[k].weight.grad.abs().sum() > 0
            for k in ("gene_family", "go", "corum")
        )
        del teacher, fit, parts, bags, mask
        gc.collect()
        torch.cuda.empty_cache()
        env = data.environment(state)
        architecture = Architecture(**settings, identity_encoder=mode)
        model, meta = construct_model(
            data, env, 123464, propagation_depth=depth, architecture=architecture
        )
        optimizer, gain = optimizers(model)
        origin = tensor_sha256(model.shared_decoder.basis)
        model.train()
        rows = torch.arange(128, device="cuda")
        hidden = env.episodes.hide(rows, torch.Generator(device="cuda").manual_seed(18))
        with (
            biological_environment(model, env, full_graph=True) as current,
            model.core.reuse_evidence(),
        ):
            batch = objective_inputs(
                data,
                model,
                current,
                rows,
                prepare(env.episodes, env.episodes.roots["fit"][rows], hidden),
                hidden,
            )
            loss = compute_objective(batch)
        measured = shared_program_objective(
            MetricContext(config=MetricConfig()), batch=batch.detached()
        )
        assert abs(float(loss.total.detach()) - measured) < 1e-6
        loss.total.backward()
        assert all(
            torch.isfinite(p.grad).all()
            for p in model.parameters()
            if p.grad is not None
        )
        for name in ("gene_family", "go", "corum"):
            assert model.biological.messages[name].weight.grad.abs().sum() > 0
        optimizer.step()
        gain.step()
        constrain(model)
        assert tensor_sha256(model.shared_decoder.basis) == origin
        del batch, loss, current
        gc.collect()
        torch.cuda.empty_cache()
        prediction = predict_split(model, env, "tune")
        restored, _ = construct_model(
            data, env, 123464, propagation_depth=depth, architecture=architecture
        )
        restored.load_state_dict(model.state_dict(), strict=True)
        replay = predict_split(restored, env, "tune")
        assert torch.equal(prediction, replay)
        # Corrupt every retained Family64 slot in the declared response payload.
        # Environment and inference must not read them on the biological path.
        data.identity[:, :64] = float("nan")
        data.episodes.similarity.fill_(float("nan"))
        for template in data.templates.values():
            for pack in template["packs"]:
                if "seed" in pack:
                    pack["seed"].fill_(float("nan"))
        replay = predict_split(restored, data.environment(state), "tune")
        assert torch.equal(prediction, replay)
        results.append(
            dict(
                mode=mode,
                strict_reload=True,
                legacy_poison_invariant=True,
                teacher_membership_gradients=True,
                predictor_membership_gradients=True,
                objective_metric_parity=True,
                fixed_basis=True,
                peak_cuda_bytes=torch.cuda.max_memory_allocated(),
                control_selected_epoch=state["biological_control"]["selected_epoch"],
            )
        )
        print("BIOLOGICAL_CUDA_PASSED", json.dumps(results[-1]), flush=True)
        del (
            data,
            state,
            inputs,
            pool,
            model,
            restored,
            env,
            optimizer,
            gain,
            prediction,
            replay,
        )
        gc.collect()
        torch.cuda.empty_cache()
    out = (
        root
        / "archive/reports/direct_mil_gap/regulatory_priors/architecture_cleanup/biological_cuda_20261003.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    report = dict(
        passed=True,
        source=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip(),
        seconds=time.monotonic() - tick,
        arms=results,
        architecture=selected,
        performance_claim=False,
    )
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
