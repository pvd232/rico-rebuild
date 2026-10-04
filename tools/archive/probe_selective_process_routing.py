"""Capped stages of the prespecified selective process-routing comparison."""

import argparse
import gc
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from check_shared_mechanism_decoder import MechanismActivity, evaluate, j, objective, rg
from diagnose_decoder_pressure import coefficient_query, load_environment
from probe_joint_process_activity import PreparedEpisodes, prepare, sha
from train_fresh_unified import constrain, optimizers, write

from rico.domain.ag_context_route import configure_ag_route
from rico.domain.archive.selective_process_routing import (
    SelectiveProcessRouter,
    segment_sum,
)
from rico.domain.archive.shared_process_programs import (
    ProcessPrograms,
    ProgramSharedDecoder,
)

ROOT = Path("/home/machina/rico-controlstate-stopping-experiment")
PARENT = ROOT / "direct_mil_process_programs/36780362934-1/program_real.pt"
PARENT_SHA = "e459d8550b5bdd8cc486e0a07d3b236e56c74264a66820fce3847626be7c2b00"
ARMS = ("direct", "legacy", "dense", "sparse", "randomized")
ROUTED = ("dense", "sparse", "randomized")
DEPTHS = (2, 4, 8, 12)


def emit(kind, value):
    print("ROUTING_" + kind.upper(), json.dumps(value), flush=True)


def digest_array(x):
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def provenance(a, env):
    record, graph, ctx, _, _, keys, _, truth, _ = env
    return dict(
        revision=os.environ["GITHUB_SHA"],
        run_id=os.environ["GITHUB_RUN_ID"],
        parent_sha256=PARENT_SHA,
        graph_sha256=record["graph_sha256"],
        AG_sha256=sha(a.regulatory_assets / "regulatory_features.npz"),
        upstream=ctx.get("input_references", {}),
        context_hashes=ctx.get("hashes", {}),
        split_sizes={s: len(y) for s, y in truth.items()},
        split_identity_sha256={
            s: hashlib.sha256("\n".join(map(str, ctx["perts"][s])).encode()).hexdigest()
            for s in truth
        },
        truth_sha256={s: sha(j.r.SOURCE / "truth" / f"{s}.npz") for s in truth},
        protocol_sha256=sha(
            Path(__file__).resolve().parents[1]
            / "docs/results/direct_mil_gap/regulatory_priors/process_routing_v1/PROTOCOL.md"
        ),
        teacher_alignment=1.0,
        HOLD_scope="development evidence",
        scope="Six-update joint checkpoint continuation; existing FIT-derived upstream assets reused.",
    )


def setup(a):
    a.run = ROOT / "direct_mil_signed_activity_check/36753890153-1"
    a.graph_run = ROOT / "direct_mil_mechanisms/36715056818-1"
    a.regulatory_assets = (
        ROOT / "direct_mil_regulatory_graph/36673106677-1/regulatory_assets"
    )
    env = load_environment(a, "integration.json")
    ep, keys = env[4:6]
    idx = torch.randperm(
        len(keys),
        device="cuda",
        generator=torch.Generator(device="cuda").manual_seed(142161),
    )[:128]
    monitor = (idx, prepare(ep, ep.roots["fit"][idx]))
    return env, monitor


def load_parent(env):
    _, graph, ctx, fit, ep, *_ = env
    assert sha(PARENT) == PARENT_SHA
    saved = torch.load(PARENT, map_location="cuda", weights_only=True)
    model, cfg = rg.model_for(
        123460,
        "regulatory",
        fit,
        ep,
        64,
        architecture="typed",
        distillation_weight=1.0,
        initial_regulatory_share=0.05,
        execution="resident",
    )
    configure_ag_route(model.core, "context_modulation", 0.1)
    base = MechanismActivity(graph)
    base.execution = "fused"
    base.enabled = True
    model.activity = ProcessPrograms(base, graph, saved["rank"])
    model.shared_decoder = ProgramSharedDecoder(
        ctx["decoder"], len(model.activity.outputs)
    )
    model.shared_decoder.execution = "contracted"
    model.load_state_dict(saved["state_dict"], strict=True)
    if "core_active" in saved:
        model.core.active = saved["core_active"]
    # The parent's mechanism group was built before ProcessPrograms added U/V.
    # Reconstruct that exact ordering before loading its Adam moments.
    program = model.activity
    model.activity = base
    opt, gain_opt = optimizers(model, cfg, "real")
    model.activity = program
    opt.add_param_group(
        dict(
            params=[program.U, program.V],
            lr=0.001,
            multiplier=1.0,
            weight_decay=0.0,
            role="program",
        )
    )
    assert [len(g["params"]) for g in opt.param_groups] == [
        len(g["params"]) for g in saved["optimizer"]["param_groups"]
    ]
    opt.load_state_dict(saved["optimizer"])
    gain_opt.load_state_dict(saved["gain_optimizer"])
    for optimizer in (opt, gain_opt):
        for p, state in optimizer.state.items():
            for name in ("exp_avg", "exp_avg_sq"):
                if name in state:
                    assert state[name].shape == p.shape
    cfg = saved["config"]
    assert cfg.get("alignment", 1.0) == 1.0
    return model, cfg, opt, gain_opt


def audit_optimizer(model, opt, gain_opt):
    named = {id(p): n for n, p in model.named_parameters()}
    ids = []
    groups = []
    for optimizer in (opt, gain_opt):
        for g in optimizer.param_groups:
            ids.extend(id(p) for p in g["params"])
            groups.append(
                dict(
                    role=g.get("role", "gain"),
                    lr=g["lr"],
                    parameters=[named[id(p)] for p in g["params"]],
                    states_present=sum(
                        p in optimizer.state and bool(optimizer.state[p])
                        for p in g["params"]
                    ),
                )
            )
    assert len(ids) == len(set(ids)) and set(ids) == {
        id(p) for p in model.parameters() if p.requires_grad
    }
    assert all(p.is_cuda for p in model.parameters()) and all(
        b.is_cuda for b in model.activity.buffers()
    )
    return dict(groups=groups, missing=0, duplicates=0, intentionally_reset_moments=0)


def new_router(graph, label):
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(819271)
        torch.cuda.manual_seed(819271)
        return SelectiveProcessRouter(
            graph,
            mode="softmax" if label == "dense" else "entmax15",
            randomized=label == "randomized",
        )


def attach(model, opt, graph, label, calibration, depth):
    model.activity.program_depth = (
        0 if label == "direct" else (12 if label == "legacy" else depth)
    )
    if label in ROUTED:
        router = new_router(graph, label)
        router.calibration.fill_(calibration["arms"][label]["scale"])
        model.activity.router = router
        opt.add_param_group(
            dict(
                params=list(router.parameters()),
                lr=0.001,
                multiplier=1.0,
                weight_decay=0.0,
                role="router",
            )
        )


def group_name(name):
    if name.startswith("activity.router."):
        return "router"
    if name in ("activity.U", "activity.V"):
        return name
    if name.startswith("activity.base."):
        return "retained_activity"
    if name.startswith("shared_decoder."):
        return "decoder"
    if any(
        s in name
        for s in (
            "region_encoder",
            "occupancy_encoder",
            "cis_encoder",
            ".context_weight",
        )
    ):
        return "AG_context"
    return "backbone"


def grouped_norms(named, values):
    result = {}
    for (name, _), value in zip(named, values):
        if value is None:
            continue
        group = group_name(name)
        result[group] = result.get(group, 0) + value.detach().square().sum()
    return {name: float(value.sqrt()) for name, value in result.items()}


@torch.no_grad()
def router_geometry(model, rows):
    router = model.activity.router
    base = model.activity.base
    seed = base.process_seed(rows, model.activity.program_seed_nodes)
    route = router.prepare(base, seed)
    state = router.states(
        base, rows, seed, depth=model.activity.program_depth, route=route
    )
    first = router.message(seed.tanh(), route["routed"])
    last = router.message(state, route["routed"])
    sums = segment_sum(route["p"], router.pool, router.n_pools) + route["p0"]
    assert (
        (route["p"] >= 0).all()
        and (route["p0"] >= 0).all()
        and (sums - 1).abs().max() < 1e-5
    )
    assert router.bound(base, route).max() < 0.80001
    nonzero = route["p"] > 1e-8
    return dict(
        queries=len(rows),
        null_mean=float(route["p0"].mean()),
        null_max=float(route["p0"].max()),
        simplex_max_error=float((sums - 1).abs().max()),
        active_edge_fraction=float(nonzero.float().mean()),
        mean_active_edges=float(nonzero.sum(1).float().mean()),
        seeded_queries=int((seed.norm(dim=1) > 1e-8).sum()),
        effective_routed_queries=int((last.norm(dim=1) > 1e-8).sum()),
        state_change_relative_norm=float(
            (state - seed.tanh()).norm() / seed.tanh().norm().clamp_min(1e-20)
        ),
        first_message_RMS=float(first.square().mean().sqrt()),
        last_message_RMS=float(last.square().mean().sqrt()),
        bound_max=float(router.bound(base, route).max()),
        coefficient_max=float(route["b"].abs().max()),
        retained_gain_max=float(route["keep_mass"].max()),
        budget_max=float(route["budget"].max()),
        program_nonzero_queries=int(
            (model.activity.pool_states(state).norm(dim=1) > 1e-8).sum()
        ),
    )


@torch.no_grad()
def calibrate(a, env, monitor):
    model, cfg, opt, gain_opt = load_parent(env)
    _, graph, ctx, fit, ep, keys, shift, truth, offsets = env
    result = dict(
        status="running",
        **provenance(a, env),
        optimizer=audit_optimizer(model, opt, gain_opt),
        arms={},
    )
    reference, _ = evaluate(model, ctx, keys, shift, truth, monitor, offsets)
    expected = json.loads((PARENT.parent / "program_probe.json").read_text())["arms"][
        "program_real"
    ]["after"]
    assert max(abs(reference[k] - expected[k]) for k in reference) < 3e-7
    result["parent_replay"] = reference
    result["parent_replay_verified"] = True
    idx = monitor[0]
    seed = model.activity.base.process_seed(idx, model.activity.program_seed_nodes)
    for label in ROUTED:
        router = new_router(graph, label)
        route = router.prepare(model.activity.base, seed)
        message = router.message(seed.tanh(), route["routed"])
        rms = float(message.square().mean().sqrt())
        assert rms > 1e-12
        result["arms"][label] = dict(
            uncalibrated_first_message_RMS=rms,
            scorer_initial_sha256=j.state_hash(router.named_parameters()),
            graph=router.receipt,
            permutation_sha256=digest_array(router.permutation),
        )
        del router, route, message
    assert len({v["scorer_initial_sha256"] for v in result["arms"].values()}) == 1
    target = min(v["uncalibrated_first_message_RMS"] for v in result["arms"].values())
    result["target_first_message_RMS"] = target
    for label, value in result["arms"].items():
        value["scale"] = target / value["uncalibrated_first_message_RMS"]
    result.update(
        status="complete",
        calibration_scope="Initial first optional message on fixed 128 FIT identities; fixed scalar <=1 thereafter.",
    )
    write(a.out / "calibration.json", result)
    emit("calibration", result)


def depth_check(a, env, monitor):
    calibration = json.loads((a.out / "calibration.json").read_text())
    assert calibration["status"] == "complete"
    _, graph, ctx, fit, ep, keys, shift, truth, offsets = env
    model, cfg, opt, gain_opt = load_parent(env)
    attach(model, opt, graph, a.arm, calibration, 12)
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    result = dict(
        status="running",
        arm=a.arm,
        **provenance(a, env),
        depths={},
        optimizer=audit_optimizer(model, opt, gain_opt),
    )
    idx = monitor[0][:32]
    hidden = j.r.hide_for(
        ep, idx, torch.Generator(device="cuda").manual_seed(130918), cfg
    )
    prepared = PreparedEpisodes(ep, [(idx, hidden)])
    gradients = {}
    snapshots = {}
    predictions = {}
    timings = {}
    model.eval()
    with torch.no_grad():
        coeff, _ = coefficient_query(model, ctx, ep, keys, idx)
        old = model.activity.base(idx)
        base = model.activity.base
        seed = base.process_seed(idx, model.activity.program_seed_nodes)
        route = model.activity.router.prepare(base, seed)

        def observe(k, state):
            if k in DEPTHS:
                snapshots[k] = state.clone()
                field = model.activity.field_from_activities(
                    model.activity.pool_states(state)
                )
                predictions[k] = model.shared_decoder(
                    coeff, torch.cat((old, field[..., None]), -1)
                )

        model.activity.router.states(
            base, idx, seed, depth=12, route=route, observer=observe
        )
        direct = model.activity(idx)
        torch.testing.assert_close(direct[:, :, :-1], old, rtol=2e-6, atol=1e-8)
        result["old_terminal_parity_max"] = float((direct[:, :, :-1] - old).abs().max())
    for depth in DEPTHS:
        model.activity.program_depth = depth
        model.train()
        torch.cuda.manual_seed(343451)
        forward_start = torch.cuda.Event(enable_timing=True)
        forward_end = torch.cuda.Event(enable_timing=True)
        backward_end = torch.cuda.Event(enable_timing=True)
        forward_start.record()
        with model.core.reuse_evidence():
            total, parts = objective(
                model, ctx, fit, keys, idx, prepared, hidden, cfg, shift
            )
        forward_end.record()
        if depth == 12:
            gene_grad = torch.autograd.grad(
                parts["gene_correlation"],
                [p for _, p in named],
                allow_unused=True,
                retain_graph=True,
            )
            result["prediction_loss_gradients"] = grouped_norms(named, gene_grad)
            result["router_parameter_prediction_gradients"] = {
                n: None if g is None else float(g.norm())
                for (n, p), g in zip(named, gene_grad)
                if n.startswith("activity.router.")
            }
            for key in ("router", "activity.U", "activity.V", "AG_context", "backbone"):
                assert result["prediction_loss_gradients"][key] > 0, key
            del gene_grad
        grad = torch.autograd.grad(total, [p for _, p in named], allow_unused=True)
        backward_end.record()
        timings[depth] = (forward_start, forward_end, backward_end)
        gradients[depth] = tuple(g.detach() if g is not None else None for g in grad)
        result["depths"][str(depth)] = dict(
            total_loss=float(total.detach()),
            gene_loss=float(parts["gene_correlation"].detach()),
        )
        del grad, total, parts
    torch.cuda.synchronize()
    for depth in DEPTHS:
        row = result["depths"][str(depth)]
        row["state_relative_error"] = float(
            (snapshots[depth] - snapshots[12]).norm()
            / snapshots[12].norm().clamp_min(1e-20)
        )
        row["prediction_RMS_error_in_FIT_units"] = float(
            (predictions[depth] - predictions[12]).square().mean().sqrt()
            / model.shared_decoder.response_rms
        )
        for scope in ("all", "router"):
            delta = []
            reference = []
            for (name, _), g, ref in zip(named, gradients[depth], gradients[12]):
                if scope == "router" and not name.startswith("activity.router."):
                    continue
                if ref is None:
                    assert g is None
                    continue
                delta.append((g - ref).square().sum())
                reference.append(ref.square().sum())
            row[scope + "_gradient_relative_error"] = float(
                torch.stack(delta).sum().sqrt()
                / torch.stack(reference).sum().sqrt().clamp_min(1e-20)
            )
        start, fwd, bwd = timings[depth]
        row["forward_ms"] = start.elapsed_time(fwd)
        row["backward_ms"] = fwd.elapsed_time(bwd)
        row["adequate"] = (
            row["state_relative_error"] <= 1e-4
            and row["prediction_RMS_error_in_FIT_units"] <= 1e-5
            and row["all_gradient_relative_error"] <= 1e-3
            and row["router_gradient_relative_error"] <= 1e-3
        )
    model.activity.program_depth = 12
    result["FIT_geometry"] = router_geometry(model, monitor[0])
    result.update(
        status="complete",
        peak_allocated_cuda_bytes=torch.cuda.max_memory_allocated(),
        timing_note="Depth12 backward includes an additional deployed gene-loss attribution pass; other depths use one full-objective backward.",
    )
    write(a.out / (a.arm + "_depth.json"), result)
    emit("depth", result)


def ready(a):
    calibration = json.loads((a.out / "calibration.json").read_text())
    checks = {
        label: json.loads((a.out / (label + "_depth.json")).read_text())
        for label in ROUTED
    }
    assert calibration["status"] == "complete" and all(
        v["status"] == "complete" for v in checks.values()
    )
    adequate = [
        k
        for k in DEPTHS
        if all(v["depths"][str(k)]["adequate"] for v in checks.values())
    ]
    assert adequate
    result = dict(
        status="complete",
        depth=min(adequate),
        calibration_sha256=sha(a.out / "calibration.json"),
        depth_check_sha256={
            label: sha(a.out / (label + "_depth.json")) for label in ROUTED
        },
        fixed_before_new_accuracy=True,
        rule="Smallest common FIT-only state/prediction/whole-gradient/router-gradient adequate depth versus12.",
    )
    write(a.out / "ready.json", result)
    emit("ready", result)


@torch.no_grad()
def interventions(model, env, monitor, cache, reference, arrays_out, prefix):
    _, _, ctx, _, _, keys, shift, truth, offsets = env
    result = {}
    program = model.activity
    depth = program.program_depth
    router = program.router
    kinds = ["program_disabled", "propagation_disabled"] + (
        ["optional_disabled"] if router is not None else []
    )
    for kind in kinds:
        if kind == "program_disabled":
            program.program_enabled = False
        elif kind == "propagation_disabled":
            program.program_depth = 0
        else:
            calibration = router.calibration.clone()
            router.calibration.zero_()
        try:
            scores, arrays = evaluate(
                model, ctx, keys, shift, truth, monitor, offsets, cache=cache
            )
        finally:
            program.program_enabled = True
            program.program_depth = depth
            if kind == "optional_disabled":
                router.calibration.copy_(calibration)
        result[kind] = scores
        result[kind + "_prediction_RMS_in_FIT_units"] = {
            s: float(
                (reference[s]["prediction"] - arrays[s]["prediction"])
                .square()
                .mean()
                .sqrt()
                / model.shared_decoder.response_rms
            )
            for s in truth
        }
        if kind == "program_disabled":
            result["max_per_query_program_RMS_in_FIT_units"] = {
                s: float(
                    (reference[s]["prediction"] - arrays[s]["prediction"])
                    .square()
                    .mean(1)
                    .sqrt()
                    .max()
                    / model.shared_decoder.response_rms
                )
                for s in truth
            }
            assert (
                max(result["max_per_query_program_RMS_in_FIT_units"].values()) <= 0.2501
            )
        for s in truth:
            arrays_out[prefix + "_" + kind + "_" + s] = arrays[s]["pd"].cpu().numpy()
    return result


def train(a, env, monitor):
    calibration = json.loads((a.out / "calibration.json").read_text())
    gate = json.loads((a.out / "ready.json").read_text())
    assert (
        gate["status"] == "complete"
        and sha(a.out / "calibration.json") == gate["calibration_sha256"]
    )
    _, graph, ctx, fit, ep, keys, shift, truth, offsets = env
    model, cfg, opt, gain_opt = load_parent(env)
    attach(model, opt, graph, a.arm, calibration, gate["depth"])
    result = dict(
        status="running",
        arm=a.arm,
        **provenance(a, env),
        program_depth=model.activity.program_depth,
        optimizer=audit_optimizer(model, opt, gain_opt),
        ready_sha256=sha(a.out / "ready.json"),
        steps=6,
        batch=128,
        parameter_count=sum(p.numel() for p in model.parameters()),
        initial_router=None
        if model.activity.router is None
        else router_geometry(model, monitor[0]),
    )
    arrays_out = {}
    cache = {}
    result["initial"], initial = evaluate(
        model, ctx, keys, shift, truth, monitor, offsets, cache=cache
    )
    for s in truth:
        arrays_out["initial_" + s] = initial[s]["pd"].cpu().numpy()
    result["initial_interventions"] = interventions(
        model, env, monitor, cache, initial, arrays_out, "initial"
    )
    del initial, cache
    write(a.out / (a.arm + ".json"), result)
    emit(
        "initial",
        dict(arm=a.arm, scores=result["initial"], depth=result["program_depth"]),
    )
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    before = [p.detach().clone() for _, p in named]
    for group in opt.param_groups:
        group["lr"] = (
            0.001 if group.get("role") in ("program", "router") else 0.0003
        ) * group.get("multiplier", 1.0)
    gain_opt.param_groups[0]["lr"] = 0.015
    order = torch.randperm(
        len(keys),
        device="cuda",
        generator=torch.Generator(device="cuda").manual_seed(123507),
    )[:768]
    hiding = torch.Generator(device="cuda").manual_seed(130918)
    torch.cuda.manual_seed(343451)
    model.train()
    streams = []
    norms = []
    losses = []
    bounds = []
    events = []
    gain_sum = torch.zeros_like(model.shared_decoder.activity_gain)
    started = time.perf_counter()
    for step, batch in enumerate(order.split(128)):
        hidden = j.r.hide_for(ep, batch, hiding, cfg)
        streams.append((batch, hidden))
        prepared = PreparedEpisodes(ep, [(batch, hidden)])
        start = torch.cuda.Event(enable_timing=True)
        fwd = torch.cuda.Event(enable_timing=True)
        bwd = torch.cuda.Event(enable_timing=True)
        start.record()
        with model.core.reuse_evidence():
            total, parts = objective(
                model, ctx, fit, keys, batch, prepared, hidden, cfg, shift
            )
        fwd.record()
        if step == 0:
            grad = torch.autograd.grad(
                parts["gene_correlation"],
                [p for _, p in named],
                allow_unused=True,
                retain_graph=True,
            )
            result["prediction_loss_gradients"] = grouped_norms(named, grad)
            for key in ("activity.U", "activity.V", "AG_context", "backbone") + (
                ("router",) if a.arm in ROUTED else ()
            ):
                assert result["prediction_loss_gradients"][key] > 0, key
            del grad
        opt.zero_grad(set_to_none=True)
        gain_opt.zero_grad(set_to_none=True)
        total.backward()
        bwd.record()
        events.append((start, fwd, bwd))
        gain_sum.add_(
            model.shared_decoder.activity_gain.grad.detach(), alpha=len(batch)
        )
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 5.0, error_if_nonfinite=False
        )
        torch._assert_async(torch.isfinite(norm), "Nonfinite gradient")
        norms.append(norm.detach())
        loss_names = ["total", *parts]
        losses.append(
            torch.stack([total.detach(), *(value.detach() for value in parts.values())])
        )
        opt.step()
        constrain(model, "real")
        model.activity.constrain()
        if a.arm in ROUTED:
            router = model.activity.router
            _, _, budget, mass = router.coefficients(model.activity.base)
            absolute = mass + mass.new_zeros(router.n_states).index_add(
                0, router.pool_target, budget
            )
            bound = (
                0.8
                * model.activity.base.propagation_logit.sigmoid()
                * (absolute + router.component_budget).max()
            )
            torch._assert_async(
                bound < 0.80001, "Combined routed stability bound failed"
            )
            bounds.append(bound.detach())
        del total, parts, prepared
    model.shared_decoder.activity_gain.grad = gain_sum / len(order)
    gain_opt.step()
    constrain(model, "real")
    model.activity.constrain()
    torch.cuda.synchronize()
    result["training_seconds"] = time.perf_counter() - started
    result["full_objective_timing_ms"] = [
        dict(forward=s.elapsed_time(f), backward=f.elapsed_time(b))
        for s, f, b in events
    ]
    result["timing_note"] = (
        "First backward includes an extra prediction-gradient attribution pass."
    )
    result["loss_names"] = loss_names
    result["loss_curve"] = torch.stack(losses).cpu().tolist()
    norm = torch.stack(norms)
    result["max_gradient_norm"] = float(norm.max())
    result["clipped_steps"] = int((norm > 5).sum())
    result["stability_bound_after_updates"] = [float(v) for v in bounds]
    result["parameter_update_norms"] = grouped_norms(
        named, [p.detach() - value for (_, p), value in zip(named, before)]
    )
    for key in ("activity.U", "activity.V", "AG_context", "backbone") + (
        ("router",) if a.arm in ROUTED else ()
    ):
        assert result["parameter_update_norms"][key] > 0, key
    stream = hashlib.sha256()
    for batch, hidden in streams:
        stream.update(batch.cpu().numpy().tobytes())
        stream.update(hidden.cpu().numpy().tobytes())
    result["stream_sha256"] = stream.hexdigest()
    checkpoint = a.out / (a.arm + ".pt")
    torch.save(
        dict(
            state_dict=j.stage.cpu(model.state_dict()),
            optimizer=j.stage.cpu(opt.state_dict()),
            gain_optimizer=j.stage.cpu(gain_opt.state_dict()),
            config=cfg,
            rank=model.activity.U.shape[1],
            arm=a.arm,
            parent_sha256=PARENT_SHA,
            program_depth=model.activity.program_depth,
            calibration=calibration,
            graph_sha256=result["graph_sha256"],
            code_revision=os.environ["GITHUB_SHA"],
            core_active=model.core.active,
            steps=6,
        ),
        checkpoint,
    )
    result["checkpoint_sha256"] = sha(checkpoint)
    result["status"] = "trained"
    write(a.out / (a.arm + ".json"), result)
    cache = {}
    result["after"], after = evaluate(
        model, ctx, keys, shift, truth, monitor, offsets, cache=cache
    )
    for s in truth:
        arrays_out["after_" + s] = after[s]["pd"].cpu().numpy()
    result["interventions"] = interventions(
        model, env, monitor, cache, after, arrays_out, "after"
    )
    if a.arm in ROUTED:
        result["final_router"] = {}
        for split in truth:
            rows = (
                monitor[0]
                if split == "fit"
                else torch.arange(len(truth[split]), device="cuda") + offsets[split]
            )
            # All TUNE/HOLD identities; FIT is the declared 128-identity monitor.
            result["final_router"][split] = [
                router_geometry(model, batch) for batch in rows.split(128)
            ]
    result.update(
        status="complete",
        peak_allocated_cuda_bytes=torch.cuda.max_memory_allocated(),
        decoder_geometry=model.shared_decoder.geometry(),
    )
    np.savez_compressed(a.out / (a.arm + "_scores.npz"), **arrays_out)
    write(a.out / (a.arm + ".json"), result)
    emit("arm", result)


@torch.no_grad()
def replay(a, env, monitor):
    calibration = json.loads((a.out / "calibration.json").read_text())
    gate = json.loads((a.out / "ready.json").read_text())
    _, graph, ctx, fit, ep, keys, shift, truth, offsets = env
    result = {}
    for label in ARMS:
        record = json.loads((a.out / (label + ".json")).read_text())
        assert record["status"] == "complete"
        path = a.out / (label + ".pt")
        assert sha(path) == record["checkpoint_sha256"]
        model, cfg, opt, gain_opt = load_parent(env)
        attach(model, opt, graph, label, calibration, gate["depth"])
        saved = torch.load(path, map_location="cuda", weights_only=True)
        model.load_state_dict(saved["state_dict"], strict=True)
        model.core.active = saved["core_active"]
        assert model.activity.program_depth == saved["program_depth"]
        scores, arrays = evaluate(model, ctx, keys, shift, truth, monitor, offsets)
        error = max(abs(scores[s] - record["after"][s]) for s in scores)
        assert error < 3e-7
        stored = np.load(a.out / (label + "_scores.npz"))
        per_identity_error = max(
            float(np.max(np.abs(arrays[s]["pd"].cpu().numpy() - stored["after_" + s])))
            for s in truth
        )
        assert per_identity_error < 3e-6
        result[label] = dict(
            scores=scores,
            max_score_error=error,
            max_identity_error=per_identity_error,
            checkpoint_sha256=record["checkpoint_sha256"],
        )
        del model, opt, gain_opt, saved, arrays
        gc.collect()
        torch.cuda.empty_cache()
    write(a.out / "replay.json", dict(status="complete", arms=result))
    emit("replay", result)


def finalize(a):
    arms = {
        label: json.loads((a.out / (label + ".json")).read_text()) for label in ARMS
    }
    assert all(v["status"] == "complete" for v in arms.values())
    assert len({v["stream_sha256"] for v in arms.values()}) == 1
    replayed = json.loads((a.out / "replay.json").read_text())
    assert replayed["status"] == "complete"
    scores = {label: dict(np.load(a.out / (label + "_scores.npz"))) for label in ARMS}
    paired = {}
    for left, right in (
        ("dense", "direct"),
        ("sparse", "dense"),
        ("sparse", "direct"),
        ("sparse", "randomized"),
        ("dense", "legacy"),
        ("sparse", "legacy"),
    ):
        paired[left + "_minus_" + right] = {}
        for split in ("tune", "hold"):
            delta = (
                scores[left]["after_" + split] - scores[right]["after_" + split]
            ).astype(np.float64)
            rng = np.random.default_rng(889101)
            indices = rng.integers(len(delta), size=(2000, len(delta)))
            paired[left + "_minus_" + right][split] = dict(
                mean=float(delta.mean()),
                conditional_identity_bootstrap_CI95=np.quantile(
                    delta[indices].mean(1), [0.025, 0.975]
                ).tolist(),
                improved_identities=int((delta > 0).sum()),
                identities=len(delta),
            )
    result = dict(
        status="complete",
        revision=os.environ["GITHUB_SHA"],
        run_id=os.environ["GITHUB_RUN_ID"],
        parent_sha256=PARENT_SHA,
        ready=json.loads((a.out / "ready.json").read_text()),
        arms={
            label: {
                key: value[key]
                for key in (
                    "initial",
                    "after",
                    "interventions",
                    "checkpoint_sha256",
                    "training_seconds",
                    "peak_allocated_cuda_bytes",
                    "prediction_loss_gradients",
                    "parameter_update_norms",
                    "stream_sha256",
                    "program_depth",
                )
            }
            for label, value in arms.items()
        },
        paired=paired,
        interpretation="Fixed six-update screen, one parent/seed. Intervals conditional on identities; HOLD development evidence. All learned modules trained jointly; upstream learned inputs reused.",
        replay_sha256=sha(a.out / "replay.json"),
    )
    write(a.out / "comparison.json", result)
    emit("comparison", result)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--stage",
        choices=("calibrate", "depth", "ready", "train", "replay", "finalize"),
        required=True,
    )
    p.add_argument("--arm", choices=ARMS)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    if a.stage == "ready":
        ready(a)
    elif a.stage == "finalize":
        finalize(a)
    else:
        env, monitor = setup(a)
        if a.stage == "calibrate":
            calibrate(a, env, monitor)
        elif a.stage == "depth":
            assert a.arm in ROUTED
            depth_check(a, env, monitor)
        elif a.stage == "train":
            assert a.arm in ARMS
            train(a, env, monitor)
        else:
            replay(a, env, monitor)
    emit(
        "stage_time",
        dict(stage=a.stage, arm=a.arm, seconds=time.perf_counter() - started),
    )


if __name__ == "__main__":
    main()
