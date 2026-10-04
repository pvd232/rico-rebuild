"""Capped FIT-only stages for sparse routing's readout and support gate."""

import argparse
import gc
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from check_shared_mechanism_decoder import j, mechanisms, objective
from diagnose_decoder_pressure import coefficient_query, load_environment
from probe_joint_process_activity import PreparedEpisodes, prepare, sha
from probe_selective_process_routing import (
    PARENT,
    PARENT_SHA,
    ROOT,
    audit_optimizer,
    digest_array,
    load_parent,
)
from probe_shared_process_programs import calibrate_gain
from train_fresh_unified import constrain, write

from rico.domain.archive.connected_routing_readout import (
    CalibratedSelectiveRouter,
    ConnectedProgramDecoder,
    ConnectedRoutingReadout,
)
from rico.domain.archive.selective_process_routing import compile_features, segment_sum
from rico.domain.archive.shared_process_programs import replace_optimizer_parameter

DEPTHS = (2, 4, 8, 12)


def setup(a):
    a.run = ROOT / "direct_mil_signed_activity_check/36753890153-1"
    a.graph_run = ROOT / "direct_mil_mechanisms/36715056818-1"
    a.regulatory_assets = (
        ROOT / "direct_mil_regulatory_graph/36673106677-1/regulatory_assets"
    )
    env = load_environment(a, "integration.json", truth_splits=("fit",))
    assert tuple(env[7]) == ("fit",)
    idx = torch.randperm(
        len(env[5]),
        device="cuda",
        generator=torch.Generator(device="cuda").manual_seed(142161),
    )[:128]
    return env, idx


def metadata(a, env):
    return dict(
        revision=os.environ["GITHUB_SHA"],
        run_id=os.environ["GITHUB_RUN_ID"],
        parent_sha256=PARENT_SHA,
        graph_sha256=sha(a.graph_run / "mechanism_graph.npz"),
        AG_sha256=sha(a.regulatory_assets / "regulatory_features.npz"),
        FIT_truth_sha256=sha(j.r.SOURCE / "truth/fit.npz"),
        FIT_identity_sha256=hashlib.sha256(
            "\n".join(map(str, env[2]["perts"]["fit"])).encode()
        ).hexdigest(),
        protocol_sha256=sha(
            Path(__file__).resolve().parents[1]
            / "docs/results/direct_mil_gap/regulatory_priors/process_routing_v2/PROTOCOL.md"
        ),
        upstream=env[2].get("input_references", {}),
        context_hashes=env[2].get("hashes", {}),
        outcome_splits=["fit"],
        teacher_alignment=1.0,
        environment=dict(
            torch=torch.__version__,
            cuda=torch.version.cuda,
            GPU=torch.cuda.get_device_name(),
        ),
    )


def construct(env):
    model, cfg, opt, gain = load_parent(env)
    p = model.activity
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(819271)
        torch.cuda.manual_seed(819271)
        router = CalibratedSelectiveRouter(env[1], mode="entmax15")
    p.connected_readout = ConnectedRoutingReadout(router, p.U.shape[1])
    p.outputs = (*p.outputs, "optional_transmission_program")
    old = model.shared_decoder
    new = ConnectedProgramDecoder.expand(old)
    for name, parameter in old.named_parameters():
        replace_optimizer_parameter(
            gain if name == "activity_gain" else opt,
            parameter,
            dict(new.named_parameters())[name],
        )
    model.shared_decoder = new
    opt.add_param_group(
        dict(
            params=[p.connected_readout.W],
            lr=0.001,
            multiplier=1.0,
            weight_decay=0.0,
            role="program",
        )
    )
    opt.add_param_group(
        dict(
            params=list(router.parameters()),
            lr=0.001,
            multiplier=1.0,
            weight_decay=0.0,
            role="router",
        )
    )
    return model, cfg, opt, gain


def save_model(path, model, cfg, opt, gain, steps):
    torch.save(
        dict(
            state_dict=j.stage.cpu(model.state_dict()),
            optimizer=j.stage.cpu(opt.state_dict()),
            gain_optimizer=j.stage.cpu(gain.state_dict()),
            config=cfg,
            core_active=model.core.active,
            steps=steps,
            depth=model.activity.connected_readout.depth,
            parent_sha256=PARENT_SHA,
            code_revision=os.environ["GITHUB_SHA"],
        ),
        path,
    )
    return sha(path)


def restore(a, env, name):
    model, cfg, opt, gain = construct(env)
    path = a.out / (name + ".pt")
    receipt = json.loads(
        (
            a.out / ("initialize.json" if name == "initialized" else "train.json")
        ).read_text()
    )
    assert sha(path) == receipt["checkpoint_sha256"]
    saved = torch.load(path, map_location="cuda", weights_only=True)
    assert saved["parent_sha256"] == PARENT_SHA
    model.load_state_dict(saved["state_dict"], strict=True)
    opt.load_state_dict(saved["optimizer"])
    gain.load_state_dict(saved["gain_optimizer"])
    model.core.active = saved["core_active"]
    model.activity.connected_readout.depth = saved["depth"]
    return model, saved["config"], opt, gain


def group(name):
    if name.startswith("activity.connected_readout.router."):
        return "router"
    if name == "activity.connected_readout.W":
        return "W"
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


def norms(named, values):
    sums = {}
    for (name, _), value in zip(named, values):
        if value is not None:
            sums[group(name)] = sums.get(group(name), 0) + value.detach().square().sum()
    return {k: float(v.sqrt()) for k, v in sums.items()}


@torch.no_grad()
def dense_potential(c, base, rows, seed):
    router = c.router
    mode = router.mode
    beta = router.inverse_temperature.clone()
    try:
        router.mode = "softmax"
        router.inverse_temperature.fill_(1.0)
        route = router.prepare(base, seed)
        state = router.states(base, rows, seed, route=route, depth=12)
        delta = c.contrast(base, rows, seed, route=route, depth=12)
    finally:
        router.mode = mode
        router.inverse_temperature.copy_(beta)
    count = torch.bincount(router.pool, minlength=router.n_pools)
    candidate = (state[:, router.source].abs() > 1e-8) & (count[router.pool] > 1)
    return candidate, delta, state, route


@torch.no_grad()
def calibrate(a, env, idx):
    model, cfg, opt, gain = construct(env)
    p = model.activity
    b = p.base
    c = p.connected_readout
    r = c.router
    seed = b.process_seed(idx, p.program_seed_nodes)
    logits = r.edge_logits(seed)
    maximum = logits.new_full((len(idx), r.n_pools), -torch.inf)
    maximum.scatter_reduce_(1, r.pool[None].expand(len(idx), -1), logits, reduce="amax")
    r.pool_reference.copy_(maximum.mean(0))
    candidate, potential, _, _ = dense_potential(c, b, idx, seed)
    assert candidate.any()

    def support(beta):
        r.inverse_temperature.fill_(beta)
        prob, _ = r.probabilities(seed)
        return float(((prob > 1e-8) & candidate).sum() / candidate.sum())

    trace = []
    lo = 0.0
    hi = 1.0
    fraction = support(hi)
    trace.append([hi, fraction])
    while fraction > 0.5 and hi < 4096:
        lo = hi
        hi *= 2
        fraction = support(hi)
        trace.append([hi, fraction])
    assert fraction <= 0.5, (
        "FIT active-source sparsity target unattainable by beta=4096"
    )
    for _ in range(10):
        mid = (lo + hi) / 2
        fraction = support(mid)
        if fraction > 0.5:
            lo = mid
        else:
            hi = mid
    fraction = support(hi)
    result = dict(
        beta=hi,
        calibration_active_fraction=fraction,
        candidate_pairs=int(candidate.sum()),
        calibration_identities=idx.cpu().tolist(),
        doubling_trace=trace,
        router_graph=r.receipt,
        reference_sha256=digest_array(r.pool_reference),
        permutation_sha256=digest_array(r.permutation),
    )
    rows = torch.arange(len(env[5]), device="cuda")
    deltas = []
    for batch in rows.split(64):
        seed = b.process_seed(batch, p.program_seed_nodes)
        deltas.append(c.contrast(b, batch, seed))
    delta = torch.cat(deltas)
    assert torch.isfinite(delta).all()
    path = a.out / "FIT_contrast.pt"
    torch.save(delta.cpu(), path)
    torch.save(r.state_dict(), a.out / "router_calibration.pt")
    result.update(
        FIT_contrast_sha256=sha(path),
        FIT_contrast_shape=list(delta.shape),
        FIT_contrast_nonzero=int((delta.norm(dim=1) > 1e-8).sum()),
        router_sha256=sha(a.out / "router_calibration.pt"),
    )
    return result


@torch.no_grad()
def initialize(a, env, idx):
    model, cfg, opt, gain = construct(env)
    p = model.activity
    c = p.connected_readout
    record = json.loads((a.out / "calibrate.json").read_text())
    assert sha(a.out / "router_calibration.pt") == record["router_sha256"]
    assert sha(a.out / "FIT_contrast.pt") == record["FIT_contrast_sha256"]
    assert record["parent_sha256"] == PARENT_SHA
    c.router.load_state_dict(
        torch.load(
            a.out / "router_calibration.pt", map_location="cuda", weights_only=True
        )
    )
    delta = torch.load(
        a.out / "FIT_contrast.pt", map_location="cuda", weights_only=True
    )
    norms_ = delta.norm(dim=1)
    active = norms_ > 1e-8
    assert active.any()
    c.input_scale.copy_(norms_[active].median())
    x = delta / c.input_scale
    gram = x @ x.T
    lam = 0.01 * len(x)
    chol = torch.linalg.cholesky(gram + lam * torch.eye(len(x), device="cuda"))
    w = x.T @ torch.cholesky_solve(env[7]["fit"].float() @ p.V, chol)
    supported = x.abs().amax(0) > 1e-8
    kinds = torch.as_tensor(compile_features(env[1])[1], device="cuda")
    fallbacks = {}
    for kind in range(5):
        available = supported & (kinds == kind)
        missing = ~supported & (kinds == kind)
        if available.any():
            w[missing] = w[available].mean(0)
        fallbacks[str(kind)] = dict(
            supported=int(available.sum()),
            fallback=int(missing.sum()),
            zero_fallback=not bool(available.any()),
        )
    norm = torch.linalg.eigvalsh(w.T @ w)[-1].clamp_min(1e-20).sqrt()
    c.W.copy_(w / norm)
    raw = (x @ c.W) @ p.V.T
    rms = raw.square().mean(1).sqrt()
    active = rms > 1e-12
    c.field_scale.copy_(rms[active].median().clamp_min(1e-12))
    del delta, x, gram, chol, w, raw
    _, _, ctx, _, ep, keys, shift, truth, _ = env
    model.eval()
    coeff, _ = coefficient_query(model, ctx, ep, keys, idx)
    activity = mechanisms(model, idx)
    initial = model.shared_decoder(coeff, activity)
    parent, _, po, pg = load_parent(env)
    parent.eval()
    old = mechanisms(parent, idx)
    expected = parent.shared_decoder(coeff, old)
    # Separate CUDA scatter reductions differ by a few float32 ulps. Record
    # the actual error; do not require bitwise equality for reconstructed runs.
    torch.testing.assert_close(activity[:, :, :-1], old, rtol=2e-6, atol=1e-7)
    torch.testing.assert_close(initial, expected, rtol=2e-6, atol=1e-7)
    parent_pd = float(
        j.r.row_pd(expected + shift["fit"][idx], truth["fit"][idx]).mean()
    )
    expected_pd = json.loads((PARENT.parent / "program_probe.json").read_text())[
        "arms"
    ]["program_real"]["after"]["fit_PD"]
    assert abs(parent_pd - expected_pd) < 3e-7
    result = dict(
        parent_FIT_PD=parent_pd,
        parent_replay_max_error=float((initial - expected).abs().max()),
        old_channels_max_error=float((activity[:, :, :-1] - old).abs().max()),
        input_scale=float(c.input_scale),
        field_scale=float(c.field_scale),
        W_operator_norm_before_normalizing=float(norm),
        fallbacks=fallbacks,
        added_W_parameters=c.W.numel(),
        added_scorer_parameters=sum(v.numel() for v in c.router.parameters()),
        FIT_nonzero_fields=int(active.sum()),
    )
    del parent, po, pg, old, expected
    gc.collect()
    torch.cuda.empty_cache()
    result["gain_calibration"] = calibrate_gain(model, coeff, activity)
    result["optimizer"] = audit_optimizer(model, opt, gain)
    result["checkpoint_sha256"] = save_model(
        a.out / "initialized.pt", model, cfg, opt, gain, 0
    )
    return result


@torch.no_grad()
def audit(a, env, idx):
    model, cfg, opt, gain = restore(a, env, a.checkpoint)
    model.eval()
    p = model.activity
    b = p.base
    c = p.connected_readout
    r = c.router
    _, graph, ctx, fit, ep, keys, shift, truth, _ = env
    rows = torch.arange(len(keys), device="cuda")
    summary = []
    by_relation = []
    arrays = {
        k: []
        for k in (
            "connected",
            "optional_disabled",
            "softmax_fixed_readout",
            "permuted_fixed_readout",
        )
    }
    pred_stats = []
    max_error = 0.0
    max_bound = 0.0
    null_error = 0.0
    projection_norm = ((c.W @ (p.V.T @ p.V)) * c.W).sum(1).clamp_min(0).sqrt()
    direct_access = projection_norm[r.target] > 1e-12
    for batch in rows.split(64):
        seed = b.process_seed(batch, p.program_seed_nodes)
        route = r.prepare(b, seed)
        delta = c.contrast(b, batch, seed, route=route)
        field = c.field_from_contrast(delta, p.V)
        candidate, dense_delta, potential, _ = dense_potential(c, b, batch, seed)
        state = r.states(b, batch, seed, route=route, depth=c.depth)
        message = r.message(state, route["routed"])
        exact = route["p"] == 0
        positive = route["p"] > 1e-8
        check = segment_sum(route["p"], r.pool, r.n_pools) + route["p0"]
        max_error = max(max_error, float((check - 1).abs().max()))
        max_bound = max(max_bound, float(r.bound(b, route).max()))
        assert (
            (route["p"] >= 0).all()
            and (route["p0"] >= 0).all()
            and torch.isfinite(delta).all()
        )
        summary.append(
            torch.stack(
                (
                    exact.sum(),
                    (~positive).sum(),
                    candidate.sum(),
                    (candidate & exact).sum(),
                    (candidate & positive).sum(),
                    (dense_delta.norm(dim=1) > 1e-8).sum(),
                    (delta.norm(dim=1) > 1e-8).sum(),
                    (message.norm(dim=1) > 1e-8).sum(),
                    route["p0"].sum(),
                    (route["p0"] >= 1 - 1e-7).sum(),
                    delta.square().sum(),
                    message.square().sum(),
                    (
                        (dense_delta.norm(dim=1) > 1e-8) & (delta.norm(dim=1) > 1e-8)
                    ).sum(),
                )
            ).double()
        )
        weight = (
            potential[:, r.source].abs()
            * route["b"].abs()[None]
            * route["budget"][r.pool][None]
        )
        relation = torch.stack(
            (
                candidate.sum(0),
                (candidate & exact).sum(0),
                exact.sum(0),
                weight.sum(0),
                (weight * exact).sum(0),
                (state[:, r.source] * route["routed"]).abs().sum(0),
            ),
            1,
        ).double()
        by_relation.append(
            relation.new_zeros((len(r.names), 6)).index_add(0, r.role, relation)
        )
        co, _ = coefficient_query(model, ctx, ep, keys, batch)
        old = torch.cat((b(batch), p.field(batch)[:, :, None]), -1)
        joined = torch.cat((old, field[:, :, None]), -1)
        full = model.shared_decoder(co, joined)
        joined[:, :, -1] = 0
        off = model.shared_decoder(co, joined)
        diff = (full - off).square().mean(
            1
        ) / model.shared_decoder.response_rms.square()
        pred_stats.append(torch.stack((diff.sum(), diff.max(), (diff > 1e-12).sum())))
        arrays["connected"].append(
            j.r.row_pd(full + shift["fit"][batch], truth["fit"][batch])
        )
        arrays["optional_disabled"].append(
            j.r.row_pd(off + shift["fit"][batch], truth["fit"][batch])
        )
        for label, mode, randomized in (
            ("softmax_fixed_readout", "softmax", False),
            ("permuted_fixed_readout", "entmax15", True),
        ):
            r.mode = mode
            r.randomized = randomized
            other = c(b, batch, seed, p.V)
            joined[:, :, -1] = other
            pred = model.shared_decoder(co, joined)
            arrays[label].append(
                j.r.row_pd(pred + shift["fit"][batch], truth["fit"][batch])
            )
        r.mode = "entmax15"
        r.randomized = False
        if int(batch[0]) == 0:
            null_route = dict(route, routed=torch.zeros_like(route["routed"]))
            null_error = float(
                c.field_from_contrast(c.contrast(b, batch, seed, route=null_route), p.V)
                .abs()
                .max()
            )
    v = torch.stack(summary).sum(0).cpu().tolist()
    rel = torch.stack(by_relation).sum(0).cpu().tolist()
    ps = torch.stack(pred_stats)
    result = dict(
        checkpoint=a.checkpoint,
        checkpoint_sha256=sha(a.out / (a.checkpoint + ".pt")),
        FIT_identities=len(rows),
        depth=c.depth,
        beta=float(r.inverse_temperature),
        all_query_edge_pairs=len(rows) * r.n_edges,
        exact_zero_pairs=int(v[0]),
        active_edge_fraction=1 - v[1] / (len(rows) * r.n_edges),
        active_source_multi_edge_pairs=int(v[2]),
        exact_zero_active_source_pairs=int(v[3]),
        active_source_pruned_fraction=v[3] / max(v[2], 1),
        dense_optional_coverage=int(v[5]),
        sparse_optional_coverage=int(v[6]),
        dense_identities_retained=int(v[12]),
        coverage_count_ratio=v[6] / max(v[5], 1),
        coverage_ratio=v[12] / max(v[5], 1),
        nonzero_message_queries=int(v[7]),
        null_mean=v[8] / (len(rows) * r.n_pools),
        all_null_pool_pairs=int(v[9]),
        contrast_RMS=(v[10] / (len(rows) * b.n_states)) ** 0.5,
        message_RMS=(v[11] / (len(rows) * b.n_states)) ** 0.5,
        simplex_max_error=max_error,
        contraction_bound_max=max_bound,
        null_limit_max_error=null_error,
        direct_readout_access_edges=int(direct_access.sum()),
        optional_edges=r.n_edges,
        relation_metrics={
            name: dict(
                active_source_pairs=int(vals[0]),
                pruned_active_source_pairs=int(vals[1]),
                all_zero_pairs=int(vals[2]),
                potential_absolute_message_mass=vals[3],
                pruned_potential_absolute_mass=vals[4],
                actual_absolute_message_mass=vals[5],
                edges=int((r.role == i).sum()),
                direct_readout_edges=int(((r.role == i) & direct_access).sum()),
            )
            for i, (name, vals) in enumerate(zip(r.names, rel))
            if (r.role == i).any()
        },
        prediction_RMS_in_FIT_units=float((ps[:, 0].sum() / len(rows)).sqrt()),
        max_query_prediction_RMS_in_FIT_units=float(ps[:, 1].max().sqrt()),
        nonzero_prediction_influence_queries=int(ps[:, 2].sum()),
    )
    arrays = {k: torch.cat(v).cpu().numpy() for k, v in arrays.items()}
    result["FIT_PD"] = {k: float(v.mean()) for k, v in arrays.items()}
    result["acceptance"] = dict(
        meaningful_sparsity=result["active_source_pruned_fraction"] >= 0.25,
        coverage=result["coverage_ratio"] >= 0.9,
        prediction_influence=result["prediction_RMS_in_FIT_units"] >= 0.01,
        bounded_influence=result["max_query_prediction_RMS_in_FIT_units"] <= 0.2501,
        simplex=max_error <= 1e-5,
        contraction=max_bound < 0.8,
        null_suppression=null_error == 0,
        readout_access=result["direct_readout_access_edges"] == r.n_edges,
    )
    result["accepted"] = all(result["acceptance"].values())
    np.savez_compressed(a.out / (a.checkpoint + "_FIT_scores.npz"), **arrays)
    return result


def depth_check(a, env, monitor):
    model, cfg, opt, gain = restore(a, env, a.checkpoint)
    c = model.activity.connected_readout
    _, _, ctx, fit, ep, keys, shift, truth, _ = env
    idx = monitor[:32]
    hidden = j.r.hide_for(
        ep, idx, torch.Generator(device="cuda").manual_seed(130918), cfg
    )
    prepared = PreparedEpisodes(ep, [(idx, hidden)])
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    gradients = {}
    states = {}
    preds = {}
    timings = {}
    result = dict(depths={})
    model.eval()
    with torch.no_grad():
        co, _ = coefficient_query(model, ctx, ep, keys, idx)
        p = model.activity
        b = p.base
        seed = b.process_seed(idx, p.program_seed_nodes)
        route = c.router.prepare(b, seed)
        old = torch.cat((b(idx), p.field(idx)[:, :, None]), -1)
        for d in DEPTHS:
            states[d] = c.contrast(b, idx, seed, route=route, depth=d)
            field = c.field_from_contrast(states[d], p.V)
            preds[d] = model.shared_decoder(co, torch.cat((old, field[:, :, None]), -1))
    for d in DEPTHS:
        c.depth = d
        model.train()
        torch.cuda.manual_seed(343451)
        start = torch.cuda.Event(enable_timing=True)
        fwd = torch.cuda.Event(enable_timing=True)
        bwd = torch.cuda.Event(enable_timing=True)
        start.record()
        with model.core.reuse_evidence():
            total, parts = objective(
                model, ctx, fit, keys, idx, prepared, hidden, cfg, shift
            )
        fwd.record()
        if d == 12:
            gene = torch.autograd.grad(
                parts["gene_correlation"],
                [p for _, p in named],
                allow_unused=True,
                retain_graph=True,
            )
            result["prediction_gradients"] = norms(named, gene)
            result["scorer_prediction_gradients"] = {
                n: None if g is None else float(g.norm())
                for (n, p), g in zip(named, gene)
                if group(n) == "router"
            }
            del gene
        gradients[d] = torch.autograd.grad(
            total, [p for _, p in named], allow_unused=True
        )
        bwd.record()
        timings[d] = (start, fwd, bwd)
        result["depths"][str(d)] = dict(
            total_loss=float(total.detach()),
            gene_loss=float(parts["gene_correlation"].detach()),
        )
        del total, parts
    torch.cuda.synchronize()
    for d in DEPTHS:
        row = result["depths"][str(d)]
        row["contrast_relative_error"] = float(
            (states[d] - states[12]).norm() / states[12].norm().clamp_min(1e-20)
        )
        row["prediction_RMS_error_in_FIT_units"] = float(
            (preds[d] - preds[12]).square().mean().sqrt()
            / model.shared_decoder.response_rms
        )
        for scope in ("all", "router"):
            delta = []
            ref = []
            for (name, _), v, w in zip(named, gradients[d], gradients[12]):
                if scope == "router" and group(name) != "router":
                    continue
                if w is None:
                    assert v is None
                    continue
                delta.append((v - w).square().sum())
                ref.append(w.square().sum())
            row[scope + "_gradient_relative_error"] = float(
                torch.stack(delta).sum().sqrt()
                / torch.stack(ref).sum().sqrt().clamp_min(1e-20)
            )
        start, fwd, bwd = timings[d]
        row.update(
            forward_ms=start.elapsed_time(fwd), backward_ms=fwd.elapsed_time(bwd)
        )
        row["adequate"] = (
            row["contrast_relative_error"] <= 1e-4
            and row["prediction_RMS_error_in_FIT_units"] <= 1e-5
            and row["all_gradient_relative_error"] <= 1e-3
            and row["router_gradient_relative_error"] <= 1e-3
        )
    result["selected_depth"] = min(
        d for d in DEPTHS if result["depths"][str(d)]["adequate"]
    )
    result["gradient_gate"] = (
        result["prediction_gradients"]["router"] >= 1e-5
        and result["scorer_prediction_gradients"][
            "activity.connected_readout.router.null_bias"
        ]
        > 1e-8
    )
    result["joint_gradient_gate"] = all(
        result["prediction_gradients"].get(k, 0) > 0
        for k in ("W", "activity.U", "activity.V", "AG_context", "backbone")
    )
    result["timing_note"] = (
        "Depth12 backward includes one extra gene-loss attribution backward."
    )
    return result


def train(a, env, monitor):
    support = json.loads((a.out / "initialized_audit.json").read_text())
    depth = json.loads((a.out / "initialized_depth.json").read_text())
    assert (
        support["accepted"] and depth["gradient_gate"] and depth["joint_gradient_gate"]
    ), "Prerequisite gate failed"
    model, cfg, opt, gain = restore(a, env, "initialized")
    c = model.activity.connected_readout
    c.depth = depth["selected_depth"]
    _, _, ctx, fit, ep, keys, shift, truth, _ = env
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    before = [p.detach().clone() for _, p in named]
    for g in opt.param_groups:
        g["lr"] = (0.001 if g.get("role") in ("program", "router") else 0.0003) * g.get(
            "multiplier", 1.0
        )
    gain.param_groups[0]["lr"] = 0.015
    rows = torch.randperm(
        len(keys),
        device="cuda",
        generator=torch.Generator(device="cuda").manual_seed(123507),
    )[:384]
    hiding = torch.Generator(device="cuda").manual_seed(130918)
    torch.cuda.manual_seed(343451)
    model.train()
    gain_sum = torch.zeros_like(model.shared_decoder.activity_gain)
    events = []
    losses = []
    gradient_norms = []
    bounds = []
    streams = []
    started = time.perf_counter()
    for batch in rows.split(128):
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
        opt.zero_grad(set_to_none=True)
        gain.zero_grad(set_to_none=True)
        total.backward()
        bwd.record()
        events.append((start, fwd, bwd))
        gain_sum.add_(
            model.shared_decoder.activity_gain.grad.detach(), alpha=len(batch)
        )
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 5.0, error_if_nonfinite=True
        )
        gradient_norms.append(float(norm))
        losses.append(
            dict(
                total=float(total.detach()),
                **{k: float(v.detach()) for k, v in parts.items()},
            )
        )
        opt.step()
        constrain(model, "real")
        model.activity.constrain()
        with torch.no_grad():
            r = c.router
            _, _, budget, mass = r.coefficients(model.activity.base)
            maximum = (
                mass
                + mass.new_zeros(r.n_states).index_add(0, r.pool_target, budget)
                + r.component_budget
            )
            bound = (
                0.8 * model.activity.base.propagation_logit.sigmoid() * maximum.max()
            )
            assert bound < 0.8
            bounds.append(float(bound))
        del total, parts, prepared
    model.shared_decoder.activity_gain.grad = gain_sum / len(rows)
    gain.step()
    constrain(model, "real")
    model.activity.constrain()
    torch.cuda.synchronize()
    updates = norms(named, [p.detach() - old for (_, p), old in zip(named, before)])
    assert all(
        updates.get(k, 0) > 0
        for k in ("W", "router", "activity.U", "activity.V", "AG_context", "backbone")
    )
    stream = hashlib.sha256()
    for batch, hidden in streams:
        stream.update(batch.cpu().numpy().tobytes())
        stream.update(hidden.cpu().numpy().tobytes())
    result = dict(
        steps=3,
        batch=128,
        depth=c.depth,
        training_seconds=time.perf_counter() - started,
        stream_sha256=stream.hexdigest(),
        losses=losses,
        gradient_norms=gradient_norms,
        clipped_steps=sum(v > 5 for v in gradient_norms),
        parameter_update_norms=updates,
        post_update_stability_bounds=bounds,
        optimizer=audit_optimizer(model, opt, gain),
        timing_ms=[
            dict(forward=s.elapsed_time(f), backward=f.elapsed_time(b))
            for s, f, b in events
        ],
    )
    result["checkpoint_sha256"] = save_model(
        a.out / "integrated.pt", model, cfg, opt, gain, 3
    )
    return result


@torch.no_grad()
def replay(a, env, idx):
    result = {}
    _, _, ctx, fit, ep, keys, shift, truth, _ = env
    for name in ("initialized", "integrated"):
        model, cfg, opt, gain = restore(a, env, name)
        model.eval()
        scores = []
        for batch in torch.arange(len(keys), device="cuda").split(64):
            co, _ = coefficient_query(model, ctx, ep, keys, batch)
            pred = (
                model.shared_decoder(co, mechanisms(model, batch)) + shift["fit"][batch]
            )
            scores.append(j.r.row_pd(pred, truth["fit"][batch]))
        score = torch.cat(scores).cpu().numpy()
        saved = np.load(a.out / (name + "_FIT_scores.npz"))["connected"]
        error = float(np.max(np.abs(score - saved)))
        assert error < 3e-6
        result[name] = dict(
            FIT_PD=float(score.mean()),
            max_identity_error=error,
            checkpoint_sha256=sha(a.out / (name + ".pt")),
        )
        del model, opt, gain
        gc.collect()
        torch.cuda.empty_cache()
    return result


@torch.no_grad()
def coverage(a, env, idx):
    """Verify identity-set retention, separately from aggregate coverage counts."""
    result = {}
    masks = {}
    for name in ("initialized", "integrated"):
        model, cfg, opt, gain = restore(a, env, name)
        p = model.activity
        c = p.connected_readout
        r = c.router
        dense = []
        sparse = []
        for rows in torch.arange(len(env[5]), device="cuda").split(128):
            seed = p.base.process_seed(rows, p.program_seed_nodes)
            sparse.append(c.contrast(p.base, rows, seed).norm(dim=1) > 1e-8)
            beta = r.inverse_temperature.clone()
            r.mode = "softmax"
            r.inverse_temperature.fill_(1.0)
            dense.append(c.contrast(p.base, rows, seed, depth=12).norm(dim=1) > 1e-8)
            r.mode = "entmax15"
            r.inverse_temperature.copy_(beta)
        d = torch.cat(dense)
        s = torch.cat(sparse)
        ratio = float((d & s).sum() / d.sum())
        result[name] = dict(
            dense=int(d.sum()),
            sparse=int(s.sum()),
            intersection=int((d & s).sum()),
            lost=int((d & ~s).sum()),
            gained=int((~d & s).sum()),
            retained_fraction=ratio,
            accepted=ratio >= 0.9,
            checkpoint_sha256=sha(a.out / (name + ".pt")),
        )
        masks[name + "_dense"] = d.cpu().numpy()
        masks[name + "_sparse"] = s.cpu().numpy()
        del model, opt, gain
        gc.collect()
        torch.cuda.empty_cache()
    np.savez_compressed(a.out / "FIT_coverage_masks.npz", **masks)
    return result


@torch.no_grad()
def influence(a, env, idx):
    """Fixed FIT monitor attribution; never refit W for an intervention."""
    model, cfg, opt, gain = restore(a, env, "integrated")
    model.eval()
    p = model.activity
    b = p.base
    c = p.connected_readout
    r = c.router
    _, graph, ctx, fit, ep, keys, shift, truth, _ = env
    seed = b.process_seed(idx, p.program_seed_nodes)
    route = r.prepare(b, seed)
    delta = c.contrast(b, idx, seed, route=route)
    field = c.field_from_contrast(delta, p.V)
    co, _ = coefficient_query(model, ctx, ep, keys, idx)
    old = torch.cat((b(idx), p.field(idx)[:, :, None]), -1)

    def predict(f):
        return model.shared_decoder(co, torch.cat((old, f[:, :, None]), -1))

    full = predict(field)
    result = {}
    arrays = {}

    def record(label, other):
        change = (full - other).square().mean(
            1
        ).sqrt() / model.shared_decoder.response_rms
        result[label] = dict(
            prediction_RMS_in_FIT_units=float(change.square().mean().sqrt()),
            max_query_RMS_in_FIT_units=float(change.max()),
            nonzero_queries=int((change > 1e-6).sum()),
            FIT_PD=float(
                j.r.row_pd(other + shift["fit"][idx], truth["fit"][idx]).mean()
            ),
        )
        arrays[label] = change.cpu().numpy()

    record("full", full)
    record("new_field_off", predict(torch.zeros_like(field)))
    beta = r.inverse_temperature.clone()
    for label, mode, randomized, temperature in (
        ("softmax_same_beta", "softmax", False, float(beta)),
        ("softmax_beta_1", "softmax", False, 1.0),
        ("permuted_entmax", "entmax15", True, float(beta)),
    ):
        r.mode = mode
        r.randomized = randomized
        r.inverse_temperature.fill_(temperature)
        record(label, predict(c(b, idx, seed, p.V)))
    r.mode = "entmax15"
    r.randomized = False
    r.inverse_temperature.copy_(beta)
    process = delta.new_zeros(b.n_states)
    process[p.process_nodes] = 1
    record(
        "new_nonprocess_readout_off",
        predict(c.field_from_contrast(delta * process, p.V)),
    )
    record(
        "new_process_readout_off",
        predict(c.field_from_contrast(delta * (1 - process), p.V)),
    )
    for i, name in enumerate(r.names):
        if not (r.role == i).any():
            continue
        cut = dict(route, routed=route["routed"] * (r.role != i))
        record(
            "relation_off/" + name,
            predict(c.field_from_contrast(c.contrast(b, idx, seed, route=cut), p.V)),
        )
    np.savez_compressed(a.out / "FIT_influence_attribution.npz", **arrays)
    return dict(
        checkpoint_sha256=sha(a.out / "integrated.pt"),
        FIT_monitor_identities=idx.cpu().tolist(),
        interventions=result,
        interpretation="Prediction differences at the same trained readout; nonlinear interventions are not additive and these controls were not separately fitted.",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--stage",
        choices=(
            "calibrate",
            "initialize",
            "audit",
            "depth",
            "train",
            "replay",
            "coverage",
            "influence",
        ),
        required=True,
    )
    parser.add_argument(
        "--checkpoint", choices=("initialized", "integrated"), default="initialized"
    )
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    env, idx = setup(a)
    functions = dict(
        calibrate=calibrate,
        initialize=initialize,
        audit=audit,
        depth=depth_check,
        train=train,
        replay=replay,
        coverage=coverage,
        influence=influence,
    )
    result = functions[a.stage](a, env, idx)
    torch.cuda.synchronize()
    result.update(
        status="complete",
        stage=a.stage,
        seconds=time.perf_counter() - started,
        peak_allocated_cuda_bytes=torch.cuda.max_memory_allocated(),
        **metadata(a, env),
    )
    name = a.checkpoint + "_" + a.stage if a.stage in ("audit", "depth") else a.stage
    write(a.out / (name + ".json"), result)
    print("CONNECTED_RESULT", name, json.dumps(result), flush=True)
    if a.stage == "audit":
        assert result["accepted"], result["acceptance"]
    if a.stage == "depth":
        assert result["gradient_gate"] and result["joint_gradient_gate"]
    if a.stage == "coverage":
        assert result["initialized"]["accepted"] and result["integrated"]["accepted"]


if __name__ == "__main__":
    main()
