"""Fixed-budget real versus constrained-rewired connected readout experiment."""

import argparse
import gc
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from check_shared_mechanism_decoder import evaluate, j, mechanisms, objective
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
from train_fresh_unified import constrain, write
from verify_connected_routing_readout import group, norms

from rico.domain.archive.connected_routing_readout import (
    CalibratedSelectiveRouter,
    ConnectedProgramDecoder,
    ConnectedRoutingReadout,
)
from rico.domain.archive.routing_topology_control import rewire
from rico.domain.archive.selective_process_routing import compile_features, segment_sum
from rico.domain.archive.shared_process_programs import replace_optimizer_parameter

ARMS = ("baseline", "real", "rewired")
BETA = 999.5
DEPTH = 12
STEPS = 6
PROTOCOL = (
    Path(__file__).resolve().parents[1]
    / "docs/results/direct_mil_gap/regulatory_priors/readout_topology_v1/PROTOCOL.md"
)


def setup(a):
    a.run = ROOT / "direct_mil_signed_activity_check/36753890153-1"
    a.graph_run = ROOT / "direct_mil_mechanisms/36715056818-1"
    a.regulatory_assets = (
        ROOT / "direct_mil_regulatory_graph/36673106677-1/regulatory_assets"
    )
    env = load_environment(
        a,
        "integration.json",
        truth_splits=None if a.stage in ("score", "replay") else ("fit",),
    )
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
        truth_sha256={s: sha(j.r.SOURCE / "truth" / f"{s}.npz") for s in env[7]},
        identity_sha256={
            s: hashlib.sha256(
                "\n".join(map(str, env[2]["perts"][s])).encode()
            ).hexdigest()
            for s in j.x.SPLITS
        },
        protocol_sha256=sha(PROTOCOL),
        truth_loaded_splits=list(env[7]),
        outcome_splits=["tune", "hold"] if a.stage == "compare" else list(env[7]),
        teacher_alignment=1.0,
        HOLD_scope="development evidence",
        environment=dict(
            torch=torch.__version__,
            cuda=torch.version.cuda,
            GPU=torch.cuda.get_device_name(),
        ),
    )


def record(a, name):
    return json.loads((a.out / (name + ".json")).read_text())


def control_graph(a, env):
    if a.arm != "rewired":
        return env[1]
    path = a.out / "rewired_graph.npz"
    assert sha(path) == record(a, "freeze")["rewired_graph_sha256"]
    return dict(np.load(path, allow_pickle=False))


def construct(a, env):
    model, cfg, opt, gain = load_parent(env)
    if a.arm == "baseline":
        return model, cfg, opt, gain
    graph = control_graph(a, env)
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(819271)
        torch.cuda.manual_seed(819271)
        r = CalibratedSelectiveRouter(graph, mode="entmax15")
    r.inverse_temperature.fill_(BETA)
    p = model.activity
    p.connected_readout = ConnectedRoutingReadout(r, p.U.shape[1])
    p.connected_readout.depth = DEPTH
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
            params=list(r.parameters()),
            lr=0.001,
            multiplier=1.0,
            weight_decay=0.0,
            role="router",
        )
    )
    return model, cfg, opt, gain


def save(a, name, model, cfg, opt, gain, steps):
    path = a.out / f"{a.arm}_{name}.pt"
    torch.save(
        dict(
            state_dict=j.stage.cpu(model.state_dict()),
            optimizer=j.stage.cpu(opt.state_dict()),
            gain_optimizer=j.stage.cpu(gain.state_dict()),
            config=cfg,
            core_active=model.core.active,
            steps=steps,
            parent_sha256=PARENT_SHA,
            arm=a.arm,
            depth=DEPTH,
            code_revision=os.environ["GITHUB_SHA"],
            frozen_graph_sha256=record(a, "freeze")["rewired_graph_sha256"],
        ),
        path,
    )
    return sha(path)


def restore(a, env, name):
    model, cfg, opt, gain = construct(a, env)
    path = a.out / f"{a.arm}_{name}.pt"
    stage = dict(prepared="initialize", initialized="match", final="train")[name]
    assert sha(path) == record(a, f"{a.arm}_{stage}")["checkpoint_sha256"]
    saved = torch.load(path, map_location="cuda", weights_only=True)
    assert saved["parent_sha256"] == PARENT_SHA and saved["arm"] == a.arm
    assert saved["frozen_graph_sha256"] == record(a, "freeze")["rewired_graph_sha256"]
    model.load_state_dict(saved["state_dict"], strict=True)
    opt.load_state_dict(saved["optimizer"])
    gain.load_state_dict(saved["gain_optimizer"])
    model.core.active = saved["core_active"]
    return model, saved["config"], opt, gain


@torch.no_grad()
def freeze(a, env, idx):
    path = a.out / "rewired_graph.npz"
    if path.exists() and (a.out / "control_diagnostic.json").exists():
        graph = dict(np.load(path, allow_pickle=False))
        receipt = record(a, "control_diagnostic")
        f, k, s, t, r, w, o = compile_features(graph)
        original = compile_features(env[1])
        assert hashlib.sha256(s[o].tobytes()).hexdigest() == receipt["source_sha256"]
        np.testing.assert_array_equal(f, original[0])
        np.testing.assert_array_equal(t, original[3])
        np.testing.assert_array_equal(r, original[4])
        np.testing.assert_array_equal(w, original[5])
        np.testing.assert_array_equal(k[s], k[original[2]])
        for role in np.unique(r):
            np.testing.assert_array_equal(
                np.bincount(s[r == role], minlength=len(k)),
                np.bincount(original[2][r == role], minlength=len(k)),
            )
        for key, value in env[1].items():
            if key.startswith("edge_") and key.endswith("_index"):
                rid = int(key.split("_")[1])
                if (
                    str(env[1]["relation_names"][rid])
                    in __import__(
                        "rico.domain.archive.selective_process_routing",
                        fromlist=["OPTIONAL_RELATIONS"],
                    ).OPTIONAL_RELATIONS
                ):
                    continue
            np.testing.assert_array_equal(graph[key], value)
    else:
        graph, receipt = rewire(env[1])
        np.savez_compressed(path, **graph)
    print("TOPOLOGY_CONTROL", json.dumps(receipt), flush=True)
    write(a.out / "control_diagnostic.json", receipt)
    target_relations = (
        "product_state_to_activity_unknown",
        "product_to_activator",
        "product_to_inhibitor",
    )
    for row in receipt["relations"]:
        if row["relation"] in target_relations:
            assert row["novel_pairs"] / row["edges"] >= 0.9, (
                "Targeted control changed too few connections"
            )
    # Prespecified potential graph support, independent of gate/response values.
    model, _, opt, gain = load_parent(env)
    b = model.activity.base
    _, kinds, source, target, role, raw, optional = compile_features(env[1])
    kind = torch.as_tensor(kinds, device="cuda")
    source = torch.as_tensor(source, device="cuda")
    target = torch.as_tensor(target, device="cuda")
    role = torch.as_tensor(role, device="cuda")
    optional = torch.as_tensor(optional, device="cuda")
    names = tuple(map(str, env[1]["relation_names"]))
    product = role == names.index("product_state_to_activity_unknown")
    nonprocess = optional & ((kind[target] == 0) | (kind[target] == 2))
    src = torch.cat((source, b.component_source))
    dst = torch.cat((target, b.component_target))
    masks = {
        k: []
        for k in (
            "seeded",
            "product_supported",
            "new_nonprocess_supported",
            "product_first_step",
        )
    }
    for q in torch.arange(b.n_queries, device="cuda").split(128):
        seed = torch.zeros((len(q), b.n_states), device="cuda")
        seed.scatter_add_(
            1,
            model.activity.program_seed_nodes[q],
            (b.seed_value_table[q] != 0).float(),
        )
        reached = seed > 0
        ever_product = torch.zeros(len(q), device="cuda", dtype=torch.bool)
        ever_non = ever_product.clone()
        first = torch.zeros(len(q), device="cuda", dtype=torch.long)
        masks["seeded"].append(reached.any(1))
        available = b.query_nodes[q, None] != b.stress_required[None]
        for step in range(1, DEPTH + 1):
            yes = reached[:, source[product]].any(1)
            first = torch.where(yes & ~ever_product, step, first)
            ever_product |= yes
            ever_non |= reached[:, source[nonprocess]].any(1)
            spread = (
                torch.zeros_like(seed).index_add_(1, dst, reached[:, src].float()) > 0
            )
            reached |= spread
            reached[:, b.stress_nodes] &= available
        masks["product_supported"].append(ever_product)
        masks["new_nonprocess_supported"].append(ever_non)
        masks["product_first_step"].append(first)
    masks = {k: torch.cat(v).cpu().numpy() for k, v in masks.items()}
    np.savez_compressed(
        a.out / "graph_groups.npz",
        **masks,
        perturbations=env[1]["perturbations"],
        splits=env[1]["splits"],
    )
    groups = {
        s: {
            k: int(masks[k][env[1]["splits"] == s].sum())
            for k in ("seeded", "product_supported", "new_nonprocess_supported")
        }
        for s in j.x.SPLITS
    }
    return dict(
        rewiring=receipt,
        rewired_graph_sha256=sha(path),
        groups=groups,
        groups_sha256=sha(a.out / "graph_groups.npz"),
        group_definition="Potential directed paths from nonzero membership seeds, at most 12 edges; primary group crosses reaction-product-to-protein relation. Required-component edges are potential reachability, not assertions of feasible activation.",
    )


@torch.no_grad()
def contrast(a, env, idx):
    model, cfg, opt, gain = construct(a, env)
    p = model.activity
    b = p.base
    c = p.connected_readout
    r = c.router
    seed = b.process_seed(idx, p.program_seed_nodes)
    logits = r.edge_logits(seed)
    maximum = logits.new_full((len(idx), r.n_pools), -torch.inf)
    maximum.scatter_reduce_(1, r.pool[None].expand(len(idx), -1), logits, reduce="amax")
    r.pool_reference.copy_(maximum.mean(0))
    pieces = []
    for q in torch.arange(len(env[5]), device="cuda").split(64):
        pieces.append(c.contrast(b, q, b.process_seed(q, p.program_seed_nodes)))
    delta = torch.cat(pieces)
    assert torch.isfinite(delta).all()
    path = a.out / f"{a.arm}_FIT_contrast.pt"
    torch.save(delta.cpu(), path)
    rpath = a.out / f"{a.arm}_router.pt"
    torch.save(r.state_dict(), rpath)
    return dict(
        beta=BETA,
        depth=DEPTH,
        scorer_initial_sha256=j.state_hash(r.named_parameters()),
        reference_sha256=digest_array(r.pool_reference),
        FIT_contrast_sha256=sha(path),
        router_sha256=sha(rpath),
        contrast_nonzero=int((delta.norm(dim=1) > 1e-8).sum()),
        contrast_RMS=float(delta.square().mean().sqrt()),
        router_graph=r.receipt,
    )


@torch.no_grad()
def initialize(a, env, idx):
    model, cfg, opt, gain = construct(a, env)
    p = model.activity
    c = p.connected_readout
    prior = record(a, f"{a.arm}_contrast")
    path = a.out / f"{a.arm}_FIT_contrast.pt"
    rpath = a.out / f"{a.arm}_router.pt"
    assert (
        sha(path) == prior["FIT_contrast_sha256"]
        and sha(rpath) == prior["router_sha256"]
    )
    c.router.load_state_dict(torch.load(rpath, map_location="cuda", weights_only=True))
    delta = torch.load(path, map_location="cuda", weights_only=True)
    row_norm = delta.norm(dim=1)
    c.input_scale.copy_(row_norm[row_norm > 1e-8].median())
    x = delta / c.input_scale
    gram = x @ x.T
    chol = torch.linalg.cholesky(
        gram + 0.01 * len(x) * torch.eye(len(x), device="cuda")
    )
    w = x.T @ torch.cholesky_solve(env[7]["fit"].float() @ p.V, chol)
    supported = x.abs().amax(0) > 1e-8
    kinds = torch.as_tensor(compile_features(env[1])[1], device="cuda")
    fallback = {}
    for kind in range(5):
        yes = supported & (kinds == kind)
        no = ~supported & (kinds == kind)
        if yes.any():
            w[no] = w[yes].mean(0)
        fallback[str(kind)] = dict(
            supported=int(yes.sum()),
            fallback=int(no.sum()),
            zero_fallback=not bool(yes.any()),
        )
    norm = torch.linalg.eigvalsh(w.T @ w)[-1].clamp_min(1e-20).sqrt()
    c.W.copy_(w / norm)
    field = (x @ c.W) @ p.V.T
    rms = field.square().mean(1).sqrt()
    c.field_scale.copy_(rms[rms > 1e-12].median().clamp_min(1e-12))
    # Label-free geometry of the state contrast, recorded before outcome evaluation.
    centered = x - x.mean(0)
    gram = centered @ centered.T
    eigen = torch.linalg.eigvalsh(gram).clamp_min(0)
    geometry = dict(
        centered_stable_rank=float(eigen.sum() / eigen[-1].clamp_min(1e-20)),
        participation_rank=float(
            eigen.sum().square() / eigen.square().sum().clamp_min(1e-20)
        ),
        state_coordinates_supported=int(supported.sum()),
        nonzero_identities=int((row_norm > 1e-8).sum()),
    )
    del delta, x, gram, chol, w, field, centered, eigen
    gc.collect()
    torch.cuda.empty_cache()
    model.eval()
    co, _ = coefficient_query(model, env[2], env[4], env[5], idx)
    activity = mechanisms(model, idx)
    zero = model.shared_decoder(co, activity)
    parent, _, po, pg = load_parent(env)
    parent.eval()
    old = mechanisms(parent, idx)
    expected = parent.shared_decoder(co, old)
    torch.testing.assert_close(activity[:, :, :-1], old, rtol=2e-6, atol=1e-7)
    torch.testing.assert_close(zero, expected, rtol=2e-6, atol=1e-7)
    with torch.no_grad():
        model.shared_decoder.activity_gain[-1] = 1
    full = model.shared_decoder(co, activity)
    maximum = float(
        (full - zero).square().mean().sqrt() / model.shared_decoder.response_rms
    )
    model.shared_decoder.activity_gain[-1] = 0
    return dict(
        checkpoint_sha256=save(a, "prepared", model, cfg, opt, gain, 0),
        maximum_monitor_influence=maximum,
        parent_replay_max_error=float((zero - expected).abs().max()),
        old_channels_max_error=float((activity[:, :, :-1] - old).abs().max()),
        input_scale=float(c.input_scale),
        field_scale=float(c.field_scale),
        W_raw_operator_norm=float(norm),
        fallbacks=fallback,
        geometry=geometry,
        added_W_parameters=c.W.numel(),
        added_scorer_parameters=sum(v.numel() for v in c.router.parameters()),
        optimizer=audit_optimizer(model, opt, gain),
    )


@torch.no_grad()
def match(a, env, idx):
    if a.arm == "baseline":
        model, cfg, opt, gain = load_parent(env)
        return dict(
            checkpoint_sha256=save(a, "initialized", model, cfg, opt, gain, 0),
            optimizer=audit_optimizer(model, opt, gain),
        )
    model, cfg, opt, gain = restore(a, env, "prepared")
    head = model.shared_decoder
    target = min(
        0.05,
        0.999
        * min(
            record(a, f"{arm}_initialize")["maximum_monitor_influence"]
            for arm in ("real", "rewired")
        ),
    )
    assert target >= 0.01, (
        "One topology is effectively silent at the common bounded initialization"
    )
    model.eval()
    co, _ = coefficient_query(model, env[2], env[4], env[5], idx)
    activity = mechanisms(model, idx)
    head.activity_gain[-1] = 0
    off = head(co, activity)
    lo, hi = 0.0, 1.0
    for _ in range(20):
        mid = (lo + hi) / 2
        head.activity_gain[-1] = mid
        rms = float(
            (head(co, activity) - off).square().mean().sqrt() / head.response_rms
        )
        if rms < target:
            lo = mid
        else:
            hi = mid
    head.activity_gain[-1] = (lo + hi) / 2
    achieved = float(
        (head(co, activity) - off).square().mean().sqrt() / head.response_rms
    )
    assert abs(achieved - target) < 1e-6
    return dict(
        target_monitor_influence=target,
        achieved_monitor_influence=achieved,
        gain=float(head.activity_gain[-1]),
        checkpoint_sha256=save(a, "initialized", model, cfg, opt, gain, 0),
        optimizer=audit_optimizer(model, opt, gain),
    )


@torch.no_grad()
def geometry(model, env):
    p = model.activity
    b = p.base
    c = p.connected_readout
    r = c.router
    totals = []
    null_error = 0.0
    bound = 0.0
    simplex = 0.0
    coverage = []
    prunedmass = []
    for rows in torch.arange(len(env[5]), device="cuda").split(64):
        seed = b.process_seed(rows, p.program_seed_nodes)
        route = r.prepare(b, seed)
        delta = c.contrast(b, rows, seed, route=route)
        r.mode = "softmax"
        r.inverse_temperature.fill_(1.0)
        dense_route = r.prepare(b, seed)
        dense = r.states(b, rows, seed, route=dense_route, depth=DEPTH)
        dense_delta = c.contrast(b, rows, seed, route=dense_route)
        r.mode = "entmax15"
        r.inverse_temperature.fill_(BETA)
        candidate = (dense[:, r.source].abs() > 1e-8) & (
            torch.bincount(r.pool, minlength=r.n_pools)[r.pool] > 1
        )
        exact = route["p"] == 0
        d = dense_delta.norm(dim=1) > 1e-8
        s = delta.norm(dim=1) > 1e-8
        coverage.append(
            torch.stack(
                (d.sum(), s.sum(), (d & s).sum(), (d & ~s).sum(), (~d & s).sum())
            )
        )
        weight = (
            dense[:, r.source].abs()
            * route["b"].abs()[None]
            * route["budget"][r.pool][None]
        )
        prunedmass.append(torch.stack((weight.sum(), (weight * exact).sum())))
        bound = max(bound, float(r.bound(b, route).max()))
        simplex = max(
            simplex,
            float(
                (segment_sum(route["p"], r.pool, r.n_pools) + route["p0"] - 1)
                .abs()
                .max()
            ),
        )
        co, _ = coefficient_query(model, env[2], env[4], env[5], rows)
        old = torch.cat((b(rows), p.field(rows)[:, :, None]), -1)
        joined = torch.cat((old, c.field_from_contrast(delta, p.V)[:, :, None]), -1)
        full = model.shared_decoder(co, joined)
        joined[:, :, -1] = 0
        off = model.shared_decoder(co, joined)
        change = (full - off).square().mean(
            1
        ) / model.shared_decoder.response_rms.square()
        totals.append(
            torch.stack(
                (
                    candidate.sum(),
                    (candidate & exact).sum(),
                    exact.sum(),
                    route["p0"].sum(),
                    delta.square().sum(),
                    change.sum(),
                    change.max(),
                )
            ).double()
        )
        if int(rows[0]) == 0:
            null_route = dict(route, routed=torch.zeros_like(route["routed"]))
            null_error = float(c.contrast(b, rows, seed, route=null_route).abs().max())
    v = torch.stack(totals).sum(0).cpu().tolist()
    cv = torch.stack(coverage).sum(0).cpu().tolist()
    mass = torch.stack(prunedmass).sum(0).cpu().tolist()
    maximum = float(torch.stack(totals)[:, 6].max().sqrt())
    result = dict(
        active_source_candidates=int(v[0]),
        pruned_candidates=int(v[1]),
        pruned_fraction=v[1] / max(v[0], 1),
        exact_zero_pairs=int(v[2]),
        null_mean=v[3] / (len(env[5]) * r.n_pools),
        contrast_RMS=(v[4] / (len(env[5]) * b.n_states)) ** 0.5,
        FIT_prediction_influence=(v[5] / len(env[5])) ** 0.5,
        max_prediction_influence=maximum,
        dense_coverage=int(cv[0]),
        sparse_coverage=int(cv[1]),
        coverage_intersection=int(cv[2]),
        coverage_lost=int(cv[3]),
        coverage_gained=int(cv[4]),
        coverage_retained=cv[2] / max(cv[0], 1),
        pruned_potential_mass_fraction=mass[1] / max(mass[0], 1e-30),
        contraction_bound=bound,
        simplex_error=simplex,
        null_limit_error=null_error,
    )
    assert bound < 0.8 and simplex <= 1e-5 and null_error == 0 and maximum <= 0.2501
    return result


def preflight(a, env, idx):
    model, cfg, opt, gain = restore(a, env, a.checkpoint)
    model.eval()
    result = dict(geometry=geometry(model, env))
    rows = idx[:32]
    hidden = j.r.hide_for(
        env[4], rows, torch.Generator(device="cuda").manual_seed(130918), cfg
    )
    prepared = PreparedEpisodes(env[4], [(rows, hidden)])
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    model.train()
    torch.cuda.manual_seed(343451)
    with model.core.reuse_evidence():
        total, parts = objective(
            model, env[2], env[3], env[5], rows, prepared, hidden, cfg, env[6]
        )
    grads = torch.autograd.grad(
        parts["gene_correlation"], [p for _, p in named], allow_unused=True
    )
    result["gene_gradients"] = norms(named, grads)
    result["router_gene_gradients"] = {
        n: None if g is None else float(g.norm())
        for (n, p), g in zip(named, grads)
        if group(n) == "router"
    }
    assert all(
        result["gene_gradients"].get(k, 0) > 0
        for k in ("W", "router", "activity.U", "activity.V", "AG_context", "backbone")
    )
    assert all(torch.isfinite(g).all() for g in grads if g is not None)
    # Verify the fixed 12-step horizon against a longer 16-step reference.
    del total, parts, grads
    c = model.activity.connected_readout
    gradients = {}
    states = {}
    predictions = {}
    model.eval()
    with torch.no_grad():
        co, _ = coefficient_query(model, env[2], env[4], env[5], rows)
        p = model.activity
        b = p.base
        seed = b.process_seed(rows, p.program_seed_nodes)
        route = c.router.prepare(b, seed)
        old = torch.cat((b(rows), p.field(rows)[:, :, None]), -1)
        for depth in (12, 16):
            states[depth] = c.contrast(b, rows, seed, route=route, depth=depth)
            predictions[depth] = model.shared_decoder(
                co,
                torch.cat(
                    (old, c.field_from_contrast(states[depth], p.V)[:, :, None]), -1
                ),
            )
    for depth in (12, 16):
        c.depth = depth
        model.train()
        torch.cuda.manual_seed(343451)
        with model.core.reuse_evidence():
            total, parts = objective(
                model, env[2], env[3], env[5], rows, prepared, hidden, cfg, env[6]
            )
        gradients[depth] = torch.autograd.grad(
            total, [p for _, p in named], allow_unused=True
        )
        del total, parts
    c.depth = DEPTH
    convergence = dict(
        contrast_relative_error=float(
            (states[12] - states[16]).norm() / states[16].norm().clamp_min(1e-20)
        ),
        prediction_RMS_error_in_FIT_units=float(
            (predictions[12] - predictions[16]).square().mean().sqrt()
            / model.shared_decoder.response_rms
        ),
    )
    for scope in ("all", "router"):
        delta = []
        reference = []
        for (name, _), g, ref in zip(named, gradients[12], gradients[16]):
            if scope == "router" and group(name) != "router":
                continue
            if ref is None:
                assert g is None
                continue
            delta.append((g - ref).square().sum())
            reference.append(ref.square().sum())
        convergence[scope + "_gradient_relative_error"] = float(
            torch.stack(delta).sum().sqrt()
            / torch.stack(reference).sum().sqrt().clamp_min(1e-20)
        )
    assert (
        convergence["contrast_relative_error"] <= 1e-4
        and convergence["prediction_RMS_error_in_FIT_units"] <= 1e-5
    )
    assert (
        convergence["all_gradient_relative_error"] <= 1e-3
        and convergence["router_gradient_relative_error"] <= 1e-3
    )
    result["depth_12_versus_16"] = convergence
    result["optimizer"] = audit_optimizer(model, opt, gain)
    result["checkpoint_sha256"] = sha(a.out / f"{a.arm}_{a.checkpoint}.pt")
    result["accepted"] = True
    return result


def train(a, env, idx):
    for arm in ("real", "rewired"):
        assert record(a, f"{arm}_preflight_initialized")["accepted"]
    assert (
        record(a, "real_contrast")["scorer_initial_sha256"]
        == record(a, "rewired_contrast")["scorer_initial_sha256"]
    )
    model, cfg, opt, gain = restore(a, env, "initialized")
    assert cfg.get("alignment", 1.0) == 1 and not cfg.get("clean_prediction_only")
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    before = [p.detach().clone() for _, p in named]
    for g in opt.param_groups:
        g["lr"] = (0.001 if g.get("role") in ("program", "router") else 0.0003) * g.get(
            "multiplier", 1.0
        )
    gain.param_groups[0]["lr"] = 0.015
    rows = torch.randperm(
        len(env[5]),
        device="cuda",
        generator=torch.Generator(device="cuda").manual_seed(123507),
    )[: STEPS * 128]
    hiding = torch.Generator(device="cuda").manual_seed(130918)
    torch.cuda.manual_seed(343451)
    model.train()
    gain_sum = torch.zeros_like(model.shared_decoder.activity_gain)
    losses = []
    gradnorm = []
    streams = []
    events = []
    started = time.perf_counter()
    for batch in rows.split(128):
        hidden = j.r.hide_for(env[4], batch, hiding, cfg)
        streams.append((batch, hidden))
        prepared = PreparedEpisodes(env[4], [(batch, hidden)])
        start = torch.cuda.Event(enable_timing=True)
        fwd = torch.cuda.Event(enable_timing=True)
        bwd = torch.cuda.Event(enable_timing=True)
        start.record()
        with model.core.reuse_evidence():
            total, parts = objective(
                model, env[2], env[3], env[5], batch, prepared, hidden, cfg, env[6]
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
        gradnorm.append(float(norm))
        losses.append(
            dict(
                total=float(total.detach()),
                **{k: float(v.detach()) for k, v in parts.items()},
            )
        )
        opt.step()
        constrain(model, "real")
        model.activity.constrain()
        del total, parts, prepared
    model.shared_decoder.activity_gain.grad = gain_sum / len(rows)
    gain.step()
    constrain(model, "real")
    model.activity.constrain()
    torch.cuda.synchronize()
    updates = norms(named, [p.detach() - old for (_, p), old in zip(named, before)])
    required = ("activity.U", "activity.V", "AG_context", "backbone") + (
        ("W", "router") if a.arm != "baseline" else ()
    )
    assert all(updates.get(k, 0) > 0 for k in required)
    stream = hashlib.sha256()
    for batch, hidden in streams:
        stream.update(batch.cpu().numpy().tobytes())
        stream.update(hidden.cpu().numpy().tobytes())
    return dict(
        checkpoint_sha256=save(a, "final", model, cfg, opt, gain, STEPS),
        steps=STEPS,
        batch=128,
        depth=DEPTH,
        training_seconds=time.perf_counter() - started,
        stream_sha256=stream.hexdigest(),
        losses=losses,
        gradient_norms=gradnorm,
        clipped_steps=sum(v > 5 for v in gradnorm),
        parameter_update_norms=updates,
        optimizer=audit_optimizer(model, opt, gain),
        timing_ms=[
            dict(forward=s.elapsed_time(f), backward=f.elapsed_time(b))
            for s, f, b in events
        ],
    )


@torch.no_grad()
def score(a, env, idx):
    for arm in ARMS:
        assert record(a, f"{arm}_train")["steps"] == STEPS
    for arm in ("real", "rewired"):
        assert record(a, f"{arm}_preflight_final")["accepted"]
    assert len({record(a, f"{arm}_train")["stream_sha256"] for arm in ARMS}) == 1
    result = {}
    arrays = {}
    monitor = (idx, prepare(env[4], env[4].roots["fit"][idx]))
    for checkpoint in ("initialized", "final"):
        model, cfg, opt, gain = restore(a, env, checkpoint)
        cache = {}
        scores, values = evaluate(
            model, env[2], env[5], env[6], env[7], monitor, env[8], cache=cache
        )
        result[checkpoint] = dict(
            full=scores, checkpoint_sha256=sha(a.out / f"{a.arm}_{checkpoint}.pt")
        )
        for split, v in values.items():
            arrays[f"{checkpoint}_{split}_full"] = v["pd"].cpu().numpy()
        if a.arm == "baseline" and checkpoint == "initialized":
            expected = json.loads((PARENT.parent / "program_probe.json").read_text())[
                "arms"
            ]["program_real"]["after"]
            assert max(abs(scores[k] - expected[k]) for k in scores) < 3e-7
            result[checkpoint]["parent_replay_verified"] = True
        if a.arm != "baseline":
            c = model.activity.connected_readout
            c.enabled = False
            off, ov = evaluate(
                model, env[2], env[5], env[6], env[7], monitor, env[8], cache=cache
            )
            c.enabled = True
            result[checkpoint]["new_field_off"] = off
            result[checkpoint]["influence"] = {}
            for split, v in ov.items():
                arrays[f"{checkpoint}_{split}_off"] = v["pd"].cpu().numpy()
                delta = (values[split]["prediction"] - v["prediction"]).square().mean(
                    1
                ).sqrt() / model.shared_decoder.response_rms
                arrays[f"{checkpoint}_{split}_influence"] = delta.cpu().numpy()
                result[checkpoint]["influence"][split] = dict(
                    RMS=float(delta.square().mean().sqrt()),
                    maximum=float(delta.max()),
                    active=int((delta > 1e-6).sum()),
                )
        del model, opt, gain, values
        gc.collect()
        torch.cuda.empty_cache()
    path = a.out / f"{a.arm}_scores.npz"
    np.savez_compressed(path, **arrays)
    result["arrays_sha256"] = sha(path)
    return result


@torch.no_grad()
def replay(a, env, idx):
    model, cfg, opt, gain = restore(a, env, "final")
    monitor = (idx, prepare(env[4], env[4].roots["fit"][idx]))
    scores, values = evaluate(model, env[2], env[5], env[6], env[7], monitor, env[8])
    saved = np.load(a.out / f"{a.arm}_scores.npz")
    assert (
        sha(a.out / f"{a.arm}_scores.npz")
        == record(a, f"{a.arm}_score")["arrays_sha256"]
    )
    errors = {
        s: float(np.max(np.abs(v["pd"].cpu().numpy() - saved[f"final_{s}_full"])))
        for s, v in values.items()
    }
    assert max(errors.values()) < 3e-6
    return dict(
        scores=scores,
        max_identity_errors=errors,
        checkpoint_sha256=sha(a.out / f"{a.arm}_final.pt"),
    )


@torch.no_grad()
def compare(a, env, idx):
    data = {arm: np.load(a.out / f"{arm}_scores.npz") for arm in ARMS}
    groups = np.load(a.out / "graph_groups.npz")
    assert sha(a.out / "graph_groups.npz") == record(a, "freeze")["groups_sha256"]
    generator = torch.Generator(device="cuda").manual_seed(780331)
    result = {}

    def summarize(v):
        if not len(v):
            return dict(n=0)
        v = torch.as_tensor(v, device="cuda", dtype=torch.float64)
        indices = torch.randint(
            len(v), (10000, len(v)), device="cuda", generator=generator
        )
        boot = v[indices].mean(1)
        lo, hi = torch.quantile(
            boot, torch.tensor([0.025, 0.975], device="cuda", dtype=torch.float64)
        ).tolist()
        return dict(
            n=len(v),
            mean=float(v.mean()),
            median=float(v.median()),
            positive=int((v > 0).sum()),
            negative=int((v < 0).sum()),
            zero=int((v == 0).sum()),
            conditional_bootstrap_95=[lo, hi],
        )

    for split in ("tune", "hold"):
        mask = groups["product_supported"][groups["splits"] == split]
        result[split] = {}
        for checkpoint in ("initialized", "final"):
            table = {}
            pds = {arm: data[arm][f"{checkpoint}_{split}_full"] for arm in ARMS}
            for left, right in (
                ("real", "baseline"),
                ("rewired", "baseline"),
                ("real", "rewired"),
            ):
                d = pds[left] - pds[right]
                entry = dict(
                    all=summarize(d),
                    product_supported=summarize(d[mask]),
                    unsupported=summarize(d[~mask]),
                )
                if mask.any() and (~mask).any():
                    yes = torch.as_tensor(d[mask], device="cuda", dtype=torch.float64)
                    no = torch.as_tensor(d[~mask], device="cuda", dtype=torch.float64)
                    boot = yes[
                        torch.randint(
                            len(yes),
                            (10000, len(yes)),
                            device="cuda",
                            generator=generator,
                        )
                    ].mean(1) - no[
                        torch.randint(
                            len(no),
                            (10000, len(no)),
                            device="cuda",
                            generator=generator,
                        )
                    ].mean(1)
                    entry["enrichment"] = dict(
                        mean_difference=float(yes.mean() - no.mean()),
                        conditional_bootstrap_95=torch.quantile(
                            boot,
                            torch.tensor(
                                [0.025, 0.975], device="cuda", dtype=torch.float64
                            ),
                        ).tolist(),
                    )
                table[left + "_minus_" + right] = entry
            result[split][checkpoint] = table
        result[split]["means"] = {
            arm: {
                cp: float(data[arm][f"{cp}_{split}_full"].mean())
                for cp in ("initialized", "final")
            }
            for arm in ARMS
        }
        result[split]["training_change"] = {
            arm: summarize(
                data[arm][f"final_{split}_full"]
                - data[arm][f"initialized_{split}_full"]
            )
            for arm in ARMS
        }
    return dict(
        comparisons=result,
        bootstrap_seed=780331,
        bootstrap_draws=10000,
        inference_scope="Identity-resampling uncertainty conditional on one training seed and one constrained rewire; correlated identities and graph/seed variability are not covered. No outcome-selected checkpoint or hyperparameter.",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--stage",
        choices=(
            "freeze",
            "contrast",
            "initialize",
            "match",
            "preflight",
            "train",
            "score",
            "replay",
            "compare",
        ),
        required=True,
    )
    parser.add_argument("--arm", choices=ARMS, default="real")
    parser.add_argument(
        "--checkpoint", choices=("initialized", "final"), default="initialized"
    )
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    env, idx = setup(a)
    result = globals()[a.stage](a, env, idx)
    torch.cuda.synchronize()
    name = (
        a.stage
        if a.stage in ("freeze", "compare")
        else a.arm
        + "_"
        + a.stage
        + ("_" + a.checkpoint if a.stage == "preflight" else "")
    )
    result.update(
        status="complete",
        stage=a.stage,
        arm=a.arm,
        seconds=time.perf_counter() - started,
        peak_allocated_cuda_bytes=torch.cuda.max_memory_allocated(),
        **metadata(a, env),
    )
    write(a.out / (name + ".json"), result)
    print("TOPOLOGY_RESULT", name, json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
