"""Frozen-checkpoint diagnostics; no model update, selection, or HOLD target read."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from rico.domain.shared_program.architecture import Architecture
from rico.domain.shared_program.archive.biological import biological_environment
from rico.domain.shared_program.inputs import load_response_data, read_manifest
from rico.domain.shared_program.model import construct_model, predict_split, prepare
from rico.domain.shared_program.serialization import file_sha256, seed_all


def geometry(x):
    x = x.float()
    centered = x - x.mean(0)
    s = torch.linalg.svdvals(centered.double())
    energy = s.square()
    p = energy / energy.sum().clamp_min(1e-30)
    u = F.normalize(x, dim=1)
    n = len(x)
    return dict(
        shape=list(x.shape),
        rms=float(x.square().mean().sqrt()),
        centered_rms=float(centered.square().mean().sqrt()),
        effective_rank=float((-(p * p.clamp_min(1e-30).log()).sum()).exp()),
        participation_rank=float(energy.sum().square() / energy.square().sum()),
        top_component_fraction=float(p[0]),
        mean_pair_cosine=float(
            (u.sum(0).square().sum() - u.square().sum()) / (n * (n - 1))
        ),
        near_constant_columns=int((centered.std(0, unbiased=False) < 1e-6).sum()),
    )


def metric(pred, target):
    pred = pred.double()
    target = target.double()
    return float(
        F.cosine_similarity(
            pred - pred.mean(1, keepdim=True),
            target - target.mean(1, keepdim=True),
            dim=1,
        ).mean()
    )


def weights_for(logits, roots, fitroots, top=None):
    scores = logits[roots].clone()
    scores = scores.masked_fill(roots[:, None] == fitroots[None], -torch.inf)
    if top:
        values, indices = scores.topk(top, dim=1)
        return torch.zeros_like(scores).scatter(1, indices, values.softmax(1))
    return scores.softmax(1)


def weight_stats(w):
    effective = 1 / w.square().sum(1)
    entropy = -(w * w.clamp_min(1e-30).log()).sum(1)
    return dict(
        effective_donors_mean=float(effective.mean()),
        effective_donors_median=float(effective.median()),
        entropy_donors_mean=float(entropy.exp().mean()),
        top16_mass_mean=float(w.topk(16, dim=1).values.sum(1).mean()),
        top1_weight_mean=float(w.max(1).values.mean()),
    )


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=("fixed", "learned"), required=True)
    arm = parser.parse_args().arm
    tick = time.monotonic()
    seed_all(123464)
    folder = Path("inputs/unified")
    out = (
        Path("archive/reports/direct_mil_gap/regulatory_priors/architecture_cleanup")
        / f"learned_proxy_{arm}_20261004_s123464"
    )
    saved = torch.load(out / "model.pt", map_location="cuda", weights_only=True)
    state = saved["dependency"]
    data = load_response_data(
        folder / "response_data.pt", read_manifest(folder / "manifest.json")
    )
    with np.load(folder / "tune_truth.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(
            z["perts"].astype(str), data.perturbations["tune"]
        )
        truth = torch.as_tensor(z["historical"], device="cuda")
    env = data.environment(state)
    ep = env.episodes
    fitroots = ep.roots["fit"]
    tuneroots = ep.roots["tune"]
    model, _ = construct_model(
        data,
        env,
        saved["seed"],
        saved["program_rank"],
        saved["propagation_depth"],
        Architecture(**saved["architecture"]),
    )
    model.eval()
    with biological_environment(model, env) as current:
        initial = geometry(model.core._unified_genes[fitroots])
    model.load_state_dict(saved["model"], strict=True)
    model.eval()
    stages = {}
    handles = []
    for number, layer in enumerate(model.core.unified.norms, 1):
        handles.append(
            layer.register_forward_hook(
                lambda m, a, o, number=number: stages.update(
                    {str(number): geometry(o[: ep.gene_count][fitroots])}
                )
            )
        )
    captured = []
    hook = model.core.graph_input.register_forward_pre_hook(
        lambda m, a: captured.append(a[0])
    )
    with (
        biological_environment(model, env, full_graph=True) as current,
        model.core.reuse_evidence(),
    ):
        g = model.core._unified_genes.clone()
        u = F.normalize(model.core.proxy_head.layers(g), dim=1)
        qfit = model.query(
            current.context["student_features"]["fit"], current.context["graph"]["fit"]
        )
        rfit = captured.pop()
        qtune = model.query(
            current.context["student_features"]["tune"], prepare(ep, tuneroots)
        )
        rtune = captured.pop()
        biological = model.core.student.body[0](g[tuneroots])
        response = model.core.graph_input(rtune)
        ratio = float(
            response.square().mean().sqrt() / biological.square().mean().sqrt()
        )
    hook.remove()
    for handle in handles:
        handle.remove()
    family = torch.empty(ep.gene_count, 64, device="cuda")
    for split, roots in ep.roots.items():
        family[roots] = state["family"][data.split_rows[split]]
    family_raw = family.clone()
    support = family[fitroots]
    family = F.normalize(
        (family - support.mean(0)) / support.std(0, unbiased=False).clamp_min(1e-6),
        dim=1,
    )
    logits = {
        "annotation16": state["unified_inputs"]["proxy_similarity"] / 0.18,
        "family16": (family @ family[fitroots].T) / 0.18,
        "learned_dense": (u @ u[fitroots].T) / 0.18,
        "learned16": (u @ u[fitroots].T) / 0.18,
    }
    projection = state["response_frame"]["projection"]
    target = state["response_target"]
    mu = target.mean(0)
    sd = target.std(0, unbiased=False).clamp_min(1e-6)
    torch.testing.assert_close(
        state["graph_values"],
        (state["memory"] @ projection - mu) / sd,
        atol=2e-5,
        rtol=2e-5,
    )
    readout = projection.T @ state["basis"].T

    def decode(v):
        return (v * sd + mu) @ readout + state["shift"]["tune"]

    proxies = {}
    for name, score in logits.items():
        if arm == "fixed" and name.startswith("learned"):
            continue
        top = None if name == "learned_dense" else 16
        wf = weights_for(score, fitroots, fitroots, top)
        wt = weights_for(score, tuneroots, fitroots, top)
        fit_proxy = wf @ ep.values
        tune_proxy = wt @ ep.values
        proxies[name] = dict(
            fit_loo=weight_stats(wf),
            tune=weight_stats(wt),
            fit_loo_mse=float((fit_proxy - ep.values).square().mean()),
            tune_proxy_rms=float(tune_proxy.square().mean().sqrt()),
            tune_proxy_only_PD=metric(decode(tune_proxy), truth),
        )
    baseline_paths = [
        Path(
            "/home/machina/rico-corum-isolation/inputs/corum_student_removed/dependency.pt"
        ),
        Path(
            "/home/machina/rico-go-isolation/inputs/corum_student_removed/dependency.pt"
        ),
    ]
    baseline_path = next(p for p in baseline_paths if p.is_file())
    baseline = torch.load(baseline_path, map_location="cuda", weights_only=True)
    torch.testing.assert_close(baseline["family"], state["family"], rtol=0, atol=0)
    direct_family = torch.empty_like(family_raw)
    for split, roots in ep.roots.items():
        direct_family[roots] = baseline["student_family"][data.split_rows[split]]
    del baseline
    probes = {}
    # A common diagnostic linear decoder; no feature-specific tuning or model changes.
    for name, fit, tune in [
        ("graph176", g[fitroots], g[tuneroots]),
        ("family64", family_raw[fitroots], family_raw[tuneroots]),
        ("baseline_direct_family64", direct_family[fitroots], direct_family[tuneroots]),
        ("response_graph64", rfit, rtune),
        ("student_query128", qfit, qtune),
    ]:
        mean = fit.mean(0)
        scale = fit.std(0, unbiased=False).clamp_min(1e-6)
        x = (fit - mean) / scale
        y = ep.values
        coef = torch.linalg.solve(
            x.T @ x + 0.01 * len(x) * torch.eye(x.shape[1], device="cuda"),
            x.T @ (y - y.mean(0)),
        )
        pred = ((tune - mean) / scale) @ coef + y.mean(0)
        probes[name] = dict(
            lambda_per_observation=0.01,
            fit_mse=float((x @ coef + y.mean(0) - y).square().mean()),
            tune_PD=metric(decode(pred), truth),
        )
    actual = predict_split(model, env, "tune")
    original = model.core.graph_input.weight.clone()
    model.core.graph_input.weight.zero_()
    no_response = predict_split(model, env, "tune")
    model.core.graph_input.weight.copy_(original)
    sensitivity = dict(
        actual_tune_PD=metric(actual, truth),
        zero_response_branch_tune_PD=metric(no_response, truth),
        zero_response_prediction_relative_rms=float(
            (actual - no_response).square().mean().sqrt()
            / actual.square().mean().sqrt()
        ),
        response_to_biological_preactivation_rms_ratio=ratio,
    )
    if arm == "learned":
        model.core.proxy_mode = "fixed"
        fixed = predict_split(model, env, "tune")
        model.core.proxy_mode = "learned"
        sensitivity["inference_fixed_proxy_tune_PD"] = metric(fixed, truth)
        sensitivity["inference_proxy_swap_relative_rms"] = float(
            (fixed - actual).square().mean().sqrt() / actual.square().mean().sqrt()
        )
    report = dict(
        arm=arm,
        checkpoint_sha256=file_sha256(out / "model.pt"),
        selected_epoch=saved["epoch"],
        initial_graph=initial,
        trained_graph=geometry(g[fitroots]),
        graph_stages=stages,
        baseline_direct_family=geometry(direct_family[fitroots]),
        baseline_dependency_sha256=file_sha256(baseline_path),
        similarity_head=geometry(u[fitroots]),
        response_graph=geometry(rfit),
        student_query=geometry(qfit),
        proxies=proxies,
        linear_probes=probes,
        sensitivity=sensitivity,
        tune_zero_proxy_PD=metric(
            decode(torch.zeros(len(tuneroots), 64, device="cuda")), truth
        ),
        FIT_LOO_is_training_diagnostic_not_crossfit=True,
        HOLD_targets_read=False,
        seconds=time.monotonic() - tick,
    )
    (out / "representation_diagnostics.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
