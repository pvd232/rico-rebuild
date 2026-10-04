"""Frozen-state FIT ridge sensitivity; descriptive TUNE only, no training or HOLD."""

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from rico.domain.shared_program.architecture import Architecture
from rico.domain.shared_program.archive.biological import biological_environment
from rico.domain.shared_program.inputs import load_response_data, read_manifest
from rico.domain.shared_program.model import construct_model
from rico.domain.shared_program.serialization import file_sha256, seed_all


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=("control", "direct"), required=True)
    arm = p.parse_args().arm
    tick = time.monotonic()
    seed_all(123464)
    folder = Path("inputs/unified")
    base = Path("archive/reports/direct_mil_gap/regulatory_priors/architecture_cleanup")
    data = load_response_data(
        folder / "response_data.pt", read_manifest(folder / "manifest.json")
    )
    with np.load(folder / "tune_truth.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(
            z["perts"].astype(str), data.perturbations["tune"]
        )
        truth = torch.as_tensor(z["historical"], device="cuda", dtype=torch.float64)
    truth = truth - truth.mean(1, keepdim=True)
    alphas = [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
    report = {}
    for prefix in ("gene_supervision", "frozen_annotation"):
        out = base / f"{prefix}_{arm}_20261004_s123464"
        saved = torch.load(out / "model.pt", map_location="cuda", weights_only=True)
        state = saved["dependency"]
        env = data.environment(state)
        roots = env.episodes.roots
        target = state["response_target"]
        mu = target.mean(0)
        sd = target.std(0, unbiased=False).clamp_min(1e-6)
        torch.testing.assert_close(
            state["graph_values"],
            (state["memory"] @ state["response_frame"]["projection"] - mu) / sd,
            atol=2e-5,
            rtol=2e-5,
        )
        decoder = state["response_frame"]["projection"].T @ state["basis"].T
        y = env.episodes.values.double()
        ym = y.mean(0)
        yc = y - ym

        def sweep(g):
            fit = g[roots["fit"]].double()
            tune = g[roots["tune"]].double()
            mean = fit.mean(0)
            scale = fit.std(0, unbiased=False).clamp_min(1e-6)
            x = (fit - mean) / scale
            xt = (tune - mean) / scale
            gram = x.T @ x
            rhs = x.T @ yc
            eye = torch.eye(x.shape[1], device="cuda", dtype=torch.float64)
            rows = []
            for alpha in alphas:
                w = torch.linalg.solve(gram + len(x) * alpha * eye, rhs)
                v = xt @ w + ym
                prediction = (v * sd.double() + mu.double()) @ decoder.double() + state[
                    "shift"
                ]["tune"].double()
                score = F.cosine_similarity(
                    prediction - prediction.mean(1, keepdim=True), truth, dim=1
                ).mean()
                rows.append(
                    dict(
                        alpha=alpha,
                        fit_mse=float((x @ w + ym - y).square().mean()),
                        tune_PD=float(score),
                    )
                )
            return rows

        model, _ = construct_model(
            data,
            env,
            saved["seed"],
            saved["program_rank"],
            saved["propagation_depth"],
            Architecture(**saved["architecture"]),
        )
        model.eval()
        if prefix == "gene_supervision":
            with biological_environment(model, env):
                report["initial_graph"] = sweep(model.core._unified_genes)
            candidates = [
                Path(
                    "/home/machina/rico-corum-isolation/inputs/corum_student_removed/dependency.pt"
                ),
                Path(
                    "/home/machina/rico-go-isolation/inputs/corum_student_removed/dependency.pt"
                ),
            ]
            path = next(x for x in candidates if x.is_file())
            baseline = torch.load(path, map_location="cuda", weights_only=True)
            torch.testing.assert_close(
                baseline["family"], state["family"], atol=0, rtol=0
            )
            family = torch.empty(env.episodes.gene_count, 64, device="cuda")
            for split, ids in roots.items():
                family[ids] = baseline["student_family"][data.split_rows[split]]
            report["baseline_direct_family64"] = sweep(family)
            del baseline, family
        model.load_state_dict(saved["model"], strict=True)
        with biological_environment(model, env):
            rows = sweep(model.core._unified_genes)
        report[prefix] = dict(
            selected_epoch=saved["epoch"],
            checkpoint_sha256=file_sha256(out / "model.pt"),
            rows=rows,
        )
        print(prefix, arm, json.dumps(rows), flush=True)
        del model, saved, state, env, decoder, y, ym, yc
        gc.collect()
        torch.cuda.empty_cache()
    report.update(
        arm=arm,
        seconds=time.monotonic() - tick,
        HOLD_targets_read=False,
        diagnostic_TUNE_sweep_not_confirmatory=True,
    )
    dest = base / f"frozen_annotation_{arm}_20261004_s123464" / "ridge_sweep.json"
    dest.write_text(json.dumps(report, indent=2) + "\n")
    for name in ("baseline_direct_family64", "initial_graph"):
        print(name, json.dumps(report[name]), flush=True)
    print("DONE", arm, round(report["seconds"], 2), flush=True)


if __name__ == "__main__":
    main()
