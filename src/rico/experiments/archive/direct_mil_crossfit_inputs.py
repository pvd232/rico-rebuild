"""Build strict FIT-fold response targets and raw-cell teacher projections."""

from __future__ import annotations

import argparse
import importlib.util
import os
from pathlib import Path

import h5py
import numpy as np
import torch
from anndata.io import read_elem

from rico.config import MatchedControlTransportConfig, ResponseProgramBankConfig
from rico.data.fast_h5ad import FastH5ADLoader
from rico.domain.response_programs import _fit_response_programs
from rico.domain.transport_residuals import (
    _pairwise_squared_distances,
    _sinkhorn_plan,
    _whiten_on_controls,
)
from rico.experiments.archive import direct_mil_crossfit_baseline as b
from rico.experiments.archive import direct_mil_modern_family as m

c = b.c
R = b.ROOT
WORK = c.base.EXP / "direct_mil_crossfit/work_v1"
BASELINE = c.base.EXP / "direct_mil_crossfit/36336189424-1"
WIDTHS = {"gene_family": 8810, "ppi_spectral": 128, "grn_ppr_src": 256, "corum": 128}


def prepare(args):
    b.guard()
    assert (
        c.panel.read_json(BASELINE / "runner_verification.json")[
            "baseline_max_absolute_error"
        ]
        == 0.0
    )
    WORK.mkdir(parents=True, exist_ok=True)
    a = c.load(R / "response_targets.npz")
    d = c.load(R / "descriptor.npz")
    f = c.load(R / "family.npz")
    n = len(d["perts_fit"])
    assert n == 1427
    assignment = np.empty(n, np.int64)
    assignment[np.random.default_rng(20260927).permutation(n)] = np.arange(n) % 3
    if (WORK / "folds.npz").exists():
        np.testing.assert_array_equal(
            c.load(WORK / "folds.npz")["assignment"], assignment
        )
    else:
        c.save(
            WORK / "folds.npz",
            assignment=assignment,
            perts=d["perts_fit"],
            seed=np.asarray(20260927),
        )
    for k in range(3):
        out = WORK / f"fold{k}"
        out.mkdir(exist_ok=True)
        train = np.flatnonzero(assignment != k)
        val = np.flatnonzero(assignment == k)
        if (out / "response.npz").exists():
            continue
        residual = a["matched_restored_fit"][train]
        fit = _fit_response_programs(
            residual,
            ResponseProgramBankConfig(
                refit_scope="fit_only",
                component_count=210,
                coefficient_threshold=0.15,
                dictionary_ridge=0.001,
            ),
            device="cuda",
        )
        decoder = fit.programs
        projection = c.pop.projector(decoder)
        coeff = {
            s: c.pop.project(a["matched_restored_" + s], projection)
            for s in ("fit", "tune")
        }
        c.save(
            out / "response.npz",
            decoder=decoder,
            projection=projection.cpu().numpy(),
            coeff_fit=coeff["fit"],
            coeff_tune=coeff["tune"],
            train_rows=train,
            validation_rows=val,
            matched_train=residual,
            svd_singular_values=fit.singular_values,
        )
        # The separate current-family branch is refitted only on this training fold.
        raw = f["source_selected_raw"]
        assert raw.shape[1] == sum(WIDTHS.values())
        xf, xall = c.base._clean_standardize(raw[train], raw, WIDTHS)
        target, basis, mean, scale = c.a.press._fixed_targets(
            {"fit": coeff["fit"][train]}
        )
        config = c.a.Family64Config(
            source_names=tuple(WIDTHS),
            dimensions=64,
            penalties={
                "gene_family": 1.0,
                "ppi_spectral": 0.125,
                "grn_ppr_src": 1.0,
                "corum": 1.0,
            },
            ridge_scale=100000.0,
            target_mode="direct_whiten_svd64",
            refit_scope="fit_only",
            compute_device="cuda",
        )
        pred = c.a._grouped_ridge_predictions(
            {"fit": xf, "query": xall}, {"fit": target["fit"]}, WIDTHS, config
        )["query"]
        family, fm, fs = m.standard(pred, train)
        c.save(
            out / "family.npz",
            values=family,
            train_rows=train,
            target_basis=basis,
            target_mean=mean,
            target_scale=scale,
            output_mean=fm,
            output_std=fs,
        )
        # Teacher projection retains the exact uncentered decoder ridge convention.
        fc = coeff["fit"][train]
        _, singular, vh = np.linalg.svd(fc.astype(np.float64), full_matrices=False)
        tb = vh[:64].T.astype(np.float32)
        enc = (
            decoder.astype(np.float64)
            @ np.linalg.inv(
                (decoder.T @ decoder).astype(np.float64) + 0.001 * np.eye(210)
            )
        ).astype(np.float32)
        resp = fc @ tb
        c.save(
            out / "teacher_projection.npz",
            basis=tb,
            gene_to64=(enc @ tb).astype(np.float32),
            mean=resp.mean(0, keepdims=True),
            std=np.maximum(resp.std(0, keepdims=True), 1e-6),
            train_rows=train,
        )
        c.write(
            out / "response_build.json",
            {
                "source_commit": os.environ["GITHUB_SHA"],
                "github_run_id": os.environ["GITHUB_RUN_ID"],
                "train_perts": d["perts_fit"][train].tolist(),
                "held_perts": d["perts_fit"][val].tolist(),
                "response_fitting_rows": len(train),
                "held_response_fitting_rows": 0,
                "control_branch": "frozen",
                "TUNE_used_in_fitting": False,
                "HOLD_truth_opened": False,
                "response_sha256": c.base.sha(out / "response.npz"),
                "family_sha256": c.base.sha(out / "family.npz"),
                "teacher_projection_sha256": c.base.sha(out / "teacher_projection.npz"),
            },
        )
        print("FOLD_RESPONSE_BUILT", k, len(train), len(val), flush=True)
    c.write(
        WORK / "protocol.json",
        {
            "source_commit": os.environ["GITHUB_SHA"],
            "github_run_id": os.environ["GITHUB_RUN_ID"],
            "folds_sha256": c.base.sha(WORK / "folds.npz"),
            "baseline_replay": c.panel.read_json(BASELINE / "runner_verification.json"),
            "baseline_cloud": c.panel.read_json(BASELINE / "cloud_results.ref.json"),
            "spec": "docs/results/direct_mil_gap/DIRECT_MIL_CROSSFIT_PROTOCOL.md",
            "controls_frozen": True,
            "scope": "response-path cross-fitting conditional on frozen control system",
        },
    )


def raw_inputs(args):
    b.guard()
    from google.cloud import storage

    bucket = storage.Client().bucket("mantra-mlfg-prod-uscentral1-8e7a")
    src = WORK / "raw"
    src.mkdir(exist_ok=True)
    for name in ("control_state.npz", "matched_control_residuals.npz"):
        path = src / name
        if not path.exists():
            bucket.blob(
                "rico_gap_inputs/20260927/aligned_population/" + name
            ).download_to_filename(str(path), timeout=300)
        assert c.base.sha(path) == c.a.SOURCE_HASHES[name]
    spec = importlib.util.spec_from_file_location(
        "atlas_download", "tools/direct_mil_gap_truth_rebuild.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    atlas = src / "historical_atlas.h5ad"
    mod.download(
        "https://huggingface.co/datasets/pvd232/k562-gwps-raw/resolve/c4c0363249c7770a1e3e0bd4cfcf9cc51f5f09ee/k562_gwps_essential_atlas_slim.h5ad",
        atlas,
        c.a.ATLAS_HASH,
    )
    current = src / "current_atlas.h5ad"
    sha = "9438ee7004c2f68b2bdeb98a6216b5218a89417d4d95cddce431aaca2f74b45b"
    old = Path(
        "/home/machina/rico-paper-direct-svd/inputs/atlas/K562_essential_slim_log1p.h5ad"
    )
    if not current.exists():
        if old.exists() and c.base.sha(old) == sha:
            os.link(old, current)
        else:
            bucket.blob(
                "rico_gap_inputs/20260926/truth_audit/K562_essential_slim_log1p.h5ad"
            ).download_to_filename(str(current), timeout=300)
    assert c.base.sha(current) == sha
    c.write(
        WORK / "raw_sources.json",
        {
            p.name: {"sha256": c.base.sha(p), "bytes": p.stat().st_size}
            for p in src.iterdir()
            if p.is_file()
        },
    )
    print("RAW_INPUTS_VERIFIED", flush=True)


def cells(args):
    b.guard()
    src = WORK / "raw"
    a = c.load(R / "response_targets.npz")
    saved = c.load(R / "response64_bags.npz")
    state = c.load(src / "control_state.npz")
    summary = c.load(src / "matched_control_residuals.npz")
    perts = c.load(R / "descriptor.npz")["perts_fit"]
    genes = c.load(R / "labels/fit.npz")["response_gene_ids"].astype(str)
    np.testing.assert_array_equal(genes, summary["response_gene_ids"].astype(str))
    maps = [c.load(WORK / f"fold{k}/teacher_projection.npz") for k in range(3)]
    pt = torch.as_tensor(
        np.concatenate([v["gene_to64"] for v in maps], 1), device="cuda"
    )
    with h5py.File(src / "historical_atlas.h5ad", "r") as h:
        obs = read_elem(h["obs"])
        var = read_elem(h["var"])
    selected = np.flatnonzero(obs["gene"].astype(str).isin(set(perts)).to_numpy())
    ids = np.asarray(obs.index[selected], dtype=str)
    labels = np.asarray(obs.iloc[selected]["gene"], dtype=str)
    np.testing.assert_array_equal(ids, saved["fit_cell_ids"])
    np.testing.assert_array_equal(labels, saved["fit_cell_labels"])
    assert len(ids) == 202537
    lookup = {str(g): i for i, g in enumerate(var["gene_id"])}
    gi = np.array([lookup[g] for g in genes])
    projected = np.empty((len(ids), 192), np.float32)
    with h5py.File(src / "historical_atlas.h5ad", "r") as h:
        for start in range(0, len(selected), 1024):
            end = min(len(selected), start + 1024)
            block = np.asarray(h["X"][selected[start:end], :], np.float32)[:, gi]
            projected[start:end] = (
                (torch.as_tensor(block, device="cuda") @ pt).cpu().numpy()
            )
            if start % (1024 * 32) == 0:
                print("FOLD_CELL_PROJECTION", start, len(selected), flush=True)
    mask = state["split_labels"].astype(str) == "control"
    controls = state["coefficients"][mask].astype(np.float32)
    assert len(controls) == 10576
    both = np.concatenate([controls, saved["fit_control_states"]])
    white = _whiten_on_controls(both, np.arange(len(both)) < len(controls), ridge=1e-4)
    wc = torch.as_tensor(white[: len(controls)], device="cuda")
    wf = torch.as_tensor(white[len(controls) :], device="cuda")
    with h5py.File(src / "current_atlas.h5ad", "r") as h:
        co = read_elem(h["obs"])
    lookup = {str(cid): i for i, cid in enumerate(co.index)}
    rows = np.array([lookup[str(cid)] for cid in state["cell_ids"][mask]])
    with FastH5ADLoader(src / "current_atlas.h5ad") as atlas:
        cv = atlas.read_selected(row_idx=rows, gene_ids=tuple(genes)).values
    cp = torch.as_tensor(cv, device="cuda") @ pt
    summary_lookup = {str(p): i for i, p in enumerate(summary["perturbation_labels"])}
    cfg = MatchedControlTransportConfig()
    bags = [np.zeros((1427, 192, 64), np.float32) for _ in range(3)]
    errors = []
    for j, p in enumerate(perts):
        ix = np.flatnonzero(labels == p)
        cost = _pairwise_squared_distances(wf[ix], wc) / 20.0
        tm = torch.full((len(ix),), 1.0 / len(ix), device="cuda")
        cm = torch.full((len(wc),), 1.0 / len(wc), device="cuda")
        plan = _sinkhorn_plan(cost, tm, cm, cfg).plan
        matched = (plan / plan.sum(1, keepdim=True).clamp_min(1e-30)) @ cp
        anchor = (
            torch.as_tensor(
                summary["matched_control_means"][summary_lookup[str(p)]], device="cuda"
            )
            @ pt
        )
        residual = (
            torch.as_tensor(projected[ix], device="cuda")
            - matched
            - (anchor - matched.mean(0))
        )
        expected = torch.as_tensor(a["matched_restored_fit"][j], device="cuda") @ pt
        errors.append(float((residual.mean(0) - expected).abs().max()))
        chosen = c.a._select_even_rows(np.arange(len(ix)), 192)
        np.testing.assert_array_equal(
            ids[ix[chosen]], saved["cell_ids"][j, : len(chosen)]
        )
        residual = residual.cpu().numpy()
        for k in range(3):
            bags[k][j, : len(chosen)] = (
                (residual[chosen, k * 64 : (k + 1) * 64] - maps[k]["mean"])
                / maps[k]["std"]
            ).astype(np.float32)
        if j % 200 == 0:
            print("FOLD_OT", j, "mean_error", max(errors), flush=True)
    assert max(errors) < 0.003, max(errors)
    assignment = c.load(WORK / "folds.npz")["assignment"]
    for k in range(3):
        train = np.flatnonzero(assignment != k)
        c.save(
            WORK / f"fold{k}/bags.npz",
            bags=bags[k][train],
            masks=saved["masks"][train],
            cell_ids=saved["cell_ids"][train],
            train_rows=train,
        )
        c.write(
            WORK / f"fold{k}/cells_build.json",
            {
                "training_cells": int(saved["counts"][train].sum()),
                "training_bag_cells": int(saved["masks"][train].sum()),
                "held_cells_fed_to_teacher": 0,
                "max_projected_perturbation_mean_error": max(errors),
                "TUNE_HOLD_treated_expression_read": False,
                "frozen_control_states_reused": True,
                "OT_contract": "unchanged control whitening and transport, frozen perturbation mean anchors",
                "bags_sha256": c.base.sha(WORK / f"fold{k}/bags.npz"),
                "source_commit": os.environ["GITHUB_SHA"],
                "github_run_id": os.environ["GITHUB_RUN_ID"],
            },
        )
    c.write(
        WORK / "cells_complete.json",
        {
            "max_mean_error": max(errors),
            "folds": [c.base.sha(WORK / f"fold{k}/bags.npz") for k in range(3)],
        },
    )
    print("FOLD_CELLS_COMPLETE", max(errors), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("prepare", "raw_inputs", "cells"))
    args = p.parse_args()
    globals()[args.phase](args)


if __name__ == "__main__":
    main()
