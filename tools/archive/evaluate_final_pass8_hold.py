"""Explicitly authorized pass-eight HOLD diagnostic; no fitting or model selection."""

import argparse
import gc
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import run_final_ablations as f
import torch

CODE_HASH = "0cf66c99e5da66d881ca81b6fd1da5e70afef05254458b1ebb0c9ed4dacc5646"
TRUTH_HASH = "45a35f2e375f70edfa5ad166598de58ff0d37c54e859f91cdc36174bf4e33fe8"
SOURCE_RECEIPT = Path(
    "archive/reports/direct_mil_gap/regulatory_priors/final_ablation_run_v1/sprint_summary.json"
)


@torch.no_grad()
def predict_split(model, env, split):
    _, _, ctx, _, ep, keys, shift, _, offsets = env
    model.eval()
    temperature = model.log_temperature.clone()
    try:
        model.log_temperature.add_(np.log(f.j.a.POLICY["temperature_multiplier"]))
        predictions = []
        with model.core.reuse_evidence():
            v = model.activity.gene_basis()
            for ix in torch.arange(len(ctx["perts"][split]), device="cuda").split(128):
                identity = ctx["student_features"][split][ix]
                desc = f.prepare(ep, ep.roots[split][ix])
                query = model.query(identity, desc)
                coefficient, _ = model.retrieve(
                    query,
                    identity,
                    ctx["student_features"]["fit"],
                    keys,
                    ctx["memory"],
                    None,
                )
                predictions.append(
                    f.predict(model, coefficient, ix + offsets[split], v=v)
                    + shift[split][ix]
                )
        prediction = torch.cat(predictions)
        assert torch.isfinite(prediction).all()
        return prediction
    finally:
        model.log_temperature.copy_(temperature)


@torch.no_grad()
def predict_all(a):
    started = time.perf_counter()
    assert f.code_hash() == CODE_HASH
    receipt = json.loads(SOURCE_RECEIPT.read_text())
    expected = {r["arm"]: r for r in receipt["rows"]}
    plan = json.loads(f.PLAN.read_text())
    assert set(expected) == {s["id"] for s in plan["arms"]}
    folder = a.out / "s123460"
    out = a.out / "hold_pass8_diagnostic_20261001"
    out.mkdir(parents=True, exist_ok=True)
    before = {arm: f.sha(folder / arm / "latest.pt") for arm in expected}
    assert all(before[arm] == expected[arm]["checkpoint_sha256"] for arm in expected)
    # This original loader installs its unmodified HOLD-outcome read prohibition.
    env = f.load_environment()
    idx = torch.randperm(
        len(env[5]),
        device="cuda",
        generator=torch.Generator(device="cuda").manual_seed(142161),
    )[:128]
    monitor = (idx, f.prepare(env[4], env[4].roots["fit"][idx]))
    common = torch.load(folder / "common.pt", map_location="cpu", weights_only=True)
    assets = torch.load(folder / "assets.pt", map_location="cuda", weights_only=True)
    rows = []
    for spec in plan["arms"]:
        arm = spec["id"]
        args = SimpleNamespace(folder=folder, armdir=folder / arm, seed=123460)
        model, _, saved = f.load_arm(args, env, monitor, common, assets, spec)
        assert saved["epoch"] == 8 and saved["seed"] == 123460
        state_before = f.j.state_hash(model.state_dict().items())
        tune = predict_split(model, env, "tune")
        with np.load(folder / arm / "epoch8.npz") as original:
            np.testing.assert_array_equal(original["tune_rows"], np.arange(82))
            tune_np = tune.cpu().numpy()
            replay_error = float(np.max(np.abs(tune_np - original["tune_prediction"])))
            np.testing.assert_allclose(
                tune_np, original["tune_prediction"], rtol=0, atol=1e-6
            )
        tune_pd = float(f.j.r.row_pd(tune, env[7]["tune"]).mean())
        assert abs(tune_pd - expected[arm]["tune_PD"]) < 3e-7
        hold = predict_split(model, env, "hold").cpu().numpy()
        assert hold.shape == (272, 5000)
        assert f.j.state_hash(model.state_dict().items()) == state_before
        path = out / (arm + "_predictions.npz")
        np.savez_compressed(
            path, prediction=hold, perts=np.asarray(env[2]["perts"]["hold"]).astype(str)
        )
        rows.append(
            dict(
                arm=arm,
                name=expected[arm]["name"],
                epoch=8,
                checkpoint_sha256=before[arm],
                prediction_sha256=f.sha(path),
                prediction_file=path.name,
                tune_PD=tune_pd,
                max_tune_prediction_replay_error=replay_error,
                tune_score_replay_error=abs(tune_pd - expected[arm]["tune_PD"]),
                model_state_unchanged=True,
            )
        )
        f.fresh.write(
            out / "prediction_seal.json",
            dict(
                status="partial",
                rows=rows,
                HOLD_outcome_access=False,
                environment_loads=1,
                science_code_hash=CODE_HASH,
                source_revision=os.environ.get("GITHUB_SHA"),
            ),
        )
        print("HOLD_PREDICTION_SEALED", arm, replay_error, flush=True)
        del model, saved, tune, tune_np, hold
        gc.collect()
    assert before == {arm: f.sha(folder / arm / "latest.pt") for arm in expected}
    f.fresh.write(
        out / "prediction_seal.json",
        dict(
            status="complete",
            rows=rows,
            HOLD_outcome_access=False,
            environment_loads=1,
            science_code_hash=CODE_HASH,
            source_revision=os.environ.get("GITHUB_SHA"),
            checkpoint_files_unchanged=True,
            predictor_updates=0,
            inference_seconds=time.perf_counter() - started,
            sealed_at_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        ),
    )
    print(
        "HOLD_ALL_PREDICTIONS_SEALED",
        len(rows),
        time.perf_counter() - started,
        flush=True,
    )


@torch.no_grad()
def score_all(a):
    assert a.authorized_hold_diagnostic, (
        "Explicit user-authorized diagnostic flag required"
    )
    torch.set_num_threads(1)
    started = time.perf_counter()
    out = a.out / "hold_pass8_diagnostic_20261001"
    seal = json.loads((out / "prediction_seal.json").read_text())
    assert seal["status"] == "complete" and len(seal["rows"]) == 13
    assert seal["science_code_hash"] == CODE_HASH and seal["predictor_updates"] == 0
    # Separate scoring process: all predictions were sealed while HOLD truth was closed.
    truth_path = f.j.r.SOURCE / "truth/hold.npz"
    assert f.sha(truth_path) == TRUTH_HASH
    truth = f.j.c.load(truth_path)
    target = torch.as_tensor(truth["historical"])
    assert target.shape == (272, 5000)
    scores = {}
    rows = []
    for r in seal["rows"]:
        path = out / r["prediction_file"]
        assert f.sha(path) == r["prediction_sha256"]
        assert (
            f.sha(a.out / "s123460" / r["arm"] / "latest.pt") == r["checkpoint_sha256"]
        )
        with np.load(path) as data:
            np.testing.assert_array_equal(
                data["perts"], np.asarray(truth["perts"]).astype(str)
            )
            prediction = torch.as_tensor(data["prediction"])
            pd = f.j.r.row_pd(prediction, target).cpu().numpy()
            mse = float((prediction - target).square().mean())
        scores[r["arm"]] = pd
        rows.append(dict(**r, hold_PD=float(pd.mean()), hold_MSE=mse))
        print("HOLD_SCORE", r["arm"], float(pd.mean()), flush=True)
    # Same scorer reproduces already-published TUNE identity scores, on CPU.
    tune_truth = f.j.c.load(f.j.r.SOURCE / "truth/tune.npz")
    for r in rows:
        with np.load(a.out / "s123460" / r["arm"] / "epoch8.npz") as tune:
            check = (
                f.j.r.row_pd(
                    torch.as_tensor(tune["tune_prediction"]),
                    torch.as_tensor(tune_truth["historical"]),
                )
                .cpu()
                .numpy()
            )
            np.testing.assert_allclose(check, tune["tune_pd"], rtol=0, atol=3e-7)
    samples = np.random.default_rng(20261001).integers(0, 272, size=(5000, 272))
    contrasts = []
    from summarize_resident_sprint import CONTRASTS

    comparisons = CONTRASTS + [("eight_fields_vs_baseline", {"A8": 1, "A0": -1})]
    for name, weights in comparisons:
        delta = sum(scores[arm] * weight for arm, weight in weights.items())
        interval = np.quantile(delta[samples].mean(1), [0.025, 0.975]).tolist()
        contrasts.append(
            dict(
                name=name,
                weights=weights,
                mean=float(delta.mean()),
                paired_95_percent_CI=interval,
            )
        )
    np.savez_compressed(
        out / "per_identity_scores.npz",
        perts=np.asarray(truth["perts"]).astype(str),
        **scores,
    )
    result = dict(
        status="complete",
        seed=123460,
        passes=8,
        hold_identities=272,
        output_genes=5000,
        metric="Identity-mean Pearson Delta against historical global-control truth",
        authorization="User requested measure hold on 2026-10-01 at 08:57:48 UTC",
        protocol_amendment="HOLD evaluated at pass8 on all13 sealed checkpoints, before the original pass16 selection endpoint.",
        evaluation_role="Previously used development benchmark; no untouched-test claim.",
        additional_training_updates=0,
        winner_selected=False,
        HOLD_outcome_access=True,
        rows=rows,
        contrasts=contrasts,
        interval_method="Pointwise paired identity bootstrap,5000 draws,seed20261001; no multiplicity correction",
        truth_path=str(truth_path),
        truth_sha256=TRUTH_HASH,
        prediction_seal_sha256=f.sha(out / "prediction_seal.json"),
        per_identity_scores_sha256=f.sha(out / "per_identity_scores.npz"),
        checkpoint_files_unchanged=True,
        model_states_unchanged=True,
        tune_metric_replay_passed=True,
        source_revision=os.environ.get("GITHUB_SHA"),
        run_id=os.environ.get("GITHUB_RUN_ID"),
        inference_seconds=seal["inference_seconds"],
        scoring_seconds=time.perf_counter() - started,
    )
    f.fresh.write(out / "results.json", result)
    print("HOLD_DIAGNOSTIC_COMPLETE", json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("predict", "score"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--authorized-hold-diagnostic", action="store_true")
    args = parser.parse_args()
    if args.phase == "predict":
        predict_all(args)
    else:
        score_all(args)
