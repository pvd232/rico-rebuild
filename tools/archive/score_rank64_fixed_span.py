"""Paired fixed-span64 versus free64 scores, reusing all completed free-map fits."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import run_final_ablations as f
import torch
from evaluate_final_pass8_hold import TRUTH_HASH


def main(a):
    assert a.authorized_hold_diagnostic
    torch.set_num_threads(1)
    root = a.out / "rank64_basis_tests"
    progress = json.loads((root / "fixed_span_progress.json").read_text())
    assert progress["status"] == "all_predictions_sealed" and len(progress["rows"]) == 3
    receipt = json.loads(
        Path(
            "archive/reports/direct_mil_gap/regulatory_priors/final_ablation_run_v1/rank64_multiseed_results.json"
        ).read_text()
    )
    base_path = a.out / "rank64_multiseed/per_identity_scores.npz"
    assert f.sha(base_path) == receipt["per_identity_scores_sha256"]
    truth_path = f.j.r.SOURCE / "truth/hold.npz"
    assert f.sha(truth_path) == TRUTH_HASH
    truth = f.j.c.load(truth_path)
    tune_truth = f.j.c.load(f.j.r.SOURCE / "truth/tune.npz")
    target = torch.as_tensor(truth["historical"])
    samples = np.random.default_rng(20261001).integers(0, 272, size=(5000, 272))
    rows, arrays = [], {}
    with np.load(base_path) as free:
        np.testing.assert_array_equal(
            free["hold_perts"], np.asarray(truth["perts"]).astype(str)
        )
        for sealed in progress["rows"]:
            seed = sealed["seed"]
            folder = root / f"s{seed}" / "S64"
            assert f.sha(folder / "latest.pt") == sealed["checkpoint_sha256"]
            pred = folder / "hold_predictions.npz"
            assert f.sha(pred) == sealed["prediction_sha256"]
            with np.load(pred) as p:
                np.testing.assert_array_equal(p["perts"], free["hold_perts"])
                hold = f.j.r.row_pd(torch.as_tensor(p["prediction"]), target).numpy()
            with np.load(folder / "epoch8.npz") as p:
                tune = p["tune_pd"].copy()
                check = f.j.r.row_pd(
                    torch.as_tensor(p["tune_prediction"]),
                    torch.as_tensor(tune_truth["historical"]),
                ).numpy()
                np.testing.assert_allclose(check, tune, atol=3e-7, rtol=0)
            hold_delta = hold - free[f"hold_{seed}"]
            tune_delta = tune - free[f"tune_{seed}"]
            arrays.update(
                {
                    f"hold_{seed}": hold,
                    f"tune_{seed}": tune,
                    f"hold_delta_{seed}": hold_delta,
                    f"tune_delta_{seed}": tune_delta,
                }
            )
            rows.append(
                dict(
                    **sealed,
                    hold_PD=float(hold.mean()),
                    tune_PD_verified=float(tune.mean()),
                    free_hold_PD=float(free[f"hold_{seed}"].mean()),
                    free_tune_PD=float(free[f"tune_{seed}"].mean()),
                    hold_delta=float(hold_delta.mean()),
                    tune_delta=float(tune_delta.mean()),
                    hold_identity_bootstrap_95CI=np.quantile(
                        hold_delta[samples].mean(1), [0.025, 0.975]
                    ).tolist(),
                )
            )
    statistics = {}
    for key in ["hold_PD", "tune_PD_verified", "hold_delta", "tune_delta"]:
        values = np.asarray([r[key] for r in rows])
        statistics[key] = dict(
            mean=float(values.mean()), sample_SD=float(values.std(ddof=1))
        )
    mean_delta = np.mean([arrays[f"hold_delta_{r['seed']}"] for r in rows], axis=0)
    np.savez_compressed(
        root / "fixed_span_scores.npz",
        **arrays,
        hold_perts=np.asarray(truth["perts"]).astype(str),
    )
    result = dict(
        status="complete",
        rows=rows,
        statistics=statistics,
        passes=8,
        new_training_updates=336,
        mean_seed_hold_delta_identity_bootstrap_95CI=np.quantile(
            mean_delta[samples].mean(1), [0.025, 0.975]
        ).tolist(),
        interval_scope="Pointwise identity bootstrap of the seed-averaged paired difference; seed spread reported separately; development HOLD.",
        worker_seconds=progress["elapsed_seconds"],
        environment_loads=1,
        HOLD_outcome_access=True,
        source_revision=os.environ.get("GITHUB_SHA"),
        run_id=os.environ.get("GITHUB_RUN_ID"),
        per_identity_sha256=f.sha(root / "fixed_span_scores.npz"),
    )
    f.fresh.write(root / "fixed_span_results.json", result)
    print("FIXED_SPAN_RESULTS", json.dumps(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--authorized-hold-diagnostic", action="store_true")
    main(p.parse_args())
