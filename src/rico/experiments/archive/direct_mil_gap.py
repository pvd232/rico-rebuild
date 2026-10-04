"""Hash-pinned Direct-MIL historical gap decomposition. CUDA Actions only."""
from __future__ import annotations
import argparse
import json
import os
import platform
from pathlib import Path
import numpy as np
import torch
from rico.experiments.archive import direct_mil_control64_panel as pinned
panel = pinned.panel
base = panel.base
CURRENT = 0.574751385138619
HISTORICAL = 0.6025499488874759
ROOT = base.EXP / "direct_mil_gap"
FREEZE = Path("configs/frozen_direct_mil_unified_encoder_candidate_2026-09-25.json")

def context(args):
    if not os.environ.get("GITHUB_ACTIONS") or platform.node() != "mantra-rico-l4-regular-2":
        raise RuntimeError("Requires GitHub Actions on mantra-rico-l4-regular-2")
    args.original = pinned.ORIGINAL
    args.cache = panel.CACHE
    args.stack = panel.SOURCE / "stack"
    args.freeze = Path("configs/frozen_direct_mil_1500_clean_2026-09-25.json")
    data, _, _ = pinned.prepare(args)
    return data["baseline"]

def load_model(seed, data):
    folder = pinned.ORIGINAL / "runs/aligned_legacy" / str(seed) / "16"
    checkpoint = folder / "model.pt"
    if base.sha(checkpoint) != pinned.PINNED_BASELINES[seed]:
        raise RuntimeError("Frozen checkpoint hash mismatch")
    model = pinned.initialize("baseline", seed, data["device"])
    model.load_state_dict(torch.load(checkpoint, map_location=data["device"], weights_only=False)["state_dict"], strict=True)
    model.eval()
    return model, folder

def replay(args, data):
    args.out.mkdir(parents=True, exist_ok=False)
    policy = {"immutable_root": panel.read_json(FREEZE), "selection": "None: replay existing TUNE-selected epoch16",
              "FIT_used_for_fitting": False, "TUNE_used_for_selection_only": True, "FIT_plus_TUNE_refit": False,
              "HOLD_response_truth_access_before_freeze": False,
              "source_commit": os.environ["GITHUB_SHA"], "github_run_id": os.environ["GITHUB_RUN_ID"],
              "changed_components": [], "tolerance": 1e-6}
    base.write_json(args.out / "tune_freeze.json", policy)
    rows = []
    for seed in pinned.SEEDS:
        model, folder = load_model(seed, data)
        errors = {}
        with torch.no_grad():
            query, identity, _ = panel.representations(model, "aligned_legacy", data, "fit")
        with np.load(folder / "fit_identity.npz", allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["perts"].astype(str), data["perts"]["fit"])
            for key, value in (("student_query", query), ("identity_z", identity)):
                errors["fit/" + key] = float(np.max(np.abs(value.cpu().numpy() - saved[key])))
        predictions = {}
        for split in ("tune", "hold"):
            predictions[split] = panel.predict(model, "aligned_legacy", data, split)
            with np.load(folder / (split + ".npz"), allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved["perts"].astype(str), predictions[split]["perts"])
                for key in panel.PREDICTION_FIELDS:
                    errors[split + "/" + key] = float(np.max(np.abs(predictions[split][key] - saved[key])))
        if max(errors.values()) > policy["tolerance"]:
            base.write_json(args.out / "FAILED_REPLAY.json", {"seed": seed, "errors": errors})
            raise RuntimeError("Baseline replay failed; no ablation permitted")
        with np.load(data["scoring"], allow_pickle=False) as truth:
            np.testing.assert_array_equal(truth["perts_hold"].astype(str), predictions["hold"]["perts"])
            hold = float(panel.pearson_delta(predictions["hold"]["gene_delta"], truth["global_delta_hold"]))
        tune = float(panel.pearson_delta(predictions["tune"]["gene_delta"], data["truth_tune"]))
        if seed == 123460 and abs(hold - CURRENT) > 1e-9:
            raise RuntimeError(f"Canonical score mismatch {hold}")
        row = {"arm": "CURRENT", "seed": seed, "retrained": False, "changed_components": [],
               "tune_PD": tune, "step02_hold_PD": hold, "step03_hold_PD": hold,
               "readout": "Frozen decoder plus control shift; no separate Step03 calibration",
               "delta_hold": hold - CURRENT, "recovered_fraction": (hold - CURRENT)/(HISTORICAL-CURRENT),
               "checkpoint_sha256": pinned.PINNED_BASELINES[seed],
               "hold_prediction_sha256": base.sha(folder / "hold.npz"),
               "replay_errors": errors, "collapse": panel.collapse_statistics(model, "aligned_legacy", data),
               "query_only_hold_PD": None, "selected_epoch": 16}
        with np.load(data["scoring"], allow_pickle=False) as truth:
            row["query_only_hold_PD"] = float(panel.pearson_delta(predictions["hold"]["gene_delta_q_only"], truth["global_delta_hold"]))
        rows.append(row)
        print("GAP_BASELINE", json.dumps(row), flush=True)
    base.write_json(args.out / "results.json", rows)
    base.write_json(args.out / "input_manifest.json", {"files_sha256": data["hashes"], "roles": data["provenance_roles"]})
    base.write_json(args.out / "runner_verification.json", {"verified": True, "models": 3,
        "max_absolute_error": max(max(r["replay_errors"].values()) for r in rows),
        "source_commit": os.environ["GITHUB_SHA"], "run_id": os.environ["GITHUB_RUN_ID"]})

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = context(args)
    replay(args, data)

if __name__ == "__main__":
    main()
