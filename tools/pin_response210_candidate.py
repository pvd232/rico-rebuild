"""Pin the user-approved, TUNE-positive response210 teacher intervention."""

import argparse
import json
import statistics
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--confirmation-run")
args = p.parse_args()
root = Path("archive/reports/direct_mil_gap/crossfit")
parent_path = Path("configs/frozen_direct_mil_modern_family_candidate_2026-09-27.json")
parent = json.loads(parent_path.read_text())
screen = "36338248321"
mode = "response_complement146"
read = lambda run, name: json.loads((root / run / name).read_text())
runs = [screen] + ([args.confirmation_run] if args.confirmation_run else [])
rows = [
    (run, row)
    for run in runs
    for row in read(run, "results.json")
    if row["variant"] == mode
]
canonical = next(row for run, row in rows if row["seed"] == 123460)
baseline = parent["per_seed"]["123460"]
assert canonical["tune_PD"] > baseline["TUNE_PD"]
assert read(screen, "teacher_verification.json")["maximum_absolute_error"] == 0.0
per_seed = {}
for run, row in rows:
    cloud = read(run, "cloud_results.ref.json")
    assert cloud["all_cloud_files_verified"]
    assert read(run, "runner_verification.json")["maximum_absolute_error"] == 0.0
    prefix = f"experiments/direct_mil_press_graph/{run}/arms/{row['arm']}"
    per_seed[str(row["seed"])] = {
        "source_commit": row["source_commit"],
        "github_run_id": run,
        "viper": cloud["snapshot"],
        "student_checkpoint": prefix + "/model.pt",
        "checkpoint_sha256": row["checkpoint_sha256"],
        "HOLD_prediction": prefix + "/hold.npz",
        "HOLD_prediction_sha256": row["hold_prediction_sha256"],
        "TUNE_PD": row["tune_PD"],
        "HOLD_PD": row["step03_hold_PD"],
        "original_truth_HOLD_PD": row["original_truth_hold_PD"],
        "input_artifact_hashes": row["input_artifact_hashes"],
    }
prefix = f"experiments/direct_mil_press_graph/{screen}/teachers/{mode}"
cfg = {
    "schema_version": 1,
    "name": "response210_teacher",
    "status": "Promoted experimental candidate at user direction",
    "selected": mode + ":none",
    "canonical_seed": 123460,
    "student_epoch": 16,
    "teacher_epoch": 10,
    "source_commit": canonical["source_commit"],
    "github_run_id": screen,
    "viper": read(screen, "cloud_results.ref.json")["snapshot"],
    "upstream_config": str(parent_path),
    "upstream_viper": parent["viper"],
    "population_contract": parent["population_contract"],
    "changed_components": [
        "teacher.cell_information.response_complement146",
        "student.retrained_against_changed_teacher",
    ],
    "teacher": {
        "cell_input_width": 210,
        "conditioning_width": 64,
        "identity_width": 128,
        "construction": "Existing cell-response64 unchanged; append its orthogonal146-D complement from the same FIT-only response210 basis",
        "initialization": "Original teacher weights copied; added input columns initialized to zero",
        "checkpoint": prefix + "/teacher.pt",
        "checkpoint_sha256": canonical["teacher_checkpoint_sha256"],
        "keys": prefix + "/keys.npz",
        "keys_sha256": canonical["teacher_keys_sha256"],
        "bags": prefix + "/bags.npz",
        "bags_sha256": canonical["input_artifact_hashes"]["probe_bags"],
    },
    "selection": {
        "rule": "TUNE-positive paired comparison versus the immutable reference; user waived the minimum-effect screening cutoff and requested promotion",
        "canonical_TUNE_delta": canonical["tune_PD"] - baseline["TUNE_PD"],
        "canonical_HOLD_delta": canonical["step03_hold_PD"] - baseline["HOLD_PD"],
        "original_minimum_TUNE_delta": 0.0002,
        "screening_cutoff_waived_by_user": True,
        "canonical_TUNE_and_HOLD_available_at_promotion": True,
        "original_screen_freeze_preserved": f"{root}/{screen}/tune_freeze.json",
        "confirmation_policy": "Two additional fixed student seeds for robustness; no parameter or epoch reselection",
    },
    "metrics": {
        "canonical_TUNE": canonical["tune_PD"],
        "canonical_HOLD": canonical["step03_hold_PD"],
        "mean_TUNE": statistics.mean(row["tune_PD"] for _, row in rows),
        "mean_HOLD": statistics.mean(row["step03_hold_PD"] for _, row in rows),
        "n_seeds": len(rows),
        "canonical_remaining_gap_to_historical": 0.6084864347447181
        - canonical["step03_hold_PD"],
    },
    "architecture": parent["architecture"],
    "scorer": parent["scorer"],
    "loss": parent["loss"],
    "readout": parent["readout"],
    "control_branch": parent["control_branch"],
    "inherited_inputs": parent["inputs"],
    "per_seed": per_seed,
    "legality": {
        "FIT_used_for_fitting": True,
        "FIT_plus_TUNE_refit": False,
        "TUNE_used_for_fitting": False,
        "HOLD_used_for_fitting": False,
        "HOLD_response_truth_access_before_prediction_freeze": False,
    },
    "replay": {"student_max_abs_error": 0.0, "teacher_keys_max_abs_error": 0.0},
    "metadata_correction": "The original screen results used a cell_normalization prefix in changed_components. This arm changes cell information; raw run records remain unmodified.",
    "report": "docs/results/direct_mil_gap/TEACHER_PROBE_RESULTS.md",
}
cfg["architecture"] = {
    **cfg["architecture"],
    "teacher": "response210 teacher, 64-D Family conditioning, epoch10",
}
path = Path("configs/frozen_direct_mil_teacher_response210_candidate_2026-09-27.json")
path.write_text(json.dumps(cfg, indent=2) + "\n")
print(path, cfg["metrics"])
