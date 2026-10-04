"""Pin the TUNE-selected readout using recorded, cloud-verified run results."""

import json
import statistics
from pathlib import Path

root = Path("archive/reports/direct_mil_gap/crossfit")
parent = Path("configs/frozen_direct_mil_modern_family_candidate_2026-09-27.json")
prior = json.loads(parent.read_text())
screen = "36337302608"
confirm = "36337643480"
read = lambda run, name: json.loads((root / run / name).read_text())
freeze = read(confirm, "tune_freeze.json")
assert freeze["selected"] == "OOF_lower_shrink" and freeze["promotion_gate_passed"]
rows = [
    {**r, "run": run}
    for run in (screen, confirm)
    for r in read(run, "results.json")
    if r["mode"] == "OOF_lower_shrink"
]
assert len(rows) == 3
per = {}
for r in rows:
    cloud = read(r["run"], "cloud_results.ref.json")
    assert cloud["all_cloud_files_verified"]
    assert read(r["run"], "runner_verification.json")["maximum_absolute_error"] == 0.0
    per[str(r["seed"])] = {
        "upstream": prior["per_seed"][str(r["seed"])],
        "readout_source_commit": r["source_commit"],
        "github_run_id": r["run"],
        "readout_viper": cloud["snapshot"],
        "readout_checkpoint": "experiments/direct_mil_press_graph/"
        + r["run"]
        + "/arms/"
        + r["arm"]
        + "/calibration.npz",
        "readout_checkpoint_sha256": r["calibration_sha256"],
        "HOLD_prediction": "experiments/direct_mil_press_graph/"
        + r["run"]
        + "/arms/"
        + r["arm"]
        + "/hold.npz",
        "HOLD_prediction_sha256": r["HOLD_prediction_sha256"],
        "TUNE_PD": r["TUNE_PD"],
        "Step02_HOLD_PD": r["Step02_HOLD_PD"],
        "Step03_HOLD_PD": r["Step03_HOLD_PD"],
        "original_truth_HOLD_PD": r["original_truth_HOLD_PD"],
    }
cfg = {
    "selected": "OOF_lower_shrink",
    "selection_metric": "mean TUNE across predeclared three paired seeds",
    "upstream_config": str(parent),
    "upstream_viper": prior["viper"],
    "canonical_seed": 123460,
    "readout": {
        "features": ["retrieved_coefficient210", "frozen_predicted_control20"],
        "FIT_prediction_training": "three perturbation folds, response-path cross-fitting conditional on the fixed control system",
        "ridge_alpha": 1400.0,
        "shrink": 0.20,
        "per_gene_slopes": False,
        "intercept": True,
    },
    "TUNE_mean": statistics.mean(r["TUNE_PD"] for r in rows),
    "HOLD_mean": statistics.mean(r["Step03_HOLD_PD"] for r in rows),
    "per_seed": per,
    "controls": "Existing control system/ctrl19 frozen; no refit",
    "FIT_plus_TUNE_refit": False,
    "HOLD_response_truth_before_arm_freeze": False,
    "limitations": [
        "TUNE improvement only: paired mean HOLD falls by0.000147938214; this is not recovered historical HOLD gap",
        "OOF training models have951/952 donors; inference uses the original1427-donor model",
        "Conditional response-path cross-fitting, not a cross-fitted control predictor",
    ],
    "status": "Frozen TUNE-selected research candidate; prior immutable candidate remains separately pinned",
    "protocol": "docs/results/direct_mil_gap/DIRECT_MIL_CROSSFIT_PROTOCOL.md",
    "report": "docs/results/direct_mil_gap/CROSSFIT_RESULTS.md",
}
path = Path("configs/frozen_direct_mil_crossfit_readout_candidate_2026-09-27.json")
path.write_text(json.dumps(cfg, indent=2) + "\n")
print(path)
