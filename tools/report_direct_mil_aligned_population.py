"""Format already computed Actions metrics; never trains or scores models."""

import json
from pathlib import Path
from statistics import mean

ROOT = Path.cwd()
DATA = (
    ROOT
    / "archive/reports/direct_mil_gap/aligned_population/aligned-population-36296604190-1"
)


def read(name):
    return json.loads((DATA / name).read_text())


rows = read("results.json")
freeze = read("tune_freeze.json")
receipt = read("cloud_results.ref.json")
replay = read("runner_verification.json")
assert (
    replay["verified"]
    and replay["max_absolute_error"] == 0
    and receipt["all_cloud_files_verified"]
)
epoch = freeze["selected_epoch"]
chosen = [r for r in rows if r["selected_by_TUNE"]]
assert epoch == 16 and len(chosen) == 3
canonical = next(r for r in chosen if r["seed"] == 123460)
frozen = [r for r in rows if r["variant"] == "response_frozen"]
by = {r["arm"]: r for r in rows}
curve = []
for e in (8, 16, 32, 48, 64, 80, 96):
    a = [r for r in rows if r["variant"] == "full" and r["selected_epoch"] == e]
    curve.append(
        {
            "epoch": e,
            "mean_tune": mean(r["tune_PD"] for r in a),
            "mean_hold": mean(r["step03_hold_PD"] for r in a),
        }
    )
summary = {
    "selected_epoch": epoch,
    "canonical_TUNE": canonical["tune_PD"],
    "canonical_HOLD": canonical["step03_hold_PD"],
    "mean_TUNE": mean(r["tune_PD"] for r in chosen),
    "mean_HOLD": mean(r["step03_hold_PD"] for r in chosen),
    "mean_TUNE_gain_vs_frozen_response": mean(r["tune_PD"] for r in chosen)
    - mean(r["tune_PD"] for r in frozen),
    "mean_HOLD_gain_vs_frozen_response": mean(r["step03_hold_PD"] for r in chosen)
    - mean(r["step03_hold_PD"] for r in frozen),
    "remaining_HOLD_gap_to_historical": 0.6084864347447181
    - canonical["step03_hold_PD"],
    "family_conditional_HOLD": by["family_s123460_e16"]["step03_hold_PD"]
    - by["response_s123460_e16"]["step03_hold_PD"],
    "teacher_conditional_HOLD": canonical["step03_hold_PD"]
    - by["family_s123460_e16"]["step03_hold_PD"],
    "family_conditional_TUNE": by["family_s123460_e16"]["tune_PD"]
    - by["response_s123460_e16"]["tune_PD"],
    "teacher_conditional_TUNE": canonical["tune_PD"]
    - by["family_s123460_e16"]["tune_PD"],
    "curve": curve,
    "viper": receipt,
    "checkpoints": {
        str(r["seed"]): {
            "model": r["checkpoint_sha256"],
            "hold": r["hold_prediction_sha256"],
        }
        for r in chosen
    },
}
(DATA / "analysis_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
lines = [
    "# Complete MIL response-population alignment",
    "",
    "The student architecture is retained, but its weights are retrained. The complete response-path rebuild is finished. It does **not** restore the historical 0.608486 HOLD result. The canonical Family64-only increment is positive, while the subsequent teacher-stage rebuild lowers HOLD. Model/checkpoint selection remains TUNE-only.",
    "",
    f"The fully aligned epoch **{epoch}** candidate has canonical TUNE **{canonical['tune_PD']:.9f}**, canonical HOLD **{canonical['step03_hold_PD']:.9f}**, and three-seed mean HOLD **{summary['mean_HOLD']:.9f}**. Its three-seed mean TUNE is **{summary['mean_TUNE']:.9f}**, a change of **{summary['mean_TUNE_gain_vs_frozen_response']:+.9f}** versus the response-only frozen-student comparator. Mean HOLD changes by **{summary['mean_HOLD_gain_vs_frozen_response']:+.9f}**. This is a small TUNE advantage alongside a HOLD regression, not evidence of recovery toward 0.608. The canonical remaining gap is **{summary['remaining_HOLD_gap_to_historical']:.9f}**.",
    "",
    "All primary results use the adopted historical-treated/current-controls evaluation population. Original-current-truth HOLD is also reported separately; changes in evaluation truth are not model improvements. Step02 and Step03 scores coincide because this candidate adds no calibration layer.",
    "",
    "## What was rebuilt",
    "",
    "| Component | State |",
    "|---|---|",
    "| Response210 SVD basis and decoder | Exact deterministic FIT-only rebuild from run 36291627460, reused by hash |",
    "| FIT donor values and supervised coefficient targets | Restored FIT treated population, rebuilt coefficient coordinates |",
    "| Family64 target SVD64 | Rebuilt centered, whitened FIT-only coefficient reduction |",
    "| Family64 predictor and MIL family similarity | Same four-source current grouped-ridge recipe refitted on the new targets |",
    "| Teacher response SVD64 and scaling | Rebuilt uncentered FIT-only reduction; same original decoder ridge projection |",
    "| Teacher FIT bags | All 202,537 FIT cells eligible before deterministic 192-cell maximum sampling; 172,232 selected bag cells |",
    "| Teacher | Same architecture and objective, fresh deterministic initialization, fixed 40-epoch budget |",
    "| Student | Same 176→256→256→128 architecture, freshly trained; three seeds and seven checkpoints |",
    "| PPI112 | Unchanged external-only input |",
    "| Control programs, cluster predictor, ctrl19/control20 and gene-shift ridge | Unchanged; alpha10000 and exact saved deployment predictions retained |",
    "| Control predictor’s original Family64 input branch | Intentionally retained to preserve its frozen outputs; rebuilt Family64 is used by MIL |",
    "| Scorer and loss | Unchanged: T=.20, family weight4, all FIT donors; coefficient MSE + .20 correlation loss + identity cosine loss |",
    "| Response gene panel and splits | Fixed benchmark axes |",
    "",
    "## Canonical cumulative comparison",
    "",
    "| Change | TUNE PD | HOLD PD | Conditional HOLD change |",
    "|---|---:|---:|---:|",
]
prev = None
for name, label in [
    ("response_frozen_s123460_e16", "Rebuilt Response210/donors, old frozen student"),
    ("response_s123460_e16", "Also retrain student against rebuilt FIT targets"),
    ("family_s123460_e16", "Also rebuild Family64, retain old teacher"),
    ("full_s123460_e16", "Also rebuild response64/bags/teacher; fully aligned"),
]:
    r = by[name]
    delta = 0 if prev is None else r["step03_hold_PD"] - prev
    lines.append(
        f"| {label} | {r['tune_PD']:.9f} | {r['step03_hold_PD']:.9f} | {delta:+.9f} |"
    )
    prev = r["step03_hold_PD"]
lines += [
    "",
    f"Rebuilding Family64 adds **{summary['family_conditional_HOLD']:+.9f} HOLD** at the canonical seed. Rebuilding the teacher stage then changes HOLD by **{summary['teacher_conditional_HOLD']:+.9f}** and TUNE by **{summary['teacher_conditional_TUNE']:+.9f}**. These are conditional comparisons, not additive independent attributions. The teacher-stage intervention includes its response SVD, cell inputs and learned weights; this panel does not identify which of those causes the regression. Family64-only has been tested here at the canonical seed, so its gain is not yet a three-seed claim.",
    "",
    "## Checkpoint selection",
    "",
    "Epoch16 was selected by the highest mean TUNE across seeds123460/123461/123462. All predictions and this ranking were frozen before opening new-arm HOLD labels. No HOLD-driven reranking or FIT+TUNE refit occurred. The teacher used a fixed 40-epoch endpoint rather than selecting its checkpoint on FIT-LOO score. Longer student training reduced mean TUNE.",
    "",
    "| Epoch | Mean TUNE PD | Mean HOLD PD | Selected |",
    "|---|---:|---:|---|",
]
for r in curve:
    lines.append(
        f"| {r['epoch']} | {r['mean_tune']:.9f} | {r['mean_hold']:.9f} | {'Yes' if r['epoch'] == epoch else ''} |"
    )
lines += [
    "",
    "## All completed arms and checkpoints",
    "",
    "The first delta column uses the same adopted-population canonical response-only baseline, 0.587778634603. The original-truth delta uses the exact immutable baseline 0.574751385139. Recovered fraction is separately evaluated against that original-truth historical gap; it must not be mixed with the adopted-population scores.",
    "",
    "| Arm | Retrained? | TUNE PD | Step02 HOLD PD | Step03 HOLD PD | Δ vs 0.587779 | Original-truth HOLD PD | Original-truth Δ vs 0.574751 | Original gap recovered |",
    "|---|---|---:|---:|---:|---:|---:|---:|---:|",
]
for r in rows:
    frac = r["delta_hold_vs_original_0574751"] / (
        0.6025499488874759 - 0.574751385138619
    )
    lines.append(
        f"| {r['arm']} | {'Yes' if r['retrained'] else 'No'} | {r['tune_PD']:.9f} | {r['step02_hold_PD']:.9f} | {r['step03_hold_PD']:.9f} | {r['delta_hold_vs_response_frozen_canonical']:+.9f} | {r['original_current_truth_hold_PD']:.9f} | {r['delta_hold_vs_original_0574751']:+.9f} | {frac:.2%} |"
    )
lines += [
    "",
    "## Diagnostics and interpretation",
    "",
    "| Canonical arm | FIT coefficient corr | TUNE coefficient corr | FIT teacher cosine | Family stable rank | Family pair cosine | HOLD query-only PD | Effective donors | Top donor mass |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
]
for name in [
    "response_frozen_s123460_e16",
    "response_s123460_e16",
    "family_s123460_e16",
    "full_s123460_e16",
]:
    r = by[name]
    c = r["collapse"]["identity_z"]
    q = r["retrieval"]["hold"]
    cr = r["coefficient_row_correlation"]
    lines.append(
        f"| {name} | {cr['fit']:.6f} | {cr['tune']:.6f} | {r['teacher_alignment_fit']:.6f} | {c['centered_stable_rank']:.6f} | {c['pairwise_cosine_mean']:.6f} | {r['query_only_hold_PD']:.6f} | {q['mean_effective_donors_entropy']:.3f} | {q['mean_top1_mass']:.6f} |"
    )
lines += [
    "",
    "The JSON results retain per-epoch FIT/TUNE coefficient MSE and correlation loss, FIT identity loss, student-query stable rank/cosine, retrieval entropy/concentration, and family/response logit contributions for every arm. TUNE teacher alignment and identity loss are unavailable because this strict build creates no privileged TUNE teacher embedding. FIT diagnostics are in-sample identities with self-donor exclusion, not fully cross-fitted estimates. Three student seeds share one freshly trained canonical teacher, so this does not estimate teacher-initialization variability.",
    "",
    "## Cell matching and the closed control branch",
    "",
    "The 5,386 restored-only FIT cells were projected through the existing control program bank; shared-cell control coefficients were reused. Original Sinkhorn matching was recomputed, then each perturbation’s cell-level control barycenters were centered to its existing matched-control mean. This preserves within-perturbation cell variation while making teacher residual means agree with the response targets and keeping the adopted gene-shift reference fixed. It is an explicitly constrained reconstruction, not an unconstrained control-system rebuild.",
    "",
    "Old-population projected OT mean replay: maximum error 0.000005722046. Restored residual mean versus rebuilt target: maximum error 0.000003680587. The anchoring correction had response64 RMS 0.010040264 and maximum absolute value 0.472686768. No control program, cluster predictor, control prediction or gene-shift coefficient was refitted.",
    "",
    "## Validation and provenance",
    "",
    "- Original three-seed checkpoint replay: max error0.0. Canonical original HOLD0.574751385139.",
    "- Unchanged Family64 builder versus cached FIT/TUNE/HOLD features: max error0.0.",
    "- Response-only student retraining versus preceding selected 16-epoch model: max parameter error0.0.",
    "- Fresh-process replay of all26 arm/checkpoint predictions and teacher keys: max error0.0.",
    "- FIT-only fitting; TUNE selection only; no FIT+TUNE refit; no new-arm HOLD truth before freeze. The prior immutable baseline replay is explicitly exempted.",
    "- Builder run [36295964634](https://github.com/pvd232/rico-rebuild/actions/runs/36295964634), commit2588e2919d2a7e3b3755ebb2d38976e183a82885. It stopped before teacher training because two saved string arrays used object dtype.",
    "- Continuation run [36296604190](https://github.com/pvd232/rico-rebuild/actions/runs/36296604190), commit1699a94a47dfce45b8d0017db980a58e9070ab5f. Hash-pinned features were reused; only those string arrays were converted to Unicode, with numerical byte parity checked.",
    f"- ViperCloud revision `{receipt['snapshot']['revision']}`; all {receipt['files']} cloud files verified ({receipt['bytes']} bytes).",
    f"- Canonical selected checkpoint SHA256 `{canonical['checkpoint_sha256']}`.",
    f"- Canonical HOLD prediction SHA256 `{canonical['hold_prediction_sha256']}`.",
    "- Full component hashes, source references, controls freeze, prediction hashes, checkpoint curves and loss histories are under [aligned_population/aligned-population-36296604190-1](aligned_population/aligned-population-36296604190-1).",
    "- Rebuild protocol: [ALIGNED_POPULATION_PROTOCOL.md](ALIGNED_POPULATION_PROTOCOL.md).",
    "",
    "The fully aligned candidate is recorded separately from immutable earlier candidates. Its small mean-TUNE advantage does not establish a robust improvement, and the teacher-stage regression remains a measured unresolved problem. The original old student was a useful comparator, not carried into this newly trained response-path candidate.",
    "",
]
(ROOT / "docs/results/direct_mil_gap/ALIGNED_POPULATION_RESULTS.md").write_text(
    "\n".join(lines)
)
build = read("build_complete.json")
teacher = read("teacher_build.json")
config = {
    "schema_version": 1,
    "name": "fully_aligned_response_population",
    "selected_variant": "full",
    "selected_epoch": epoch,
    "canonical_seed": 123460,
    "seeds": [123460, 123461, 123462],
    "source_commit": "1699a94a47dfce45b8d0017db980a58e9070ab5f",
    "github_run_id": "36296604190",
    "builder_source_commit": "2588e2919d2a7e3b3755ebb2d38976e183a82885",
    "builder_run_id": "36295964634",
    "population_contract": "historical_treated_current_controls_v1",
    "student_architecture_retained": True,
    "student_weights_retrained": True,
    "selection": {
        "metric": "mean TUNE PearsonDelta across three student seeds",
        "eligible_variant": "fully aligned response path",
        "curve": curve,
        "HOLD_used": False,
    },
    "metrics": summary,
    "legality": canonical["legality"],
    "snapshot": receipt["snapshot"],
    "artifact_prefix": "experiments/direct_mil_press_graph/36296604190/",
    "models": {
        str(r["seed"]): {
            "path": f"arms/{r['arm']}/model.pt",
            "sha256": r["checkpoint_sha256"],
            "hold_prediction_path": f"arms/{r['arm']}/hold.npz",
            "hold_prediction_sha256": r["hold_prediction_sha256"],
        }
        for r in chosen
    },
    "teacher": {
        "path": "teacher.pt",
        "sha256": teacher["checkpoint_sha256"],
        "epoch": 40,
        "policy": teacher["selection"],
    },
    "response_artifacts": build["files_sha256"],
    "frozen_control_config": "configs/frozen_direct_mil_current_readout_candidate_2026-09-26.json",
    "control_boundary": "Existing cluster predictions, original control-predictor input branch, matched-control means and alpha10000 gene-shift ridge fixed. Restored teacher cell OT centered to those means.",
    "readout": "Rebuilt coefficient decoder plus frozen gene shift; no added Step03",
    "baseline_comparator": "configs/frozen_direct_mil_response_population_candidate_2026-09-26.json",
    "verification": {
        "all_predictions_and_teacher_keys_max_error": 0.0,
        "cloud_files_verified": True,
    },
    "limitations": [
        "Family64-only gain measured at canonical seed only",
        "Teacher-stage regression unresolved",
        "Three student seeds share one canonical rebuilt teacher",
        "Does not recover historical 0.608486 HOLD",
    ],
}
(
    ROOT / "configs/frozen_direct_mil_aligned_population_candidate_2026-09-27.json"
).write_text(json.dumps(config, indent=2) + "\n")
print(json.dumps(summary, indent=2))
print(
    "DIAGNOSTICS",
    json.dumps(
        {
            r["arm"]: {
                "coefficient_corr": r["coefficient_row_correlation"],
                "alignment": r["teacher_alignment_fit"],
                "query_only_hold": r["query_only_hold_PD"],
                "identity": r["collapse"]["identity_z"],
                "query": r["collapse"]["student_query"],
                "retrieval_hold": r["retrieval"]["hold"],
            }
            for r in rows
            if r["seed"] == 123460 and r["selected_epoch"] == 16
        },
        indent=2,
    ),
)
