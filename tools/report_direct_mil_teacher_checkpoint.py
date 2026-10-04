"""Render completed Actions metrics; no model execution."""

import json
from pathlib import Path

root = Path.cwd()
data = (
    root
    / "archive/reports/direct_mil_gap/teacher_checkpoint/teacher-checkpoint-36301383781-1"
)


def read(n):
    return json.loads((data / n).read_text())


rows = read("results.json")
summary = read("summary.json")
freeze = read("tune_freeze.json")
audit = read("teacher_implementation_audit.json")
cloud = read("cloud_results.ref.json")
verification = read("runner_verification.json")
assert (
    verification["verified"]
    and verification["max_absolute_error"] == 0
    and cloud["all_cloud_files_verified"]
)
assert audit["epoch40_parameter_max_error"] == audit["epoch40_keys_max_error"] == 0
by = {r["arm"]: r for r in rows}
variants = ["old_teacher", "teacher10", "teacher15", "teacher25", "teacher40"]
labels = {
    "old_teacher": "Rebuilt Family64 + original teacher25",
    "teacher10": "Rebuilt teacher10",
    "teacher15": "Rebuilt teacher15",
    "teacher25": "Rebuilt teacher25 — matched duration",
    "teacher40": "Rebuilt teacher40 — prior full rebuild",
}
can = lambda v: by[v + "_s123460"]
duration_gain = can("teacher25")["step03_hold_PD"] - can("teacher40")["step03_hold_PD"]
previous_drop = (
    can("old_teacher")["step03_hold_PD"] - can("teacher40")["step03_hold_PD"]
)
remaining_drop = (
    can("old_teacher")["step03_hold_PD"] - can("teacher25")["step03_hold_PD"]
)
mean_duration_gain = (
    summary["variants"]["teacher25"]["mean_HOLD"]
    - summary["variants"]["teacher40"]["mean_HOLD"]
)
selected = summary["selected_overall"]
selected_rows = [r for r in rows if r["variant"] == selected]
lines = [
    "# Teacher checkpoint audit and tuning results",
    "",
    "**A checkpoint-design mismatch was found, but correcting it explains only part of the teacher-stage regression.** The frozen teacher used epoch25. The preceding rebuild forced epoch40 and swept only student duration. That comparison mixed input/teacher reconstruction with teacher training duration. The recorded scores were correct, but they were not a clean population-only estimate.",
    "",
    f"Matching teacher epoch25 raises canonical HOLD from **{can('teacher40')['step03_hold_PD']:.9f}** to **{can('teacher25')['step03_hold_PD']:.9f}**: **{duration_gain:+.9f}**, recovering **{duration_gain / previous_drop:.1%}** of the preceding canonical teacher-stage drop. The remaining matched-duration loss versus the Family64 reference is **{remaining_drop:.9f}**. Across three seeds, epoch25 improves mean HOLD over epoch40 by **{mean_duration_gain:+.9f}**.",
    "",
    "## Implementation audit",
    "",
    "The original `direct_mil_1500_clean_recovery.teacher_bank` function was executed directly on the exact rebuilt arrays. An observer saved checkpoints without changing training mathematics. Its epoch40 parameters, teacher keys and every recorded FIT-LOO score matched the previous implementation exactly: **maximum error0.0**. This rules out a discrepancy in the rewritten training loop on these inputs; it does not validate every upstream reconstruction choice.",
    "",
    "The archived reference teacher metadata and model both record epoch25. Its source teacher_keys.npy SHA256 is e3e36cb29c2544cf00d732bdd22c666cbc2c4736cb01d710972948a799ebedac, matching the immutable current teacher-key artifact. This is the actual reference checkpoint, not just the nominal 40-epoch training budget.",
    "",
    "## Matched panel",
    "",
    "All variants use the rebuilt response basis, donors, targets and Family64; the same PPI112 and frozen control branch; the same scorer and loss; and student epoch16. The original-teacher reference retains its previously trained FIT-only keys. The four rebuilt-teacher variants differ only in teacher checkpoint duration.",
    "",
    "| Variant | Canonical TUNE | Canonical HOLD | Mean TUNE, 3 seeds | Mean HOLD, 3 seeds |",
    "|---|---:|---:|---:|---:|",
]
for v in variants:
    c = can(v)
    m = summary["variants"][v]
    lines.append(
        f"| {labels[v]} | {c['tune_PD']:.9f} | {c['step03_hold_PD']:.9f} | {m['mean_TUNE']:.9f} | {m['mean_HOLD']:.9f} |"
    )
lines += [
    "",
    "The Family64 reference is confirmed across student seeds: **0.588776315 / 0.589047788 / 0.587896850 HOLD**, mean **0.588573651**. That is a repeated result, not a claim about teacher-seed robustness: all three students use one shared original teacher.",
    "",
    "**TUNE selects rebuilt teacher epoch10**, both overall and among fully rebuilt candidates. It improves TUNE over the Family64 reference in all three seeds, but reduces HOLD in all three. Its mean TUNE is **0.365223662** and mean HOLD **0.585017517**, versus **0.364565431 / 0.588573651** for the reference. The Family64 reference was not selected on HOLD; the TUNE winner is recorded explicitly. No production default is modified by this diagnostic.",
    "",
    "Teacher checkpoint tuning therefore does not recover 0.6 on HOLD. The next unresolved issue is why this changed teacher representation improves the selection split while degrading HOLD; that observation alone does not prove a data bug or identify the responsible upstream component. The historical descriptor recipe, control-state predictor and gene-shift regression were not reopened.",
    "",
    "## Every completed arm",
    "",
    "Primary HOLD uses the adopted historical-treated/current-controls truth. Step02 and Step03 are identical because no extra calibration is applied. Original-truth HOLD and recovered fraction use the original0.574751385139 baseline and historical0.602549948887 target.",
    "",
    "| Arm | Student retrained? | TUNE PD | Step02 HOLD | Step03 HOLD | Δ vs paired Family64 | Original-truth HOLD | Original gap recovered |",
    "|---|---|---:|---:|---:|---:|---:|---:|",
]
for r in rows:
    lines.append(
        f"| {r['arm']} | Yes{' (checkpoint reused)' if r['reused_student_checkpoint'] else ''} | {r['tune_PD']:.9f} | {r['step02_hold_PD']:.9f} | {r['step03_hold_PD']:.9f} | {r['delta_hold_vs_paired_Family64_reference']:+.9f} | {r['original_current_truth_hold_PD']:.9f} | {r['original_gap_recovered_fraction']:.2%} |"
    )
lines += [
    "",
    "## Canonical diagnostics",
    "",
    "| Variant | FIT coeff corr | TUNE coeff corr | FIT teacher cosine | Student stable rank | Student pair cosine | Query-only HOLD | Effective donors | Top1 donor mass |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
]
for v in variants:
    r = can(v)
    cr = r["coefficient_row_correlation"]
    q = r["collapse"]["student_query"]
    retr = r["retrieval"]["hold"]
    lines.append(
        f"| {v} | {cr['fit']:.6f} | {cr['tune']:.6f} | {r['teacher_alignment_fit']:.6f} | {q['centered_stable_rank']:.6f} | {q['pairwise_cosine_mean']:.6f} | {r['query_only_hold_PD']:.6f} | {retr['mean_effective_donors_entropy']:.3f} | {retr['mean_top1_mass']:.6f} |"
    )
lines += [
    "",
    "Full per-epoch FIT/TUNE coefficient MSE and correlation loss, FIT identity loss, Family64 and query collapse diagnostics, donor entropy/concentration and family/response logit contributions remain in results.json. Privileged TUNE teacher alignment and identity loss are unavailable by design. Teacher checkpoint diagnostics include separate standardized coefficient MSE, decoded gene MSE, retrieval MSE and correlation loss.",
    "",
    "## Provenance and verification",
    "",
    "- [Actions36301383781](https://github.com/pvd232/rico-rebuild/actions/runs/36301383781): success on mantra-rico-l4-regular-2.",
    "- Executed commit: `14c132e81d00e1d27793c4790de6be2ad4602450`.",
    "- All numerical work ran in Actions; no local training or scoring.",
    "- FIT-only fitting; TUNE-only selection; no FIT+TUNE refit; all new-arm HOLD predictions and ranking frozen before HOLD evaluation.",
    "- Fifteen saved prediction sets and all four teacher checkpoints replayed in a fresh process with maximum error0.0.",
    f"- ViperCloud revision: `{cloud['snapshot']['revision']}`. All {cloud['files']} files verified, {cloud['bytes']} bytes.",
    "- Source arrays are pinned to the full response rebuild run36296604190 and its Viper revision2a03581f8c8ac5de6627da7a430f56f69197ea480636aa35f05968627e935195.",
    "- Full artifacts: [teacher_checkpoint/teacher-checkpoint-36301383781-1](teacher_checkpoint/teacher-checkpoint-36301383781-1).",
    "- Protocol: [TEACHER_CHECKPOINT_PROTOCOL.md](TEACHER_CHECKPOINT_PROTOCOL.md).",
    "- The previous full-rebuild report is retained with a link to this correction; its epoch40 result remains a measured reference, not the isolated effect of population restoration.",
    "",
]
text = "\n".join(lines)
for x, y in [
    ("epoch25", "epoch 25"),
    ("epoch40", "epoch 40"),
    ("epoch10", "epoch 10"),
    ("epoch16", "epoch 16"),
    ("error0.0", "error 0.0"),
    ("original0.574", "original 0.574"),
    ("historical0.602", "historical 0.602"),
    ("Actions363013", "Actions 363013"),
    ("run362966", "run 362966"),
    ("revision2a035", "revision 2a035"),
]:
    text = text.replace(x, y)
(root / "docs/results/direct_mil_gap/TEACHER_CHECKPOINT_RESULTS.md").write_text(text)
selection = {
    "schema_version": 1,
    "purpose": "diagnostic TUNE selection; no production default changed",
    "selected_variant": selected,
    "selected_teacher_epoch": 10,
    "student_epoch": 16,
    "source_commit": "14c132e81d00e1d27793c4790de6be2ad4602450",
    "github_run_id": "36301383781",
    "selection": freeze,
    "summary": summary,
    "snapshot": cloud["snapshot"],
    "artifact_prefix": "experiments/direct_mil_press_graph/36301383781/",
    "teacher": {
        "path": "teachers/10/teacher.pt",
        "sha256": read("teachers/10/metadata.json")["checkpoint_sha256"],
        "keys_path": "teachers/10/keys.npz",
        "keys_sha256": read("teachers/10/metadata.json")["keys_sha256"],
    },
    "student_models": {
        str(r["seed"]): {
            "path": f"arms/{r['arm']}/model.pt",
            "sha256": r["checkpoint_sha256"],
            "HOLD_path": f"arms/{r['arm']}/hold.npz",
            "HOLD_sha256": r["hold_prediction_sha256"],
        }
        for r in selected_rows
    },
    "frozen_control_config": "configs/frozen_direct_mil_current_readout_candidate_2026-09-26.json",
    "feature_hashes": read("protocol.json")["feature_hashes"],
    "implementation_audit": {
        "parameter_error": 0.0,
        "keys_error": 0.0,
        "FIT_history_error": 0.0,
        "checkpoint_mismatch": "reference25 versus previous rebuilt40",
    },
    "verification": {"all_prediction_error": 0.0, "cloud_files_verified": True},
    "caution": "Best TUNE variant loses HOLD to the Family64 reference in all three student seeds; this experiment does not restore 0.6.",
}
(
    root / "configs/diagnostic_direct_mil_teacher_checkpoint_selection_2026-09-27.json"
).write_text(json.dumps(selection, indent=2) + "\n")
for name in ["ALIGNED_POPULATION_RESULTS.md", "RESULTS.md"]:
    p = root / "archive/reports/direct_mil_gap" / name
    s = p.read_text()
    note = """\n\n## Teacher checkpoint audit correction — 2026-09-27\n\nThe actual frozen reference teacher used epoch25; the full rebuild forced epoch40. The original teacher function exactly reproduces the rebuilt epoch40 state (max error0.0), so no training-loop discrepancy was found. Matching teacher epoch25 recovers +0.000307066 canonical HOLD, reaching0.586701119, but remains below the Family64 reference. The reference is now confirmed at mean HOLD0.588573651 over three seeds. TUNE selects rebuilt teacher10, with mean TUNE0.365223662 and mean HOLD0.585017517. See [TEACHER_CHECKPOINT_RESULTS.md](TEACHER_CHECKPOINT_RESULTS.md) for all15 comparisons, the checkpoint confound, and the remaining TUNE/HOLD disagreement.\n"""
    for x, y in [
        ("epoch25", "epoch 25"),
        ("epoch40", "epoch 40"),
        ("error0.0", "error 0.0"),
        ("reaching0.", "reaching 0."),
        ("HOLD0.", "HOLD 0."),
        ("teacher10", "teacher 10"),
        ("TUNE0.", "TUNE 0."),
        ("all15", "all 15"),
    ]:
        note = note.replace(x, y)
    if "## Teacher checkpoint audit correction — 2026-09-27" not in s:
        p.write_text(s + note)
print(
    json.dumps(
        {
            "checkpoint_duration_canonical_gain": duration_gain,
            "fraction_of_previous_canonical_drop_recovered": duration_gain
            / previous_drop,
            "remaining_matched_duration_drop": remaining_drop,
            "mean_duration_gain": mean_duration_gain,
            "summary": summary,
            "cloud": cloud,
        },
        indent=2,
    )
)
