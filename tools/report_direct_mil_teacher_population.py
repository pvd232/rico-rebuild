"""Format already-computed Actions results; no model execution."""

import json
from pathlib import Path

root = Path.cwd()
run = "36303089979"
data = (
    root
    / f"archive/reports/direct_mil_gap/teacher_population/teacher-population-{run}-1"
)
parent = (
    root
    / "archive/reports/direct_mil_gap/teacher_checkpoint/teacher-checkpoint-36301383781-1"
)


def read(name):
    return json.loads((data / name).read_text())


rows = read("results.json")
s = read("summary.json")
v = read("runner_verification.json")
c = read("cloud_results.ref.json")
p = read("protocol.json")
build = read("cell_population_build.json")
freeze = read("tune_freeze.json")
assert (
    v["verified"] and v["max_absolute_error"] == 0.0 and c["all_cloud_files_verified"]
)
pr = {r["arm"]: r for r in json.loads((parent / "results.json").read_text())}
by = {r["arm"]: r for r in rows}
old = by["old_cells_s123460"]
new = by["restored_cells_s123460"]
ref = pr["old_teacher_s123460"]
effect = s["restored_minus_old_mean_HOLD"]
canonical = new["step03_hold_PD"] - old["step03_hold_PD"]
refmean = (
    sum(pr[f"old_teacher_s{x}"]["step03_hold_PD"] for x in [123460, 123461, 123462]) / 3
)
other = s["variants"]["old_cells"]["mean_HOLD"] - refmean
total = s["variants"]["restored_cells"]["mean_HOLD"] - refmean
negative_seeds = sum(
    by[f"restored_cells_s{x}"]["step03_hold_PD"]
    < by[f"old_cells_s{x}"]["step03_hold_PD"]
    for x in [123460, 123461, 123462]
)
interpretation = (
    f"Adding the restored cells improves mean HOLD by {effect:+.9f} in this matched comparison. Their addition therefore does not explain the teacher regression at this fixed representation and training recipe."
    if effect >= 0
    else f"Adding the restored cells reduces mean HOLD by {abs(effect):.9f} in this matched comparison. This measures a harmful population effect conditional on the rebuilt representation and training recipe; it does not attribute every original-versus-rebuilt difference to cells."
)
lines = [
    "# Matched teacher cell-population results",
    "",
    interpretation,
    "",
    f"The canonical population effect is **{canonical:+.9f} HOLD PD**; the mean effect over three student seeds is **{effect:+.9f} HOLD PD** and **{s['restored_minus_old_mean_TUNE']:+.9f} TUNE PD**. These are restored cells minus old cells. Mean TUNE selects **{s['selected']}**; no production default is changed.",
    "",
    f"The population increment accounts for **{effect / total:.1%}** of the matched epoch-25 mean teacher drop from the archived original teacher ({refmean:.9f}) to the rebuilt restored-cell teacher ({s['variants']['restored_cells']['mean_HOLD']:.9f}). The other measured increment is **{other:+.9f}**, approximately **{other / total:.1%}** of that drop. This is a conditional decomposition, not proof that the added cells are intrinsically poor quality. Restored cells reduce HOLD in **{negative_seeds}/3** paired student seeds; one seed changes in the opposite direction.",
    "",
    "## Controlled comparison",
    "",
    "The only upstream intervention is the teacher FIT-cell pool: 197,151 old cells versus 202,537 restored cells. Response210 decoder, donor values and training targets, teacher response64 projection and normalization, Family64, PPI112, teacher seed 123460 and epoch 25, student epoch 16, scorer and control branch all remain fixed. Population-dependent OT and deterministic bag membership are recomputed by the same recipe.",
    "",
    "The old-cell teacher still predicts the same restored-population targets. Its input cell mean is not moved to the restored treated mean. This is a conditional teacher-input ablation, not a fully old-population model. Three student seeds share one teacher per population, so this does not establish teacher-seed robustness.",
    "",
    "| Teacher input | Canonical TUNE PD | Canonical HOLD PD | Mean TUNE PD | Mean HOLD PD |",
    "|---|---:|---:|---:|---:|",
]
for variant, label in [
    ("old_cells", "Old FIT cells"),
    ("restored_cells", "Restored FIT cells"),
]:
    r = by[variant + "_s123460"]
    m = s["variants"][variant]
    lines.append(
        f"| {label} | {r['tune_PD']:.9f} | {r['step03_hold_PD']:.9f} | {m['mean_TUNE']:.9f} | {m['mean_HOLD']:.9f} |"
    )
lines += [
    "",
    "## Where the remaining teacher difference sits",
    "",
    "| Matched epoch-25 path | Mean HOLD PD | Conditional increment |",
    "|---|---:|---:|",
    f"| Archived original teacher with rebuilt student inputs | {refmean:.9f} | Reference |",
    f"| Rebuilt teacher, old FIT cells | {s['variants']['old_cells']['mean_HOLD']:.9f} | {other:+.9f} |",
    f"| Rebuilt teacher, restored FIT cells | {s['variants']['restored_cells']['mean_HOLD']:.9f} | {effect:+.9f} |",
    "",
    "The first increment contains the other teacher reconstruction differences together, including its identity inputs, response projection and targets. It is not a single-factor attribution. The second increment isolates cell population conditional on those rebuilt components. Interactions with the old representation remain unmeasured. The 0.588776315 canonical archived-teacher reference therefore must not be treated as the matched old-cell control.",
    "",
    "## Every completed arm",
    "",
    "Primary HOLD uses the adopted historical-treated/current-controls truth. Step02 and Step03 are equal because no extra calibration is applied. Original-truth recovered fractions use the original 0.574751385139 baseline and 0.602549948887 historical target.",
    "",
    "| Arm | Retrained student? | TUNE PD | Step02 HOLD PD | Step03 HOLD PD | Delta vs paired restored | Original-truth HOLD | Original gap recovered |",
    "|---|---|---:|---:|---:|---:|---:|---:|",
]
for r in rows:
    lines.append(
        f"| {r['arm']} | Yes{' (checkpoint reused)' if r['reused_student_checkpoint'] else ''} | {r['tune_PD']:.9f} | {r['step02_hold_PD']:.9f} | {r['step03_hold_PD']:.9f} | {r['delta_hold_vs_paired_restored']:+.9f} | {r['original_current_truth_hold_PD']:.9f} | {r['original_gap_recovered_fraction']:.2%} |"
    )
lines += [
    "",
    "## Canonical diagnostics",
    "",
    "| Teacher input | FIT coeff corr | TUNE coeff corr | FIT teacher cosine | Student stable rank | Student pair cosine | Query-only HOLD | Effective donors | Top1 mass |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
]
for r in [old, new]:
    q = r["collapse"]["student_query"]
    rt = r["retrieval"]["hold"]
    cr = r["coefficient_row_correlation"]
    lines.append(
        f"| {r['variant']} | {cr['fit']:.6f} | {cr['tune']:.6f} | {r['teacher_alignment_fit']:.6f} | {q['centered_stable_rank']:.6f} | {q['pairwise_cosine_mean']:.6f} | {r['query_only_hold_PD']:.6f} | {rt['mean_effective_donors_entropy']:.3f} | {rt['mean_top1_mass']:.6f} |"
    )
lines += [
    "",
    "Per-epoch student FIT/TUNE coefficient MSE and correlation loss, FIT identity loss, donor entropy/concentration and family/response logit contributions are in results.json. Privileged TUNE teacher alignment/identity loss are unavailable by design. Teacher metadata records original-loop history and separate final loss terms.",
    "",
    "## Input checks and provenance",
    "",
    f"- Perturbations with unchanged cell population: {build['unchanged_perturbations']}; maximum saved-versus-rebuilt bag error: {build['unchanged_population_bag_max_error']:.9g}.",
    f"- Old-population projected residual mean error: {build['old_projected_residual_mean_max_error']:.9g}; control OT mean error: {build['old_OT_anchor_max_error']:.9g}.",
    f"- Saved bag cells: {build['old_bag_cells']} old and {build['restored_bag_cells']} restored; both use the same cap of 192 cells per perturbation.",
    "- The build JSON field same_selected_cell_fraction measures position-wise bag ID equality; it is not set overlap.",
    "- All restored-reference FIT/TUNE/HOLD prediction fields are byte-identical to the preceding experiment.",
    "- Fresh-process replay of all six students and both teacher key sets: maximum error 0.0.",
    "- FIT-only fitting; TUNE-only selection; no FIT+TUNE refit; HOLD truth opened only after every new prediction and TUNE ranking was frozen. No deployed control-state or gene-shift refit.",
    f"- [Actions {run}](https://github.com/pvd232/rico-rebuild/actions/runs/{run}), source commit `{p['source_commit']}`; all model execution on the self-hosted L4.",
    f"- ViperCloud revision `{c['snapshot']['revision']}`; all {c['files']} files verified, {c['bytes']} bytes.",
    f"- [Complete JSON results and input manifests](teacher_population/teacher-population-{run}-1).",
    "- [Predeclared protocol](TEACHER_POPULATION_PROTOCOL.md).",
    "- Initial run 36302620833 stopped before teacher training because the harness unpacked its context tuple incorrectly. The corrected run fixes the indexing and uses four FIT-only readers to reduce atlas I/O time; the experimental comparison is unchanged.",
    "",
]
(root / "docs/results/direct_mil_gap/TEACHER_POPULATION_RESULTS.md").write_text(
    "\n".join(lines)
)
selected = s["selected"]
selected_rows = [r for r in rows if r["variant"] == selected]
config = {
    "purpose": "diagnostic TUNE selection only; no production default changed",
    "selected_variant": selected,
    "teacher_epoch": 25,
    "student_epoch": 16,
    "github_run_id": run,
    "source_commit": p["source_commit"],
    "snapshot": c["snapshot"],
    "artifact_prefix": f"experiments/direct_mil_press_graph/{run}/",
    "selection": freeze,
    "summary": s,
    "teacher": {
        "path": f"teachers/{selected}/teacher.pt",
        **read(f"teachers/{selected}/metadata.json"),
    },
    "students": {
        str(r["seed"]): {
            "path": f"arms/{r['arm']}/model.pt",
            "sha256": r["checkpoint_sha256"],
            "hold_prediction_sha256": r["hold_prediction_sha256"],
        }
        for r in selected_rows
    },
    "input_manifest": read("input_manifest.json"),
    "verification": {
        "verified": True,
        "max_absolute_error": 0.0,
        "all_cloud_files_verified": True,
    },
}
(
    root / "configs/diagnostic_direct_mil_teacher_population_selection_2026-09-27.json"
).write_text(json.dumps(config, indent=2) + "\n")
index = root / "docs/results/direct_mil_gap/RESULTS.md"
text = index.read_text()
heading = "## Matched teacher cell-population result — 2026-09-27"
if heading not in text:
    index.write_text(
        text
        + "\n\n"
        + heading
        + "\n\n"
        + interpretation
        + f" Three-seed mean HOLD: old cells {s['variants']['old_cells']['mean_HOLD']:.9f}, restored cells {s['variants']['restored_cells']['mean_HOLD']:.9f}. See [TEACHER_POPULATION_RESULTS.md](TEACHER_POPULATION_RESULTS.md) for the controlled comparison and all six arms.\n"
    )
print(
    json.dumps(
        {
            "summary": s,
            "canonical_population_effect": canonical,
            "other_teacher_differences_mean_HOLD": other,
            "build": build,
            "cloud": c,
        },
        indent=2,
    )
)
