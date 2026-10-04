import json
from pathlib import Path

root = Path("archive/reports/direct_mil_gap")


def folder(group, run):
    return root / group / f"{group.replace('_', '-')}-{run}-1"


paths = {
    "screen": root / "teacher_closure/teacher-closure-36303982311-1",
    "interactions": root / "teacher_interactions/teacher-interactions-36304741914-1",
    "seeds": root / "teacher_seed/teacher-seed-36305056518-1",
    "frames": root / "teacher_frames/teacher-frames-36305454099-1",
    "duration": root / "teacher_checkpoint/teacher-checkpoint-36301383781-1",
    "population": root / "teacher_population/teacher-population-36303089979-1",
}


def read(group, name):
    return json.loads((paths[group] / name).read_text())


summary = read("interactions", "summary.json")["variants"]
factor = read("interactions", "factorial_accounting.json")
seeds = read("seeds", "seed_summary.json")
frames = read("frames", "summary.json")["variants"]
duration = read("duration", "summary.json")["variants"]
population = read("population", "summary.json")
# All arithmetic below formats already completed Actions metrics; no model execution.
new40 = duration["teacher40"]["mean_HOLD"]
new25 = duration["teacher25"]["mean_HOLD"]
oldcells = summary["rebuilt_recomputed_residuals"]["mean_HOLD"]
archived = summary["rebuilt_archived_residuals"]["mean_HOLD"]
oldteacher = summary["original_replay"]["mean_HOLD"]
path = [
    ("Fully rebuilt teacher, restored cells, epoch40", new40),
    ("Match original teacher duration: epoch25", new25),
    ("Use original FIT cell population, otherwise rebuilt", oldcells),
    ("Use exact archived residual bytes on those same cells", archived),
    (
        "Restore original reconstruction targets/decoder",
        summary["old_targets"]["mean_HOLD"],
    ),
    (
        "Also restore original response projection/normalization",
        summary["old_projection_targets"]["mean_HOLD"],
    ),
    ("Also restore original teacher family input", oldteacher),
]
loss = oldteacher - new40
lines = [
    "# Rebuilt-teacher regression: resolved experimental accounting",
    "",
    "The regression is real, but it is not explained by a broken teacher implementation or by the added cells alone. The original modern teacher reconstructs with **0.0 parameter error and 0.0 key error**. The full three-factor experiment identifies a large interaction between the teacher family input and response projection. Initialization changes its size, but the fully rebuilt teacher loses HOLD for each of three paired teacher seeds. Orthogonal coordinate alignment does not restore a TUNE improvement.",
    "",
    "All scores here use the adopted **historical treated / current control evaluation population**. “Original teacher” means the modern frozen baseline teacher, not the July historical teacher behind 0.60255. Students use the rebuilt response basis, FIT donor values, FIT targets and current rebuilt Family64; the cluster predictor, ctrl19 and retuned gene-shift regression remain frozen.",
    "",
    "## Exact waterfall for the observed regression",
    "",
    "These are means over the same three student seeds. Teacher seed123460 is fixed. The targets → projection → identity order was committed using the single-factor **TUNE** effects before evaluating the three new cumulative combinations. This ordering is an attribution convention; the conditional increments are measured, not assumed additive standalone effects.",
    "",
    "| Intervention | Mean HOLD PD | Conditional change | Share of observed regression |",
    "|---|---:|---:|---:|",
]
prev = None
for name, value in path:
    delta = None if prev is None else value - prev
    lines.append(
        f"| {name} | {value:.9f} | {'—' if delta is None else f'{delta:+.9f}'} | {'—' if delta is None else f'{100 * delta / loss:.1f}%'} |"
    )
    prev = value
lines += [
    "",
    f"Total recovered difference: **{loss:.9f}**. Duration explains {100 * (new25 - new40) / loss:.1f}%; cell-population/bag construction explains {100 * (oldcells - new25) / loss:.1f}%; the remaining coupled teacher inputs explain {100 * (oldteacher - oldcells) / loss:.1f}%. Recomputing OT/residuals on the same original cells contributes only **{archived - oldcells:+.9f}**. The reported population effect includes the consequent OT and deterministic bag selection; it does not show that the additional cells are intrinsically poor quality.",
    "",
    "## Full teacher-input factorial",
    "",
    "Zero denotes a rebuilt component; a restored component uses its exact original modern counterpart. All eight corners use the same original FIT cells, teacher epoch25 and identical rebuilt student stack.",
    "",
    "| Restored teacher components | Mean TUNE PD | Mean HOLD PD | Change from all-rebuilt inputs |",
    "|---|---:|---:|---:|",
]
labels = {
    "rebuilt_archived_residuals": "None",
    "old_identity": "Family input only",
    "old_projection": "Response projection only",
    "old_targets": "Reconstruction targets/decoder only",
    "old_identity_projection": "Family input + response projection",
    "old_identity_targets": "Family input + targets/decoder",
    "old_projection_targets": "Response projection + targets/decoder",
    "original_replay": "All three",
}
for v, label in labels.items():
    r = summary[v]
    lines.append(
        f"| {label} | {r['mean_TUNE']:.9f} | {r['mean_HOLD']:.9f} | {r['mean_HOLD'] - archived:+.9f} |"
    )
effects = factor["groups"]["mean"]["HOLD"]["factorial_effects_at_rebuilt_baseline"]
lines += [
    "",
    f"The family×projection interaction is **{effects['original_identity+original_projection']:+.9f} HOLD**, while the three-way interaction is **{effects['original_identity+original_projection+original_targets']:+.9f}**. Consequently, single-factor results cannot explain the endpoint by simple addition. The family+projection arm reaches **{summary['old_identity_projection']['mean_HOLD']:.9f}**, but its TUNE is lower; it is a diagnostic result, not a production selection. The TUNE winner within this factorial is original targets/decoder only (mean HOLD {summary['old_targets']['mean_HOLD']:.9f}).",
    "",
    "The complete saturated interaction coefficients and symmetric Shapley allocation are in [factorial_accounting.json](teacher_interactions/teacher-interactions-36304741914-1/factorial_accounting.json). The symmetric allocation is not a uniquely determined biological cause.",
    "",
    "## Teacher initialization sensitivity",
    "",
    "Each teacher seed is paired between original and fully rebuilt/restored-cell teachers, and averaged over the same three student seeds. Teacher25 and student16 are fixed. No individual teacher seed is selected.",
    "",
    "| Teacher seed | Original TUNE | Rebuilt TUNE | Original HOLD | Rebuilt HOLD | Rebuilt − original HOLD |",
    "|---|---:|---:|---:|---:|---:|",
]
for seed, r in seeds["paired_teacher_effects"].items():
    lines.append(
        f"| {seed} | {r['original']['TUNE']:.9f} | {r['rebuilt']['TUNE']:.9f} | {r['original']['HOLD']:.9f} | {r['rebuilt']['HOLD']:.9f} | {r['rebuilt_minus_original']['HOLD']:+.9f} |"
    )
a = seeds["conditions"]["original"]
b = seeds["conditions"]["rebuilt"]
lines += [
    "",
    f"Across all nine teacher/student seed pairs: original **TUNE {a['mean_TUNE']:.9f}, HOLD {a['mean_HOLD']:.9f}**; rebuilt **TUNE {b['mean_TUNE']:.9f}, HOLD {b['mean_HOLD']:.9f}**. Rebuilt loses **{b['mean_HOLD'] - a['mean_HOLD']:+.9f} HOLD**. The canonical teacher overstated the typical loss; the sign repeats for all three teacher seeds. Three teacher seeds are a limited robustness check, not a precise population estimate.",
    "",
    "## Coordinate-frame diagnostic",
    "",
    "FIT-only orthogonal Procrustes maps preserve all rebuilt input information and inner products, while aligning the new axes to the original axes. Applied to restored-cell bags and otherwise fully rebuilt teachers:",
    "",
    "| Aligned axes | Mean TUNE PD | Mean HOLD PD | Change from unaligned |",
    "|---|---:|---:|---:|",
]
for v in ("unaligned", "identity_frame", "response_frame", "both_frames"):
    r = frames[v]
    lines.append(
        f"| {v} | {r['mean_TUNE']:.9f} | {r['mean_HOLD']:.9f} | {r['mean_HOLD'] - frames['unaligned']['mean_HOLD']:+.9f} |"
    )
geom = read("frames", "frame_geometry.json")
lines += [
    "",
    f"After the best orthogonal alignment, relative FIT input error remains {geom['identity']['relative_RMS_aligned']:.1%} for the family input and {geom['response']['relative_RMS_aligned']:.1%} for the response bags. Thus the rebuilt inputs differ beyond rotation alone. Aligning both axes recovers {frames['both_frames']['mean_HOLD'] - frames['unaligned']['mean_HOLD']:+.9f} HOLD but lowers TUNE, so it is not adopted.",
    "",
    "## What this establishes",
    "",
    "- Original training-loop math, constructor, donor-key extraction and original residual inputs reproduce exactly. A hidden implementation mismatch does not explain this regression.",
    "- Extending the teacher from25 to40 epochs was an identifiable confound and hurt HOLD. Earlier10 epochs win that duration panel on TUNE but do not win HOLD; HOLD is not used to override selection.",
    "- Restoring the additional treated FIT cells causes a smaller conditional loss. Most of the canonical regression remains after matching the old population.",
    "- That remainder is accounted for by jointly changing the teacher family geometry, privileged response projection/normalization and reconstruction targets. Their interaction is large and non-monotonic.",
    "- The loss is sensitive to teacher RNG, yet repeats in sign across all three tested teacher seeds. Pure coordinate rotation does not solve it.",
    "- These measurements do not establish a universal preference for the old cell population or a production benefit from a HOLD-winning/TUNE-losing hybrid. The modern descriptor reconstruction is evaluated separately.",
    "",
    "## Provenance and execution",
    "",
    "| Experiment | Actions run | Executed commit | Viper revision | Replay maximum error |",
    "|---|---|---|---|",
]
for group in ("screen", "interactions", "seeds", "frames"):
    verification = read(group, "runner_verification.json")
    cloud = read(group, "cloud_results.ref.json")
    run = verification["github_run_id"]
    lines.append(
        f"| {group} | [{run}](https://github.com/pvd232/rico-rebuild/actions/runs/{run}) | `{verification['source_commit']}` | `{cloud['snapshot']['revision']}` | {verification['max_absolute_error']} |"
    )
lines += [
    "",
    "Run36304499379 stopped before training because the bag hash lived in the inherited protocol rather than the flat manifest. Run36304547365 trained the teachers and eight students but the runner disk filled before completion. The repaired run reused immutable files through hard links and completed the same protocol. Only re-downloadable package caches were removed; experiment inputs and outputs were preserved. Identical immutable input copies were subsequently hard-linked after SHA256 comparison. These failures did not change fitting, selection or the hypotheses.",
    "",
    "Every completed new arm is listed in [TEACHER_ALL_ARMS.md](TEACHER_ALL_ARMS.md), including HOLD under both the adopted and original scoring truth. Full loss terms, identity ranks, cosine/alignment, donor entropy/concentration, query-only HOLD, artifact hashes and per-arm legality flags are retained in each run’s results.json. FIT-only fitting: yes; TUNE-only selection: yes; FIT+TUNE refit: no; new-arm HOLD truth before freeze: no.",
]
(root / "TEACHER_RESOLUTION_RESULTS.md").write_text("\n".join(lines) + "\n")
allrows = []
for group in ("screen", "interactions", "seeds", "frames"):
    rows = read(group, "results.json")
    if group == "interactions":
        rows = [
            r
            for r in rows
            if r["variant"]
            in (
                "old_identity_projection",
                "old_identity_targets",
                "old_projection_targets",
            )
        ]
    for r in rows:
        allrows.append((group, r))
lines = [
    "# Every completed teacher arm",
    "",
    "Adopted HOLD uses historical treated/current control truth. Original-truth HOLD is evaluated separately on the same predictions; the last two columns compare that value with the immutable original baseline0.574751385138619 and historical target0.6025499488874759. Step03 adds no separate calibration in these arms, so its PD equals Step02.",
    "",
    "| Panel / arm | Retrained student? | TUNE PD | Step02 adopted HOLD | Step03 adopted HOLD | Original-truth HOLD | Δ original HOLD vs frozen | Nominal original gap recovered |",
    "|---|---|---:|---:|---:|---:|---:|---:|",
]
for group, r in allrows:
    old = r["original_current_truth_hold_PD"]
    delta = old - 0.574751385138619
    fraction = delta / (0.6025499488874759 - 0.574751385138619)
    lines.append(
        f"| {group}/{r['arm']} | {'Yes' if not r.get('reused_student_checkpoint', False) else 'Replay'} | {r['tune_PD']:.9f} | {r['step02_hold_PD']:.9f} | {r['step03_hold_PD']:.9f} | {old:.9f} | {delta:+.9f} | {fraction:.2%} |"
    )
(root / "TEACHER_ALL_ARMS.md").write_text("\n".join(lines) + "\n")
(root / "teacher_resolution_accounting.json").write_text(
    json.dumps(
        {
            "waterfall": path,
            "total_regression": loss,
            "new_arms": len(allrows),
            "teacher_seed_summary": seeds,
            "coordinate_frame_summary": frames,
        },
        indent=2,
    )
    + "\n"
)
print("Teacher report written; completed new/replayed arms:", len(allrows))
