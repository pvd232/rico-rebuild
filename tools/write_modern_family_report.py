"""Format completed Actions metrics and pin the TUNE-selected candidate."""

import json
from pathlib import Path

R = Path("archive/reports/direct_mil_gap")
GROUPS = {
    "sources": ("modern_sources", "modern-descriptor-sources-36305325761-1"),
    "builder": ("modern_family", "modern-family-36305782968-1"),
    "screen": ("modern_family_screen", "modern-family-screen-36306020429-1"),
    "duration": ("modern_family_duration", "modern-family-duration-36306454400-1"),
    "calibration": (
        "modern_family_calibration",
        "modern-family-calibration-36307165170-1",
    ),
    "final": ("modern_family_final", "modern-family-final-36307344349-1"),
    "scale": ("modern_family_scale", "modern-family-scale-36307496129-1"),
}
P = {k: R / g / n for k, (g, n) in GROUPS.items()}


def read(g, n):
    return json.loads((P[g] / n).read_text())


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def mean(xs):
    return sum(xs) / len(xs)


final = read("final", "summary.json")
freeze = read("final", "tune_freeze.json")
combined = read("final", "combined_results.json")
selected = [r for r in combined if r["selected_by_TUNE"]]
assert len(selected) == 3
best = final["variants"][final["selected"]]
scale = read("scale", "summary.json")
scalefreeze = read("scale", "tune_freeze.json")
assert max(scalefreeze["mean_TUNE"].values()) <= best["mean_TUNE"], (
    "A better scale candidate requires training-alignment confirmation before pinning."
)
canon = next(r for r in selected if r["seed"] == 123460)
duration = read("duration", "summary.json")
build = read("builder", "family_build.json")
sources = read("sources", "alignment.json")
root_H = 0.574751385138619
old_target = 0.6025499488874759
adopted_root = 0.5841139580122524
adopted_target = 0.6084864347447181
base = final["variants"]["current:none"]
new_oldteacher = final["variants"]["descriptor_student:none"]
teacher = final["variants"]["current_teacher10:none"]
new_teacher = final["variants"]["descriptor_student_teacher10:none"]
interaction = {
    m: (new_teacher[m] - teacher[m]) - (new_oldteacher[m] - base[m])
    for m in ("mean_TUNE", "mean_Step03_HOLD")
}
lines = [
    "# Modern-source historical descriptor and final strict comparison",
    "",
    "**The historical family recipe has been rebuilt from the modern RICO input stack, with every response-dependent fit restricted to FIT. The descriptor and all completed student/readout predictions replay exactly. This does not restore the historical 0.608486 HOLD endpoint.**",
    "",
    f"The final TUNE-selected configuration is **{final['selected']}**, student epoch16 and rebuilt teacher epoch10. Its three-seed mean is **TUNE {best['mean_TUNE']:.9f}, HOLD {best['mean_Step03_HOLD']:.9f}**; canonical seed123460 is **TUNE {canon['tune_PD']:.9f}, HOLD {canon['step03_hold_PD']:.9f}**. The candidate is pinned separately; no production default is overwritten.",
    "",
    "The preceding teacher regression is accounted for in [TEACHER_RESOLUTION_RESULTS.md](TEACHER_RESOLUTION_RESULTS.md): original teacher parameters and keys reconstruct exactly; matching duration explains22.9% of the observed mean regression, restoring original FIT cells17.9%, and the remaining59.2% is a coupled teacher-input effect. The full input factorial, paired teacher seeds and coordinate-frame controls are measured there. These percentages explain that specific rebuilt-teacher regression, not the entire original historical gap.",
    "",
    "All primary scores below use the adopted **historical-treated/current-controls** truth. The unchanged original frozen predictions score0.584113958 under this truth; they scored0.574751385 under the original current truth. The historical final predictions score0.608486435 under the adopted truth. Evaluation-population changes are not model gains. [Every completed arm](MODERN_DESCRIPTOR_ALL_ARMS.md) also reports original-truth HOLD and the original-gap recovery fraction.",
    "",
    "## What was rebuilt",
    "",
    "The archived selected 176-D input is **144 family dimensions +32 physical-interaction dimensions**, despite its Family64 name. The original seven-block64+112 proposal was a different historical recipe, already tested earlier. This reconstruction follows the selected five-block architecture, rather than reusing its old fitted arrays.",
    "",
    "| Historical block | Principled modern reconstruction | Width |",
    "|---|---|---:|",
    "| alphagenome97_raw | Newly FIT-trained GO/PPI/raw-AlphaGenome shared encoder; FIT PCA96 plus coverage | 97 |",
    "| esmc_prior770_raw | Modern GO256, physical-PPI256, freshly recomputed ESM-C sequence256, plus coverage; exclude the accidental first GRN column | 769 |",
    "| rna_biology | Modern HGNC/GO/Reactome RNA features; FIT PCA and FIT-only missing-row completion from the new shared encoder | 128 |",
    "| joung_ppr_src | Current repaired PPI+Joung source diffusion; all perturbations covered | 256 |",
    "| interaction | Row-normalized modern physical PPI; FIT PCA256 | 256 |",
    "",
    "Grouped ridge uses the rebuilt FIT response210 coefficients, scale20000 and source penalties0.5/0.75/0.5/0.75/0.25. Its predicted coefficients are standardized, reduced by FIT PCA144, and standardized again. The separate append uses FIT PCA32 of row-normalized physical PPI. The shared encoder retains the historical256-D token/attention/fusion architecture and fixed180-epoch, seed51 contrastive response-neighbor recipe; it sees only FIT response labels.",
    "",
    f"Source coverage: GO **{sources['go_covered']}/2057**, sequence **{sources['sequence_covered']}/2057**, RNA annotations **{build['RNA_observed_rows']}/2057**; RNA completion learns from **{build['RNA_FIT_completion_rows']} covered FIT rows**. No archived response-supervised embedding, archived family output or FIT+TUNE completion state is used. Grouped-ridge predicted-coefficient row correlation is **FIT {build['predicted_coefficient_rowcorr']['fit']:.6f}, TUNE {build['predicted_coefficient_rowcorr']['tune']:.6f}**.",
    "",
    "**Source qualification:** physical PPI, Joung diffusion, HGNC and GO reuse hash-pinned current RICO raw/materialized inputs. UniProt sequences and Reactome mappings were downloaded afresh. ESM-C300M features were recomputed from those sequences using the pinned external pretrained model. AlphaGenome uses the raw prediction cache already registered/recovered into current RICO; the AlphaGenome API was not rerun. This is a modern-source reconstruction of the method, not a claim of identical historical source versions or descriptor bytes. Modern physical PPI replaces historical STRING-derived inputs; duplicate valid protein sequences remain valid, and the accidental GRN boundary column is corrected.",
    "",
    "## Student input, family similarity and teacher interaction",
    "",
    "Keep the response210 basis/targets/donor values, decoder, scorer, objective and closed control branch fixed. All rows below use three paired student seeds and epoch16. The original teacher is the original **modern baseline teacher**, not the old July historical teacher.",
    "",
    "| Teacher | Student descriptor | Mean TUNE | Mean HOLD | Selection |",
    "|---|---|---:|---:|---|",
]
for key, tl, dl in [
    ("current:none", "Original modern25", "Current rebuilt64 + PPI112"),
    ("descriptor_student:none", "Original modern25", "Modern historical recipe144+32"),
    ("current_teacher10:none", "Rebuilt10", "Current rebuilt64 + PPI112"),
    (
        "descriptor_student_teacher10:none",
        "Rebuilt10",
        "Modern historical recipe144+32",
    ),
]:
    r = final["variants"][key]
    lines.append(
        f"| {tl} | {dl} | {r['mean_TUNE']:.9f} | {r['mean_Step03_HOLD']:.9f} | {'TUNE winner' if key == final['selected'] else ''} |"
    )
lines += [
    "",
    f"With the original teacher, the new student descriptor changes mean HOLD by **{new_oldteacher['mean_Step03_HOLD'] - base['mean_Step03_HOLD']:+.9f}** and mean TUNE by **{new_oldteacher['mean_TUNE'] - base['mean_TUNE']:+.9f}**. With the rebuilt teacher, it changes mean HOLD by **{new_teacher['mean_Step03_HOLD'] - teacher['mean_Step03_HOLD']:+.9f}** and mean TUNE by **{new_teacher['mean_TUNE'] - teacher['mean_TUNE']:+.9f}**. The teacher×descriptor difference-in-differences is **{interaction['mean_Step03_HOLD']:+.9f} HOLD**, **{interaction['mean_TUNE']:+.9f} TUNE**. The descriptor therefore helps the rebuilt teacher considerably more. This interaction includes the TUNE-selected teacher10 condition; it is not a teacher-epoch-matched causal estimate.",
    "",
    "The separate family similarity remains the current rebuilt64-D representation in the selected model. Feeding the new family to the student and using it as donor similarity are distinct interventions.",
    "",
    "| Single-factor / rank-screen configuration | Mean TUNE | Mean HOLD |",
    "|---|---:|---:|",
]
for v, r in duration["rank_variants"].items():
    lines.append(f"| {v} | {r['mean_TUNE']:.9f} | {r['mean_HOLD']:.9f} |")
lines += [
    "",
    "The144-only student substitution necessarily increases student input width to256 when retaining PPI112; the interaction-only substitution reduces width to96. Their input-layer weights use the previously declared initialization-preserving column mapping. Full144+32 retains input width176. The leading64 check uses the same fitted PCA144 representation, so it changes retained rank without introducing another response fit.",
    "",
    "## Checkpoint and similarity-scale controls",
    "",
    "The matched student curves test8/16/32/48/64/80/96 under the original teacher. Mean TUNE selects16 for both current and reconstructed student descriptors. Longer training does not recover the missing performance. This is separate from selecting teacher epoch10 in the earlier teacher-duration experiment.",
    "",
    "| Epoch | Current mean TUNE | Current mean HOLD | New descriptor mean TUNE | New descriptor mean HOLD |",
    "|---:|---:|---:|---:|---:|",
]
for e in (8, 16, 32, 48, 64, 80, 96):
    a = duration["duration_variants"][f"current@{e}"]
    b = duration["duration_variants"][f"descriptor_student@{e}"]
    lines.append(
        f"| {e} | {a['mean_TUNE']:.9f} | {a['mean_HOLD']:.9f} | {b['mean_TUNE']:.9f} | {b['mean_HOLD']:.9f} |"
    )
lines += [
    "",
    "New144-D family cosine has lower logit spread at weight4 (canonical HOLD std0.343 versus current0.678); new64 gives0.521. The bounded frozen-query follow-up tests new144 weights8/12 and new64 weight6. These are inference-only diagnostics; the student training objective is unchanged.",
    "",
    "| Frozen-query scale arm | Mean TUNE | Mean HOLD |",
    "|---|---:|---:|",
]
for v, r in scale["variants"].items():
    lines.append(f"| {v} | {r['mean_TUNE']:.9f} | {r['mean_HOLD']:.9f} |")
lines += [
    "",
    f"Scale-panel TUNE selection: **{scale['selected']}**. None exceeds the final assembled candidate's mean TUNE. We do not promote a HOLD-favored similarity configuration or imply that equalizing variance makes the representations equivalent.",
    "",
    "## FIT-only Step03 and route16",
    "",
    "For each TUNE-selected upstream, compare no calibration, historical-form calibration without routes, and the same calibration with16 reconstructed routes. Routes cluster the coactivation of signed rebuilt FIT coefficient programs, weighted by decoder norms; they are empirical response groups rather than named biological pathways. All clustering and regression use FIT only.",
    "",
    "Calibration keeps ridge1400, shrink0.58, slope ridge10 and clipping[0.75,1.35] fixed. It uses retrieved210 coefficients and the existing predicted control-state vector. The current ctrl19 artifact actually contains20 columns; with16 routes and an intercept this gives247 features (231 without routes). The cluster control predictor, its deployment outputs and gene-shift alpha10000 are unchanged. FIT residual fitting uses leave-self-donor-out predictions from the supervised FIT student, not out-of-fold student predictions; no cross-fitting claim is made.",
    "",
    "| Upstream / readout | Mean TUNE | Step02 mean HOLD | Step03 mean HOLD |",
    "|---|---:|---:|---:|",
]
for v, r in final["variants"].items():
    lines.append(
        f"| {v} | {r['mean_TUNE']:.9f} | {r['mean_Step02_HOLD']:.9f} | {r['mean_Step03_HOLD']:.9f} |"
    )
lines += [
    "",
    "Calibration lowers mean TUNE and HOLD for every upstream tested. The selected candidate therefore adds no Step03 layer. The old archived Step03 gain does not transfer to these FIT-only current reconstructions. This does not prove that all possible FIT-only calibrators would fail.",
    "",
    "## Selected candidate and limits",
    "",
    "| Seed | TUNE PD | Step02 HOLD | Step03 HOLD | Original-truth HOLD |",
    "|---:|---:|---:|---:|---:|",
]
for r in selected:
    lines.append(
        f"| {r['seed']} | {r['tune_PD']:.9f} | {r['step02_hold_PD']:.9f} | {r['step03_hold_PD']:.9f} | {r['original_current_truth_hold_PD']:.9f} |"
    )
lines += [
    "",
    f"The selected recipe is fully response-aligned: rebuilt response210/SVD/decoder and FIT values/targets; rebuilt teacher response64, cell bags and teacher10; newly trained144+32 student at16; current rebuilt64 family similarity; T0.20, family weight4, all1427 donors; unchanged loss and frozen control branch; no added calibration. Its canonical remaining gap to the fixed historical reference is **{adopted_target - canon['step03_hold_PD']:.9f}**. It scores below the original-teacher reference on HOLD despite winning TUNE. We preserve that distinction instead of overriding selection.",
    "",
    "The original historical gap is not now declared fully recovered or uniquely explained. Earlier archive reconstruction still records a0.000325708 numerical-state bridge, and the exact archived descriptor/response basis retain FIT+TUNE-derived dependencies. Their strict-removal effects are only partially isolated. This investigation resolves the recent teacher-rebuild regression experimentally and supplies a reproducible modern-source descriptor; it does not certify a legal0.608 stack or attribute all remaining loss to leakage, source versions or any single component.",
    "",
    "## Reproducibility and diagnostics",
    "",
    "All numerical execution used GitHub Actions on self-hosted NVIDIA L4 regular-2. No model experiment ran locally. The complete source-to-descriptor replay and every student/readout replay have maximum absolute error0.0. The descriptor replay starts from pinned source arrays and saved external-model ESM embeddings, reapplies all primitive transforms, raw-AlphaGenome shared encoder, RNA completion, grouped ridge and final144+32 projection. ESM inference was performed once and its inputs/model/output hashes are pinned; no independent second ESM inference is claimed.",
    "",
    "Every arm retains FIT/TUNE coefficient row correlation, separate FIT/TUNE loss terms, teacher alignment, family-identity and128-D-query stable ranks/cosines, query-only HOLD, donor entropy/effective support/top concentration and family/response logit statistics. TUNE teacher alignment is unavailable where the frozen archive has no privileged TUNE teacher embedding; no response-derived HOLD teacher was constructed. For calibration arms the retrieval diagnostics are inherited unchanged from their exact upstream.",
    "",
    "Legality for every new fit: FIT used for fitting=yes; TUNE used for selection only=yes; FIT+TUNE refit=no; new-arm HOLD response truth accessed before prediction/configuration freeze=no. Existing benchmark axes and previously declared response-gene panel remain fixed. Repeated adaptive experimentation on this one TUNE/HOLD split limits any claim of independent final-test validation.",
    "",
    "| Stage | Actions run | Executed source | Viper revision | Verified files / bytes |",
    "|---|---|---|---|---:|",
]
for g in GROUPS:
    cloud = read(g, "cloud_results.ref.json")
    v = read(g, "runner_verification.json")
    run = v.get("github_run_id")
    sha = v.get("source_commit")
    if run is None:
        v = read(g, "protocol.json")
        run = v["github_run_id"]
        sha = v["source_commit"]
    assert cloud["all_cloud_files_verified"]
    lines.append(
        f"| {g} | [{run}](https://github.com/pvd232/rico-rebuild/actions/runs/{run}) | `{sha}` | `{cloud['snapshot']['revision']}` | {cloud['files']} / {cloud['bytes']} |"
    )
lines += [
    "",
    f"Descriptor SHA256: `{build['descriptor_sha256']}`. Source-block SHA256: `{build['source_blocks_sha256']}`. Full per-input provenance is in the source receipts, builder transforms, per-arm records and [candidate config](../../configs/frozen_direct_mil_modern_family_candidate_2026-09-27.json).",
    "",
    "Run36306928738 stopped during calibration when the runner disk filled, before the full prediction freeze/HOLD evaluation. Run36307165170 reran the same statistical protocol after replacing redundant FIT prediction files with exact replay hashes. Completed verified outputs were deduplicated by SHA256; selected/reference inputs stayed resident, and completed nonselected teacher-arm and checkpoint-curve cache files were evicted only after verified Viper publication, with restore manifests retained. This storage failure did not alter the hypotheses, models or selection rule.",
    "",
    "[Full120-row completed-arm table](MODERN_DESCRIPTOR_ALL_ARMS.md) and [machine-readable accounting](modern_descriptor_accounting.json).",
]
(R / "MODERN_DESCRIPTOR_RESULTS.md").write_text("\n".join(lines) + "\n")
allrows = (
    [("descriptor/" + r["phase"], r) for r in read("duration", "results.json")]
    + [("calibration/final", r) for r in combined]
    + [("scale", r) for r in read("scale", "results.json")]
)
assert len(allrows) == 120
lines = [
    "# Every completed modern-descriptor arm",
    "",
    "All120 completed screen/checkpoint/readout/scale records are reported, including intentionally replayed controls. The adopted scoring truth is historical-treated/current-controls. Original-truth HOLD is independently rescored on the same predictions. Δ and recovered fraction use original-truth HOLD against the exact immutable0.574751385138619 baseline and0.6025499488874759 historical endpoint; they are not mixed with adopted-truth scores. These are per-arm recovered fractions, not additive independent contributions.",
    "",
    "| Phase / arm | Retrained student? | TUNE PD | Step02 adopted HOLD | Step03 adopted HOLD | Original-truth HOLD | Δ original HOLD vs frozen | Nominal original gap recovered |",
    "|---|---|---:|---:|---:|---:|---:|---:|",
]
for phase, r in allrows:
    old = r["original_current_truth_hold_PD"]
    delta = old - root_H
    fraction = delta / (old_target - root_H)
    lines.append(
        f"| {phase}/{r['arm']} | {'Yes' if r.get('student_retrained', False) else 'Reused'} | {r['tune_PD']:.9f} | {r['step02_hold_PD']:.9f} | {r['step03_hold_PD']:.9f} | {old:.9f} | {delta:+.9f} | {fraction:.2%} |"
    )
(R / "MODERN_DESCRIPTOR_ALL_ARMS.md").write_text("\n".join(lines) + "\n")
# The selected panel was frozen in Actions before HOLD evaluation; this is a
# provenance serialization of that decision, not a new local selection.
cloud = read("final", "cloud_results.ref.json")
prefix = "experiments/direct_mil_press_graph/36307344349"
input_hashes = canon["input_artifact_hashes"]
cfg = {
    "schema_version": 1,
    "name": "modern_historical_descriptor_rebuilt_teacher",
    "status": "TUNE-selected experimental candidate; production defaults unchanged",
    "selected": freeze["selected"],
    "canonical_seed": 123460,
    "student_seeds": [123460, 123461, 123462],
    "student_epoch": 16,
    "teacher_epoch": 10,
    "source_commit": canon["source_commit"],
    "github_run_id": canon["github_run_id"],
    "viper": cloud["snapshot"],
    "cloud_all_files_verified": True,
    "population_contract": "historical_treated_current_controls_v1",
    "selection": {
        "metric": "mean TUNE PD across three student seeds",
        "decision_artifact": prefix + "/tune_freeze.json",
        "all_twelve_means": freeze["mean_TUNE"],
        "HOLD_used": False,
    },
    "metrics": {
        "canonical_TUNE": canon["tune_PD"],
        "canonical_HOLD": canon["step03_hold_PD"],
        "mean_TUNE": best["mean_TUNE"],
        "mean_HOLD": best["mean_Step03_HOLD"],
        "canonical_original_truth_HOLD": canon["original_current_truth_hold_PD"],
        "canonical_remaining_gap_to_historical": adopted_target
        - canon["step03_hold_PD"],
    },
    "architecture": {
        "student": [176, 256, 256, 128],
        "student_descriptor": "modern five-block family144 + physical interaction PCA32",
        "family_similarity": "current response-aligned four-source Family64, separate from student descriptor",
        "teacher": "current teacher architecture rebuilt from restored FIT cells; epoch10",
    },
    "scorer": {
        "temperature": 0.2,
        "family_weight": 4.0,
        "donors": 1427,
        "FIT_self_donor_excluded": True,
    },
    "loss": {
        "coefficient_MSE_weight": 1.0,
        "coefficient_correlation_loss_weight": 0.2,
        "identity_cosine_loss_weight": 1.0,
    },
    "readout": "response decoder plus frozen gene shift; no added Step03 calibration",
    "control_branch": {
        "reference": "configs/frozen_direct_mil_current_readout_candidate_2026-09-26.json",
        "cluster_predictor": "unchanged",
        "ctrl19_control20": "unchanged",
        "gene_shift_penalty": 10000.0,
        "original_control_predictor_family_branch": "unchanged",
    },
    "inputs": {
        "descriptor": {
            "path": prefix + "/descriptor.npz",
            "sha256": build["descriptor_sha256"],
        },
        "family_similarity": {
            "path": prefix + "/family.npz",
            "sha256": "e012da7abb71ad96ce67fc316ee3633572803dee81457a450058e29389654ab8",
        },
        "response_targets": {
            "path": prefix + "/response_targets.npz",
            "sha256": "5f4218035d4034dae0ee5b2971b2d911201ffe27fddbf5dffa5c0e0edb7d2cdd",
        },
        "response64_bags": {
            "path": prefix + "/response64_bags.npz",
            "sha256": "987d921e0448048f24e0add3fe7c78c564ab35cd2e839356a3155689d0521d59",
        },
        "teacher": {
            "path": prefix + "/teacher10/teacher.pt",
            "sha256": input_hashes["rebuilt_teacher10_checkpoint"],
        },
        "teacher_keys": {
            "path": prefix + "/teacher10/keys.npz",
            "sha256": input_hashes["rebuilt_teacher10_keys"],
        },
    },
    "source_builder": {
        "run": "36305325761",
        "viper": read("sources", "cloud_results.ref.json")["snapshot"],
        "raw_receipts": str(P["sources"] / "source_receipts.json"),
    },
    "family_builder": {
        "run": "36305782968",
        "viper": read("builder", "cloud_results.ref.json")["snapshot"],
        "source_blocks_sha256": build["source_blocks_sha256"],
        "descriptor_sha256": build["descriptor_sha256"],
        "source_commit": read("builder", "protocol.json")["source_commit"],
    },
    "replay": {
        "source_to_descriptor_max_abs_error": read(
            "duration", "descriptor_full_chain_replay.json"
        )["max_absolute_error"],
        "student_max_abs_error": read("final", "upstream_verification.json")[
            "max_absolute_error"
        ],
        "readout_max_abs_error": read("final", "runner_verification.json")[
            "max_absolute_error"
        ],
    },
    "legality": canon["legality"],
    "per_seed": {
        str(r["seed"]): {
            "student_checkpoint": prefix
            + "/upstream/"
            + r["upstream_arm"]
            + "/model.pt",
            "checkpoint_sha256": r["checkpoint_sha256"],
            "HOLD_prediction": prefix + "/arms/" + r["arm"] + "/hold.npz",
            "HOLD_prediction_sha256": r["hold_prediction_sha256"],
            "TUNE_PD": r["tune_PD"],
            "HOLD_PD": r["step03_hold_PD"],
            "input_artifact_hashes": r["input_artifact_hashes"],
            "control_input_hashes": r["control_input_hashes"],
        }
        for r in selected
    },
    "limitations": [
        "Does not recover the historical0.608486 endpoint",
        "Wins TUNE but mean HOLD is below the original-modern-teacher reference",
        "Fixed existing response panel/split, repeated experiments; no untouched final split",
        "Raw AlphaGenome current-stack cache reused, API not rerun; modern inputs differ from historical source versions",
    ],
}
write(Path("configs/frozen_direct_mil_modern_family_candidate_2026-09-27.json"), cfg)
write(
    R / "modern_descriptor_accounting.json",
    {
        "selected": final["selected"],
        "final_summary": final,
        "teacher_descriptor_interaction": interaction,
        "rank_and_duration": duration,
        "scale": scale,
        "completed_arm_records": len(allrows),
        "source_build": build,
        "canonical": {
            k: canon[k]
            for k in [
                "seed",
                "tune_PD",
                "step03_hold_PD",
                "original_current_truth_hold_PD",
            ]
        },
    },
)
p = R / "RESULTS.md"
text = p.read_text()
notice = "> September27 final continuation: [modern-source historical descriptor, teacher interaction, checkpoint/readout tests and selected strict candidate](MODERN_DESCRIPTOR_RESULTS.md). Full120-row table and source-to-prediction provenance are included.\n\n"
if notice not in text:
    text = text.replace("\n\n", "\n\n" + notice, 1)
p.write_text(text)
print(
    json.dumps(
        {
            "selected": final["selected"],
            "canonical_TUNE": canon["tune_PD"],
            "canonical_HOLD": canon["step03_hold_PD"],
            "mean_TUNE": best["mean_TUNE"],
            "mean_HOLD": best["mean_Step03_HOLD"],
            "completed_rows": len(allrows),
            "interaction": interaction,
        },
        indent=2,
    )
)
