"""Assemble receipts and a frozen candidate from completed Actions JSON only.

No model fitting, prediction, or response-truth evaluation occurs here.
Run from the repository root after copying the small Actions receipts.
"""

import copy
import hashlib
import json
import shutil
from pathlib import Path
from statistics import mean

ROOT = Path("archive/reports/direct_mil_gap/prior_dedup")
OLD = Path("configs/frozen_direct_mil_teacher_raw210_candidate_2026-09-27.json")
NEW = Path("configs/frozen_direct_mil_ppi_only_source_candidate_2026-09-27.json")
REPORT = Path("docs/results/direct_mil_gap/PRIOR_DEDUP_RESULTS.md")
historical = 0.6084864347447181
read = lambda p: json.loads(Path(p).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


base = read(OLD)
ref = base["metrics"]["canonical_HOLD"]
ref_tune = base["metrics"]["canonical_TUNE"]
folders = [
    "screen-36346917511",
    "graph-36347316885",
    "fusion-36347746162",
    "source-36347941028",
    "confirm-36348112280",
]
records = []
runs = {}
for name in folders:
    p = ROOT / name
    cloud = read(p / "cloud_results.ref.json")
    verification = read(p / "runner_verification.json")
    assert (
        cloud["all_cloud_files_verified"]
        and verification["verified"]
        and verification["maximum_absolute_error"] == 0.0
    )
    rows = read(p / "results.json")
    run = rows[0]["github_run_id"]
    runs[run] = {
        "viper": cloud["snapshot"],
        "source_commit": rows[0]["source_commit"],
        "verified_files": cloud["files"],
        "bytes": cloud["bytes"],
        "receipt_folder": str(p),
    }
    for row in rows:
        row["viper"] = cloud["snapshot"]
        row["HOLD_delta_vs_root_seed"] = (
            row["step03_hold_PD"] - base["per_seed"][str(row["seed"])]["HOLD_PD"]
        )
        row["TUNE_delta_vs_root_seed"] = (
            row["tune_PD"] - base["per_seed"][str(row["seed"])]["TUNE_PD"]
        )
        row["root_config"] = str(OLD)
        row["actual_changed_component"] = (
            "PPI/Joung source256 -> " + row["variant"]
            if row["variant"].startswith("source_")
            else row["changed_components"]
        )
        records.append(row)
assert len(records) == 15
selected = [r for r in records if r["variant"] == "source_ppi_only"]
assert len(selected) == 3
assert (
    read(ROOT / "source-36347941028/tune_freeze.json")["selected"] == "source_ppi_only"
)
assert (
    read(ROOT / "confirm-36348112280/tune_freeze.json")["selected"] == "source_ppi_only"
)
assert mean(r["tune_PD"] for r in selected) > base["metrics"]["mean_TUNE"]
canonical = next(r for r in selected if r["seed"] == 123460)
assert len({r["input_artifact_hashes"]["student_descriptor"] for r in selected}) == 1
canonical_run = canonical["github_run_id"]
prefix = f"experiments/direct_mil_press_graph/{canonical_run}"

candidate = copy.deepcopy(base)
candidate.update(
    name="ppi_only_diffusion_in_student_family144",
    status="TUNE-selected and paired-three-seed confirmed; partial source simplification",
    selected="source_ppi_only",
    source_commit=canonical["source_commit"],
    github_run_id=canonical_run,
    viper=runs[canonical_run]["viper"],
    upstream_config=str(OLD),
    upstream_viper=base["viper"],
    changed_components=[
        "Family144.source256.Joung_diffusion_edges_removed_with_fixed_restarts",
        "Family144.ridge_and_PCA_refit_on_same_FIT_targets",
        "student.retrained_at_matched_epoch16",
    ],
)
candidate["architecture"]["student_descriptor"] = (
    "Modern five-block Family144 with PPI-only source diffusion + frozen physical interaction PCA32"
)
candidate["inherited_inputs"]["descriptor"] = {
    "path": prefix + "/descriptors/source_ppi_only/descriptor.npz",
    "sha256": canonical["input_artifact_hashes"]["student_descriptor"],
}
candidate["inherited_inputs"]["teacher"] = {
    "path": base["teacher"]["checkpoint"],
    "sha256": base["teacher"]["checkpoint_sha256"],
}
candidate["inherited_inputs"]["teacher_keys"] = {
    "path": base["teacher"]["keys"],
    "sha256": base["teacher"]["keys_sha256"],
}
candidate["source_block"] = {
    "semantic_name": "physical_PPI_diffusion_with_fixed_family_restarts",
    "legacy_saved_block_key": "PPI_Joung_source256",
    "input": "experiments/grn_recovery/first_comparison/36109862564/features/ppi_only_src.npz",
    "input_sha256": "2077f6f274d9983fb4293f59f1df8ff2a4003709d55993d74c0d027abdc63526",
    "viper": read(ROOT / "source-36347941028/source_receipts.json")["snapshot"],
    "Joung_propagation_edges": False,
    "original_Joung_coverage_restart_mask_retained": True,
    "gene_family_restart_retained": True,
    "other_Family144_blocks_changed": False,
    "Family64_similarity_and_teacher_conditioning_changed": False,
    "global_identifier_repair_applied": False,
}
candidate["selection"] = {
    "rule": "Maximum canonical TUNE in the declared source substitutions followed by positive paired mean TUNE; no minimum-effect threshold",
    "canonical_freeze": str(ROOT / "source-36347941028/tune_freeze.json"),
    "confirmation_run": "36348112280",
    "confirmation_freeze": str(ROOT / "confirm-36348112280/tune_freeze.json"),
    "HOLD_used_for_selection": False,
    "minimum_effect_threshold": 0.0,
    "canonical_TUNE_delta": canonical["tune_PD"] - ref_tune,
    "canonical_HOLD_delta": canonical["step03_hold_PD"] - ref,
    "mean_TUNE_delta": mean(r["tune_PD"] for r in selected)
    - base["metrics"]["mean_TUNE"],
    "mean_HOLD_delta": mean(r["step03_hold_PD"] for r in selected)
    - base["metrics"]["mean_HOLD"],
}
candidate["metrics"] = {
    "canonical_TUNE": canonical["tune_PD"],
    "canonical_HOLD": canonical["step03_hold_PD"],
    "mean_TUNE": mean(r["tune_PD"] for r in selected),
    "mean_HOLD": mean(r["step03_hold_PD"] for r in selected),
    "n_seeds": 3,
    "canonical_remaining_gap_to_historical": historical - canonical["step03_hold_PD"],
}
candidate["per_seed"] = {}
for r in selected:
    run = r["github_run_id"]
    pre = f"experiments/direct_mil_press_graph/{run}/arms/{r['arm']}"
    candidate["per_seed"][str(r["seed"])] = {
        "source_commit": r["source_commit"],
        "github_run_id": run,
        "viper": runs[run]["viper"],
        "student_checkpoint": pre + "/model.pt",
        "checkpoint_sha256": r["checkpoint_sha256"],
        "HOLD_prediction": pre + "/hold.npz",
        "HOLD_prediction_sha256": r["hold_prediction_sha256"],
        "TUNE_PD": r["tune_PD"],
        "HOLD_PD": r["step03_hold_PD"],
        "original_truth_HOLD_PD": r["original_truth_hold_PD"],
        "input_artifact_hashes": r["input_artifact_hashes"],
    }
candidate["replay"] = {
    "student_max_abs_error": 0.0,
    "descriptor_transform_max_abs_error": 0.0,
    "all_cloud_files_verified": True,
    "teacher_keys_max_abs_error": base["replay"]["teacher_keys_max_abs_error"],
}
candidate["report"] = str(REPORT)
candidate["limitations"] = [
    "Source simplification only: shared encoder, PPI feature reuse and the separate mixed-source Family64 similarity/teacher-conditioning branch remain.",
    "Joung propagation edges are removed from this source view; the original Joung-coverage-dependent restart mask remains.",
    "Legacy catalog-dependent endpoint mapping remains; the mechanical diffusion repair is not a global identifier repair.",
    "Canonical TUNE improvement is small; all three paired TUNE deltas are positive, while HOLD improves on two of three seeds.",
    "Three student seeds share a teacher and source build; they are not independent biological replicates.",
    "Does not recover the historical 0.608486 endpoint.",
]
write(NEW, candidate)
write(
    ROOT / "all_arm_accounting.json",
    {
        "population_contract": base["population_contract"],
        "reference_config": str(OLD),
        "selected_config": str(NEW),
        "historical_endpoint_same_truth": historical,
        "runs": runs,
        "arms": records,
    },
)
write(
    ROOT / "confirm-36348112280/execution_annotation.json",
    {
        "actual_student_seeds": [123461, 123462],
        "actual_variant": "source_ppi_only",
        "note": "The prepare-phase protocol retained the generic canonical student_seed=123460 and both possible source modes. The executed student phase used --confirm; per-arm records/checkpoints and tune_freeze identify the actual seeds and single selected mode. This annotation preserves the original published receipt without rewriting it.",
    },
)

# Preserve the source audit as evidence, with file hashes and its original commit.
audit = ROOT / "source_audit"
audit.mkdir(exist_ok=True)
oldrepo = Path("/Users/machina/Developer/ChatGPT/rico-final-sweep-execution")
for name in (
    "prior_root_cause_audit_results.md",
    "grn_source_semantics_and_recovery.md",
    "grn_recovery_comparison_results.md",
):
    shutil.copyfile(oldrepo / "docs/experiments" / name, audit / name)
mantra = Path("/Users/machina/Developer/ChatGPT/mantra")
paths = [
    "experiments/v1565_string_rescue_ag2057_rebuild/scripts/run_v1565_string_rescue_ag2057_rebuild.py",
    "src/mantra/sota/regulatory/alphagenome_provider.py",
    "experiments/v1565_string_rescue_ag2057_rebuild/diagnostics/V1565_STRING_RESCUE_AG2057_REBUILD_RESULTS.json",
]
producer = read(mantra / paths[-1])
write(
    audit / "alphagenome_provenance.json",
    {
        "cache_sha256": "e264975ae3d6ba58f276788a4b85d08019ef3894d16334ad9a7501c42cb297e3",
        "metadata": read(ROOT / "screen-36346917511/alphagenome_metadata.json")[
            "metadata"
        ],
        "archive_dataset": "pvd232/k562-gwps-raw",
        "archive_revision": "63d56222da2868c32a393a0cac813df6d44b116e",
        "archive_chunk_sha256": "7de72a293fb0524546c6f642a5ef3e93b65caf42e7038f616cd1e2ac280aa6d7",
        "archive_member": "experiments/v1565_string_rescue_ag2057_rebuild/checkpoints/alphagenome_full2057/ALPHAGENOME_CIS_LOCAL_CACHE_V408_PERTS_FULL2057.npz",
        "inspected_source_checkout_commit": "17f3a09bd1055c432e61ee03c196bb4819845195",
        "inspected_files": {
            p: hashlib.sha256((mantra / p).read_bytes()).hexdigest() for p in paths
        },
        "producing_experiment_diagnostic": producer["alphagenome_rebuild"],
        "request_contract": {
            "organism": "human",
            "sequence_length": 16384,
            "ontology": "EFO:0002067",
            "tss_source": "data/external/encode_k562/gencode_tss.bed plus documented alias/supplemental coordinates",
            "output_types": ["ATAC", "CHIP_HISTONE", "CHIP_TF", "CAGE", "RNA_SEQ"],
            "values": "Raw assay tracks flattened track-major, with per-track bins; no response-trained embedding in this cache",
        },
        "limitations": [
            "The current inspected source commit is not asserted to be the exact original API execution commit.",
            "The API model revision was not explicitly pinned by this provider.",
            "The 2003-row base cache is identified, but a complete original generation receipt was not recovered here.",
            "No new API predictions were requested in this tranche.",
        ],
    },
)

registry = {
    "schema_version": 1,
    "scope": "Student identity and its fixed retrieval/teacher dependencies; controls excluded by user instruction",
    "selected_config": str(NEW),
    "canonical_axis": "HGNC IDs with split order and names checked; legacy PPI catalog-mapping limitations preserved",
    "source_families": {
        "GO": {
            "origin": "Pinned RICO UniProt GO raw annotation bytes",
            "fresh_download_in_modern_rebuild": False,
            "current_paths": [
                "GO256 inside GO/PPI/ESM769",
                "GO256 structured shared token",
                "GO repeated in composite structured shared token",
                "GO-derived RNA subset before imputation",
            ],
            "clean_destination": "one non-graph modality",
        },
        "protein_sequence": {
            "origin": "UniProt human reviewed sequences 2026_03; freshly inferred ESMC300M",
            "sequence_sha256": "6e3aa61091b6a0aaddf324d1cf405a37548fedfd4cf3e3584437f8ee1b81efb2",
            "model_sha256": "323dff9fbf3fef297a74f4f18b6528e6f2e599b0bcf72b6927516804015becea",
            "model_revision": "a19d363f07313a10a64d08a2d6b41376a73df5c8",
            "current_paths": [
                "ESM256 composite block",
                "composite token inside shared encoder",
            ],
            "clean_destination": "one non-graph sequence modality",
        },
        "physical_PPI": {
            "origin": "RICO native physical source archive (BioGRID, IntAct, HuRI, APID, Complex Portal, ComPPI)",
            "edge_archive_sha256": "c5d280dcdafed133e5438bd20599b3a9eef64fad28a2085148fa4884c5e591f2",
            "fresh_download_in_this_tranche": False,
            "raw_matrix_width": 12360,
            "current_paths": [
                "PPI256 composite",
                "PPI shared token",
                "raw interaction shared token",
                "PPI repeated inside shared composite",
                "interaction256 ridge block",
                "source diffusion256",
                "interaction32 append",
                "separate Family64 similarity and teacher conditioning",
            ],
            "clean_destination": "explicit physical graph relation or one fixed interaction descriptor; compare these alternatives",
            "global_identifier_repair_applied": False,
        },
        "Joung": {
            "origin": "H1 seven-day TF overexpression response threshold/sign prior",
            "artifact_sha256": "c1bfa7e97b2237957434e1fa74eb0ae51eaac300662d7da44d23bb6e40e78388",
            "current_selected_paths": [
                "coverage mask used to construct preserved family restarts",
                "mixed source remains in separate Family64 similarity and teacher conditioning",
            ],
            "removed_path": "Joung edges in student Family144 source diffusion",
            "clean_destination": "separate external perturbation-response relation/signature; not labeled K562 direct regulation",
        },
        "AlphaGenome": {
            "origin": "Pinned recovered raw prediction cache; partial generation provenance",
            "cache_sha256": "e264975ae3d6ba58f276788a4b85d08019ef3894d16334ad9a7501c42cb297e3",
            "current_paths": [
                "five assay tokens in rebuilt FIT-only shared encoder",
                "indirect RNA completion through shared embedding",
            ],
            "clean_destination": "five named non-graph modalities, no opaque reused learned embedding",
            "archive/provenance": str(audit / "alphagenome_provenance.json"),
        },
        "HGNC_Reactome_RNA": {
            "origin": "Pinned RICO HGNC annotations and freshly retrieved Reactome mappings",
            "current_paths": [
                "RNA feature block with GO subset and shared-model completion"
            ],
            "clean_destination": "independent annotation modalities with explicit missingness; GO subset removed",
        },
        "CORUM_and_gene_family": {
            "origin": "RICO native frozen priors",
            "current_paths": [
                "separate Family64 similarity/teacher conditioning",
                "gene-family restart construction",
            ],
            "clean_destination": "source registry and explicit dependency accounting before any additional intervention",
        },
    },
    "tested_clean_student_recipes": [
        "Separate flat FIT-only ridge inputs with/without AG",
        "Unique-source response-neighbor fusion with/without AG",
        "Typed PPI/Joung attention on clean features",
    ],
    "selection_outcome": "Only PPI-only source substitution confirmed; broader cleanup recipes rejected on TUNE. Full deduplication is unresolved.",
}
write("configs/direct_mil_prior_registry_2026-09-27.json", registry)

labels = {
    "drop_mixed_grn": "Remove entire mixed source block",
    "dedup_no_ag": "Flat clean descriptor, no AG",
    "dedup_with_ag": "Flat clean descriptor + AG",
    "self_only_g16": "Clean branch + self-only encoder@16",
    "self_only_g48": "Clean branch + self-only encoder@48",
    "ppi_g16": "Clean branch + typed PPI@16",
    "ppi_g48": "Clean branch + typed PPI@48",
    "ppi_joung_g16": "Clean branch + typed PPI/Joung@16",
    "ppi_joung_g48": "Clean branch + typed PPI/Joung@48",
    "fusion_no_ag": "Unique-source learned fusion, no AG",
    "fusion_with_ag": "Unique-source learned fusion + raw AG",
    "source_ppi_only": "Remove Joung diffusion edges; retain PPI/restarts",
    "source_restart_only": "Replace mixed diffusion with restart-only",
}
md = []


def add(text=""):
    md.append(text)


add("# Biological prior audit and deduplication results\n")
add(
    "**A small simplification passed selection: remove Joung propagation edges from the student Family144 source view, retaining physical PPI and the fixed family restarts.** Canonical HOLD improves from **0.589169143 to 0.590255683**; paired mean HOLD improves from **0.589480016 to 0.590032063**. All three TUNE deltas are positive. The fully cleaned descriptors and new graph/fusion replacements did not pass TUNE.\n"
)
add(
    f"Pinned candidate: [{NEW.name}](../../{NEW}). Source registry: [direct_mil_prior_registry_2026-09-27.json](../../configs/direct_mil_prior_registry_2026-09-27.json). The old root remains immutable in [{OLD.name}](../../{OLD}).\n"
)
add(
    "**Scope and legality.** All model fitting, scoring and replay ran through GitHub Actions on `mantra-rico-l4`, NVIDIA L4. No numerical experiment ran locally. FIT fits; TUNE selects; FIT+TUNE refit is NO. New HOLD responses were opened only after prediction hashes and each stage’s TUNE decision were frozen. HOLD is a repeatedly inspected development benchmark, not a fresh independent validation set. Teacher, response basis/targets/donors/decoder, control predictor, ctrl19, gene shift, scorer and student epoch16 were fixed. The frozen root replayed exactly at seeds123460/123461/123462. Every completed new arm replayed with maximum absolute error0.0 and was hash-verified in Viper Cloud.\n"
)
add(
    "**What the source audit establishes.** The current source block uses the repaired diffusion (`ppi_joung_src.npz`, SHA `6fc3527edf5d81f2d054a8d72c6be886e3c4244a207c4dcc8158a29eecae7421`), not the collapsed historical operator. The repair restores valid nonnegative row-normalized propagation over physical PPI and Joung response edges. But it retains the original catalog-dependent identifier mapping. The [source contract](prior_dedup/source_audit/grn_source_contract.json) explicitly says `global_identifier_repair_applied: false`; the [earlier endpoint audit](prior_dedup/source_audit/prior_root_cause_audit_results.md) documents concrete alias-resolution defects. Mathematical repair, identifier correctness and predictive value are three different questions.\n"
)
add(
    "The mixed feature contains physical PPI, absolute thresholded Joung response edges, and gene-family restart information. Source/sink/ripple are computed views of those inputs, not three independent regulatory experiments. The selected student consumed only the forward view. Joung comes from an external H1 TF-overexpression response experiment, not direct K562 regulatory binding.\n"
)
add(
    "**The selected PPI-only view is not fully Joung-free.** It removes Joung propagation edges, while retaining the identical original restart matrix. That restart matrix uses Joung source-coverage to choose between identity and gene-family homology restarts. The separate Family64 similarity and teacher-conditioning branch also retain their mixed source. Neither path was changed in this controlled substitution. The saved block key still says `PPI_Joung_source256`; the new frozen config records its corrected semantic name and source hash.\n"
)
add(
    "**GO/PPI/ESM can be separated without changing the model.** The769-D block is three row-normalized256-D arrays plus sequence availability. Splitting those columns into named blocks with identical penalty0.75 leaves the design and penalty matrices exactly unchanged. [Equivalence receipt](prior_dedup/source_audit/split_composite_equivalence.json). That naming change alone does not remove repeated GO/PPI inputs inside shared fusion, or the dependency of RNA completion on shared fusion.\n"
)
add(
    "**AlphaGenome is partially traced, not newly regenerated.** The exact raw cache, archive member, v1565 generator, provider implementation and merge diagnostic are identified. The cache merges2,003 previous rows with54 newly fetched rows, covering2,057 genes and171,520 raw assay features. The documented request uses human16kb TSS windows, ontologyEFO:0002067, and ATAC/CHIP_HISTONE/CHIP_TF/CAGE/RNA_SEQ. It contains raw model-predicted assay tracks; no historical response-supervised embedding was loaded. The original2,003-row generation receipt and API model revision remain unpinned. The inspected current source commit is not claimed to be the original API execution commit. [Full provenance and exact code hashes](prior_dedup/source_audit/alphagenome_provenance.json).\n"
)
add(
    "**All completed arms.** These scores use `historical_treated_current_controls_v1`. Step02 and Step03 are equal because no additional calibration is enabled. Delta compares each arm to its paired root seed. Encoder checkpoint suffixes refer to graph training; the MIL student always trains16 epochs.\n"
)
add(
    "| Arm / changed component | Seed | Retrained? | TUNE PD | Step02 HOLD PD | Step03 HOLD PD | Δ HOLD vs paired root |"
)
add("|---|---:|---|---:|---:|---:|---:|")
add(
    f"| Frozen raw210 root | 123460 | No, exact replay | {ref_tune:.9f} | {ref:.9f} | {ref:.9f} | +0.000000000 |"
)
for r in records:
    add(
        f"| {labels[r['variant']]} | {r['seed']} | Yes | {r['tune_PD']:.9f} | {r['step02_hold_PD']:.9f} | {r['step03_hold_PD']:.9f} | {r['HOLD_delta_vs_root_seed']:+.9f} |"
    )
add("\n**Paired confirmation.**\n")
add("| Seed | Root TUNE | PPI-only TUNE | Root HOLD | PPI-only HOLD | Δ HOLD |")
add("|---|---:|---:|---:|---:|---:|")
for r in selected:
    old = base["per_seed"][str(r["seed"])]
    add(
        f"| {r['seed']} | {old['TUNE_PD']:.9f} | {r['tune_PD']:.9f} | {old['HOLD_PD']:.9f} | {r['step03_hold_PD']:.9f} | {r['HOLD_delta_vs_root_seed']:+.9f} |"
    )
add(
    f"| Mean | {base['metrics']['mean_TUNE']:.9f} | {candidate['metrics']['mean_TUNE']:.9f} | {base['metrics']['mean_HOLD']:.9f} | {candidate['metrics']['mean_HOLD']:.9f} | {candidate['selection']['mean_HOLD_delta']:+.9f} |"
)
add(
    "\nThe canonical TUNE gain is only +0.000018667, so it was eligible for confirmation without a minimum-effect gate. The paired mean TUNE gain is +0.000626647. HOLD improves on two of three seeds; this is a modest confirmed mean improvement, not a significance claim or an estimate over teacher seeds. Restart-only has higher canonical HOLD but lower TUNE and was not selected.\n"
)
add(
    f"The selected canonical increment is **{100 * (canonical['step03_hold_PD'] - ref) / (historical - ref):.2f}%** of the remaining gap from this tranche’s root to the same-population historical endpoint{historical:.9f}. The remaining canonical gap is{historical - canonical['step03_hold_PD']:.9f}. This fraction is conditional on this root and must not be added to earlier conditional effects. Original-truth HOLD is recorded separately for every arm in the JSON; it is not mixed into this table.\n"
)
add(
    "**What the negative tests mean.** Flat clean sources keep HOLD close but reduce TUNE. AlphaGenome helps TUNE relative to the flat no-AG arm, but that alone does not restore the full root. Keeping response-neighbor learning in a unique-source fusion also loses; adding raw AlphaGenome to that narrow fusion is particularly poor. This is evidence against those recipes, not proof that the raw modalities are useless.\n"
)
add(
    "The graph experiment uses the pinned TxPert edge-attention formulation with documented adaptations: external node features, native torch aggregation, FIT-only normalization, no expander edges, no auxiliary local GAT, typed signed Joung channels, and a2057-perturbation-node graph. It is not a reproduction of the full released TxPert architecture. Operator checks establish query dependence, edge-type dependence, correct aggregation and FIT-only normalization. PPI improves TUNE over the matched self-only encoder. Joung adds no TUNE gain at either checkpoint. Neither graph recipe beats the fixed PPI32 append. [Operator checks](prior_dedup/graph-36347316885/operator_checks.json).\n"
)
add(
    "**Identity and coefficient diagnostics.** Student-query128 statistics are distinguished from the fixed Family64 similarity statistics.\n"
)
add(
    "| Arm | Seed | FIT coeff rowcorr | TUNE coeff rowcorr | FIT teacher cosine | Student stable rank | Student pair cosine | HOLD query-only PD |"
)
add("|---|---:|---:|---:|---:|---:|---:|---:|")
for r in records:
    v = r["collapse"]["student_query"]
    add(
        f"| {r['variant']} | {r['seed']} | {r['coefficient_row_correlation']['fit']:.6f} | {r['coefficient_row_correlation']['tune']:.6f} | {r['teacher_alignment_fit']:.6f} | {v['centered_stable_rank']:.3f} | {v['pairwise_cosine_mean']:.6f} | {r['query_only_hold_PD']:.6f} |"
    )
add(
    "\n**HOLD retrieval diagnostics.** Logit columns show standard deviations across query/donor pairs.\n"
)
add(
    "| Arm | Seed | Effective donors (entropy) | Entropy | Top1 mass | Top10 mass | Family logit SD | Response logit SD |"
)
add("|---|---:|---:|---:|---:|---:|---:|---:|")
for r in records:
    v = r["retrieval"]["hold"]
    add(
        f"| {r['variant']} | {r['seed']} | {v['mean_effective_donors_entropy']:.3f} | {v['mean_entropy']:.6f} | {v['mean_top1_mass']:.6f} | {v['mean_top10_mass']:.6f} | {v['family_logit_std']:.6f} | {v['response_logit_std']:.6f} |"
    )
add(
    "\nAll FIT/TUNE coefficient-MSE, coefficient-correlation loss, identity loss and per-epoch histories, all three splits’ retrieval diagnostics, Family64 statistics, checkpoint hashes, input hashes, prediction hashes, source commit and run references are in [all_arm_accounting.json](prior_dedup/all_arm_accounting.json). TUNE teacher alignment/identity loss is null because this fixed-teacher evaluation has no observed-response TUNE teacher keys; it is not silently estimated from HOLD or fitted with TUNE.\n"
)
add("**Run and storage provenance.**\n")
add("| Run | Executed source | Viper revision | Verified files |")
add("|---|---|---|---:|")
for run, v in runs.items():
    add(
        f"| [{run}](https://github.com/pvd232/rico-rebuild/actions/runs/{run}) | `{v['source_commit']}` | `{v['viper']['revision']}` | {v['verified_files']} |"
    )
add(
    "\nThe initial36346755938 attempt completed the root replay but failed while creating the restore provider because its destination directory did not exist. No new arm trained. The successful screen fixed that setup error. The confirmation prepare receipt’s generic seed field is clarified in [execution_annotation.json](prior_dedup/confirm-36348112280/execution_annotation.json); actual executed seeds and checkpoint records are123461/123462.\n"
)
add(
    "**Coherent target design and what remains.** Maintain one source registry with explicit identifier/coverage contracts. Put GO, protein sequence, annotations and each AlphaGenome assay in named non-graph inputs. Keep physical interactions and external response/curated-regulatory evidence as distinct typed relations; derived diffusion views are transformations, not new evidence sources. A shared node-feature trunk may feed a graph residual without pretending that its inputs are independent additional priors. Exact duplicate columns change effective regularization; semantic overlap among different sources is a separate issue.\n"
)
add(
    "The selected change is the measured PPI-only propagation substitution. Full deduplication remains unresolved: current shared fusion still repeats GO/PPI, RNA completion still depends on it, the separate Family64 similarity/teacher-conditioning branch remains, and global identifier repair is outstanding. The new clean graph and fusion branches are stopped after their negative screens. Controls are unchanged. A future cleanup should address the source/identifier contract and preserve useful FIT-learned geometry rather than promote one of these losing recipes.\n"
)
report_text = "\n".join(md)
for old, new in {
    "seeds123460": "seeds 123460",
    "error0.0": "error 0.0",
    "The769-D": "The 769-D",
    "row-normalized256-D": "row-normalized 256-D",
    "penalty0.75": "penalty 0.75",
    "merges2,003": "merges 2,003",
    "with54": "with 54",
    "covering2,057": "covering 2,057",
    "and171,520": "and 171,520",
    "human16kb": "human 16 kb",
    "ontologyEFO": "ontology EFO",
    "original2,003": "original 2,003",
    "trains16": "trains 16",
    "endpoint0.608": "endpoint 0.608",
    "gap is0.018": "gap is 0.018",
    "a2057-perturbation-node": "a graph of 2,057 perturbation nodes",
    "a graph of 2,057 perturbation nodes graph": "a graph of 2,057 perturbation nodes",
    "Student-query128": "Student-query 128-D",
    "initial36346755938": "initial 36346755938",
    "are123461": "are 123461",
    "all 15 new": "all 15 new",
}.items():
    report_text = report_text.replace(old, new)
REPORT.write_text(report_text)
index = Path("docs/results/direct_mil_gap/RESULTS.md")
text = index.read_text()
title = text.splitlines()[0]
notice = "> Prior-source audit and deduplication: [all 15 new trained results, source accounting and PPI-only confirmation](PRIOR_DEDUP_RESULTS.md). Selected canonical HOLD **0.590255683**; paired mean HOLD **0.590032063**. Broader cleanup and graph replacements lost TUNE; controls remain fixed.\n"
if notice not in text:
    index.write_text(text.replace(title + "\n", title + "\n\n" + notice, 1))
print(
    json.dumps(
        {
            "candidate": str(NEW),
            "metrics": candidate["metrics"],
            "deltas": candidate["selection"],
            "arms": len(records),
            "report": str(REPORT),
        },
        indent=2,
    )
)
