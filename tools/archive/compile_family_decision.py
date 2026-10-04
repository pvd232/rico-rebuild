"""Consolidate completed two-L4 experiments without changing model selection."""

import ast
import json
import subprocess
from pathlib import Path

from rico.domain.shared_program.serialization import file_sha256
from rico.stages.shared_program import SharedProgramTrainConfig


def main():
    root = Path.cwd()
    base = (
        root / "archive/reports/direct_mil_gap/regulatory_priors/architecture_cleanup"
    )
    results = {}
    prefixes = (
        "gene_supervision_",
        "frozen_annotation_",
        "gene_ridge_",
        "flat_annotation_",
        "modern_family_proxy_",
        "annotation_covariate_",
    )
    for folder in (base, root / "archive/references/secondary_runs"):
        for p in folder.glob("*/result.json"):
            if p.parent.name.startswith(prefixes):
                d = json.loads(p.read_text())
                assert "hold" in d and "tune" in d
                results[p.parent.name] = dict(d, result_path=str(p.relative_to(root)))
    arms = {
        n: next(
            v
            for k, v in results.items()
            if k.startswith("annotation_covariate_" + n + "_2026")
        )
        for n in ("legacy", "no_hash", "no_flags", "uncapped", "modern", "modern_no_go")
    }
    assert all(v["teacher_trajectory_identical"] for v in arms.values())
    chosen = next(
        v for k, v in results.items() if k.startswith("modern_family_proxy_removed_")
    )
    other = next(
        v for k, v in results.items() if k.startswith("modern_family_proxy_retained_")
    )
    records = [
        json.loads((root / d["result_path"]).with_name("training.json").read_text())
        for d in (chosen, other)
    ]
    n = min(len(r["teacher_history"]) for r in records)
    assert records[0]["teacher_initial_sha256"] == records[1]["teacher_initial_sha256"]
    assert records[0]["teacher_history"][:n] == records[1]["teacher_history"][:n]
    old = subprocess.check_output(
        ["git", "show", "08705aa4:tools/prepare_modern_family.py"], text=True
    )
    original = next(
        n
        for n in ast.parse(old).body
        if isinstance(n, ast.FunctionDef) and n.name == "fit_grouped"
    )
    moved = next(
        n
        for n in ast.parse(
            (root / "src/rico/priors/supervised_family.py").read_text()
        ).body
        if isinstance(n, ast.FunctionDef) and n.name == "fit_grouped"
    )
    assert ast.dump(original) == ast.dump(moved), (
        "Ridge arithmetic changed during modularization"
    )
    allowed = SharedProgramTrainConfig.model_fields
    r = chosen["config"]
    config = {k: v for k, v in r.items() if k in allowed}
    config.update({k: v for k, v in r["architecture"].items() if k in allowed})
    (root / "configs/shared_program_modern_baseline.json").write_text(
        SharedProgramTrainConfig(**config).model_dump_json(indent=2) + "\n"
    )
    out = root / "archive/reports/family_decision"
    out.mkdir(parents=True, exist_ok=True)
    compact = {
        k: {
            n: v[n] for n in ("tune", "hold", "selected_epoch", "commit", "result_path")
        }
        for k, v in results.items()
    }
    decision = dict(
        accepted="modern_family_proxy_removed",
        full_Family64_replacement=False,
        modern_annotations_in_every_Family64_consumer=True,
        CORUM_removed_from_student_and_canonical_proxy=True,
        hash_features=False,
        heuristic_superclasses=False,
        per_gene_membership_cap=False,
        input_manifest_sha256=file_sha256(
            root / "inputs/modern_family_proxy_removed/manifest.json"
        ),
        tune=chosen["tune"],
        hold=chosen["hold"],
        historical_threshold=0.6210926288210394,
        development_HOLD_threshold_met=chosen["hold"] >= 0.6210926288210394,
        paired_HOLD={
            k: v
            for k, v in chosen["comparisons"]["baseline"]["hold"].items()
            if k != "per_identity"
        },
        modern_proxy_arms_teacher_exact=True,
        common_teacher_epochs=n,
        source_refactor_AST_exact=True,
        annotation_arms_teacher_exact=True,
        independent_generalization_claim=False,
        model_training_commit=chosen["commit"],
        experiments=compact,
        native_verification_receipt="archive/reports/final_modern_family/verification.json",
    )
    assert decision["development_HOLD_threshold_met"]
    (out / "decision.json").write_text(json.dumps(decision, indent=2) + "\n")
    lines = [
        "# Family64 replacement decision",
        "",
        "**Accepted fallback:** modern canonical annotations in every Family64 consumer, with CORUM removed from student and proxy descriptors. TUNE **%.9f**, development HOLD **%.9f** versus historical HOLD **%.9f**."
        % (chosen["tune"], chosen["hold"], decision["historical_threshold"]),
        "",
        "Graph replacement failed the score criterion. The fallback retains supervised Family64 and existing Interaction112, without arbitrary hashes, heuristic superclass flags, membership truncation or a duplicate GO257 block. It uses the existing GeneCatalog/GeneIdentity classes. No new residual shortcut or distillation was added.",
        "",
        "## The annotation covariate was tested",
        "",
        "| Student-only intervention | TUNE | HOLD | HOLD change vs refit control |",
        "|---|---:|---:|---:|",
    ]
    for name, d in arms.items():
        lines.append(
            "| %s | %.9f | %.9f | %+.9f |"
            % (name, d["tune"], d["hold"], d["hold"] - arms["legacy"]["hold"])
        )
    lines += [
        "",
        "Teacher, controls, canonical proxies, Interaction112, noise scale, architecture and recipe were held fixed. Complete common teacher trajectories matched exactly. The legacy control recovers the historical HOLD score within 3e-8. Removing hashes helped for this seed; superclass removal and restoring the three capped memberships were negligible; complete modern content remained competitive. Annotation cleanup alone does not explain the large graph-replacement regression. These controls do not identify which graph-learning, interaction-encoding or retrieval mechanism caused that regression.",
        "",
        "## Full-system clean fallback",
        "",
        "| Canonical proxy descriptor | TUNE | HOLD |",
        "|---|---:|---:|",
        "| Modern Family64, CORUM retained | %.9f | %.9f |"
        % (other["tune"], other["hold"]),
        "| Modern Family64, CORUM removed | %.9f | %.9f |"
        % (chosen["tune"], chosen["hold"]),
        "",
        "The accepted HOLD gain is %.9f; paired gene-bootstrap 95%% interval [%.9f, %.9f]. This interval is conditional on this seed and development set. HOLD was repeatedly inspected during development, so this is not independent final-test evidence."
        % (decision["paired_HOLD"]["delta"], *decision["paired_HOLD"]["ci95"]),
        "",
        "Methods and diagrams: `MODERN_FAMILY_METHODS.md`. Explicit implementation review: `FINAL_FAMILY_REVIEW.md`. Promoted recipe: `configs/shared_program_modern_baseline.json`, using `inputs/modern_family_proxy_removed`. Native Viper verification: `archive/reports/final_modern_family/verification.json`. Verified preservation indices: `archive/reports/family_archive/*/publication.json`.",
        "",
        "## Completed replacement experiments",
        "",
        "| Experiment | TUNE | HOLD |",
        "|---|---:|---:|",
    ]
    for name, d in sorted(compact.items()):
        if not name.startswith(("modern_family_proxy_", "annotation_covariate_")):
            lines.append("| %s | %.9f | %.9f |" % (name, d["tune"], d["hold"]))
    (root / "FAMILY_EXPERIMENT_DECISION.md").write_text("\n".join(lines) + "\n")
    print(
        "DECISION_READY",
        json.dumps(
            {
                k: v
                for k, v in decision.items()
                if k not in ("experiments", "paired_HOLD")
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
