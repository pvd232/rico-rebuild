"""Publish recorded teacher restoration results and the confirmed raw210 pin."""

import argparse
import copy
import json
import statistics
from pathlib import Path

ROOT = Path("archive/reports/direct_mil_gap")
BASE = ROOT / "crossfit"
PARENT = Path("configs/frozen_direct_mil_teacher_response210_candidate_2026-09-27.json")
DEST = Path("configs/frozen_direct_mil_teacher_raw210_candidate_2026-09-27.json")
TARGET = 0.6084864347447181
read = lambda path: json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rng-run", required=True)
    args = parser.parse_args()
    screen, joint, confirmation = "36340633240", "36340762261", "36341109405"
    runs = [screen, joint, args.rng_run, confirmation]
    prior = read(PARENT)
    ref = prior["per_seed"]
    rows = [dict(r, run=run) for run in runs for r in read(BASE / run / "results.json")]
    canonical = [r for r in rows if r["seed"] == 123460]
    selected = read(BASE / confirmation / "tune_freeze.json")["selected"]
    assert selected == "raw_coefficient_bag"
    assert max(canonical, key=lambda r: r["tune_PD"])["variant"] == selected
    chosen = [r for r in rows if r["variant"] == selected]
    assert len(chosen) == 3
    mean_tune = statistics.mean(r["tune_PD"] for r in chosen)
    mean_hold = statistics.mean(r["step03_hold_PD"] for r in chosen)
    cr = next(r for r in chosen if r["seed"] == 123460)
    by = {r["variant"]: r for r in canonical}
    for run in runs:
        assert read(BASE / run / "cloud_results.ref.json")["all_cloud_files_verified"]
        assert (
            read(BASE / run / "runner_verification.json")["maximum_absolute_error"]
            == 0.0
        )
        assert (
            read(BASE / run / "teacher_verification.json")["maximum_absolute_error"]
            == 0.0
        )
    cfg = copy.deepcopy(prior)
    prefix = f"experiments/direct_mil_press_graph/{screen}/teachers/{selected}"
    cfg.update(
        name="raw210_teacher_historical_normalization",
        selected=selected + ":none",
        status="TUNE-selected strict follow-up with positive paired mean HOLD",
        source_commit=cr["source_commit"],
        github_run_id=screen,
        viper=read(BASE / screen / "cloud_results.ref.json")["snapshot"],
        upstream_config=str(PARENT),
        upstream_viper=prior["viper"],
        changed_components=[
            "teacher.cell_coordinate_frame.raw210",
            "teacher.cell_normalization.sampled_FIT_including_padding",
            "student.retrained_against_changed_teacher",
        ],
    )
    cfg["teacher"] = {
        "cell_input_width": 210,
        "conditioning_width": 64,
        "identity_width": 128,
        "construction": "Raw210 coefficient frame recovered from all210 orthogonal coordinates; historical sampled-FIT normalization including masked padding",
        "checkpoint": prefix + "/teacher.pt",
        "checkpoint_sha256": cr["teacher_checkpoint_sha256"],
        "keys": prefix + "/keys.npz",
        "keys_sha256": cr["teacher_keys_sha256"],
        "bags": prefix + "/bags.npz",
        "bags_sha256": cr["teacher_bags_sha256"],
        "query": prefix + "/query.npz",
        "query_sha256": cr["teacher_query_sha256"],
        "objective": "Current standardized coefficient MSE + gene MSE + standardized retrieval MSE +0.2 retrieval correlation loss",
        "initialization": "Same deterministic current teacher constructor as the paired response210 root; no warm start from a fitted teacher",
    }
    cfg["architecture"]["teacher"] = (
        "Raw response210 teacher, current Family64 conditioning, epoch10"
    )
    cfg["selection"] = {
        "rule": "Maximum canonical TUNE across the nine declared restoration arms, followed by positive paired mean TUNE across three fixed student seeds",
        "confirmation_run": confirmation,
        "selected_before_confirmation_HOLD": True,
        "HOLD_used_for_selection": False,
        "minimum_effect_threshold": 0.0,
        "canonical_decision": "configs/direct_mil_teacher_contract_confirmation_2026-09-27.json",
        "final_constructor_diagnostic": "Negative on TUNE; does not change the selected arm",
        "canonical_TUNE_delta": cr["tune_PD"] - ref["123460"]["TUNE_PD"],
        "canonical_HOLD_delta": cr["step03_hold_PD"] - ref["123460"]["HOLD_PD"],
        "mean_TUNE_delta": mean_tune - prior["metrics"]["mean_TUNE"],
        "mean_HOLD_delta": mean_hold - prior["metrics"]["mean_HOLD"],
    }
    cfg["metrics"] = {
        "canonical_TUNE": cr["tune_PD"],
        "canonical_HOLD": cr["step03_hold_PD"],
        "mean_TUNE": mean_tune,
        "mean_HOLD": mean_hold,
        "n_seeds": 3,
        "canonical_remaining_gap_to_historical": TARGET - cr["step03_hold_PD"],
    }
    cfg["per_seed"] = {}
    for r in chosen:
        stem = f"experiments/direct_mil_press_graph/{r['run']}/arms/{r['arm']}"
        cfg["per_seed"][str(r["seed"])] = {
            "source_commit": r["source_commit"],
            "github_run_id": r["run"],
            "viper": read(BASE / r["run"] / "cloud_results.ref.json")["snapshot"],
            "student_checkpoint": stem + "/model.pt",
            "checkpoint_sha256": r["checkpoint_sha256"],
            "HOLD_prediction": stem + "/hold.npz",
            "HOLD_prediction_sha256": r["hold_prediction_sha256"],
            "TUNE_PD": r["tune_PD"],
            "HOLD_PD": r["step03_hold_PD"],
            "original_truth_HOLD_PD": r["original_truth_hold_PD"],
            "input_artifact_hashes": r["input_artifact_hashes"],
        }
    cfg.pop("metadata_correction", None)
    cfg["report"] = "docs/results/direct_mil_gap/TEACHER_RESTORATION_RESULTS.md"
    cfg["limitations"] = [
        "Canonical HOLD is slightly below the preserved response210 checkpoint; the gain is in paired three-seed mean",
        "Raw coordinate frame and sampled-FIT normalization are a joint input-contract intervention; their separate effects are not identified here",
        "Three student seeds share one teacher; this is not a teacher-seed uncertainty estimate",
        "Does not recover the historical0.608486 endpoint",
    ]
    DEST.write_text(json.dumps(cfg, indent=2) + "\n")
    dt = mean_tune - prior["metrics"]["mean_TUNE"]
    dh = mean_hold - prior["metrics"]["mean_HOLD"]
    lines = [
        "# Completed calibration and historical teacher restoration tranche",
        "",
        "The seven-arm cross-fitted calibration panel, the first eight teacher mechanism probes, and the remaining historical teacher recipe tests are complete. The latter comprise six single factors, three declared coupled tests, and one final constructor/RNG diagnostic. Only the restoration screen’s TUNE winner received two extra student-seed confirmations.",
        "",
        f"The surviving follow-up is **raw210 cell coordinates plus historical sampled-FIT normalization**, retaining the current teacher objective and10-epoch budget. It reaches **mean TUNE {mean_tune:.9f} ({dt:+.9f})** and **mean HOLD {mean_hold:.9f} ({dh:+.9f})** versus the previously promoted response210 model. Canonical HOLD is **{cr['step03_hold_PD']:.9f}**, slightly below the prior **{ref['123460']['HOLD_PD']:.9f}**. Both checkpoints remain pinned: [raw210 follow-up](../../configs/frozen_direct_mil_teacher_raw210_candidate_2026-09-27.json) and [previous response210](../../configs/frozen_direct_mil_teacher_response210_candidate_2026-09-27.json).",
        "",
        "This is one student at inference. The three-seed mean summarizes separate confirmation runs; predictions are not ensembled. All numerical execution used GitHub Actions on mantra-rico-l4. Controls, ctrl19/control20, the cluster predictor and gene-shift path stayed frozen.",
        "",
        "## Calibration outcome",
        "",
        "All seven declared cross-fitted calibration variants were evaluated, and the TUNE-selected lower-shrink arm was confirmed on two extra student seeds. Mean TUNE increased by0.000587178; mean HOLD changed from0.587319453 to0.587171514, a loss of0.000147938. This panel used the frozen model before the response210 teacher intervention. It does not estimate calibration on the new raw210 teacher. The complete table and FIT cross-fitting details are in [CROSSFIT_RESULTS.md](CROSSFIT_RESULTS.md). No calibration is added to the pinned teacher candidates.",
        "",
        "## Every remaining teacher-contract arm",
        "",
        "Scores use the adopted historical-treated/current-controls truth. Every arm retrains the student at16 epochs with its descriptor, objective, donors, scorer, response basis, decoder and control path fixed. Teachers are retrained for canonical arms; the two confirmation students reuse the exact selected teacher. Step02 and Step03 HOLD coincide because there is no added readout calibration. Deltas compare the same student seed against the promoted response210 root.",
        "",
        "| Arm | Changed from response210 root | Retrained? | TUNE PD | Step02 HOLD PD | Step03 HOLD PD | Paired delta HOLD | Incremental recovered gap |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    labels = {
        "control_tail64": "Append FIT matched-control coefficient SVD64 to teacher query",
        "response40": "Append rebuilt structured FIT response40 to query",
        "cell_control20": "Append frozen cell-control20 to response210 bags",
        "raw_coefficient_bag": "Raw210 frame + historical sampled-FIT normalization",
        "historical_objective10": "Historical raw coefficient MSE + gene MSE; epoch10",
        "current_objective48": "Current teacher loss; epoch48",
        "historical_objective48": "Historical teacher loss and epoch48",
        "full_inputs_current10": "Raw230 bag + core84/response40 query; current loss/epoch10",
        "full_contract48": "Full reconstructed inputs + historical loss/epoch48; matched current initialization",
        "full_contract_clean_historical_rng": "Full reconstructed recipe + clean historical constructor/batch order",
    }
    lines.append(
        f"| Frozen canonical response210 | None | No | {ref['123460']['TUNE_PD']:.9f} | {ref['123460']['HOLD_PD']:.9f} | {ref['123460']['HOLD_PD']:.9f} | +0.000000000 | 0.000% |"
    )
    for r in rows:
        delta = r["step03_hold_PD"] - ref[str(r["seed"])]["HOLD_PD"]
        fraction = 100 * delta / (TARGET - ref[str(r["seed"])]["HOLD_PD"])
        retrained = "Teacher + student" if r["seed"] == 123460 else "Student only"
        lines.append(
            f"| {r['arm']} | {labels[r['variant']]} | {retrained} | {r['tune_PD']:.9f} | {r['step02_hold_PD']:.9f} | {r['step03_hold_PD']:.9f} | {delta:+.9f} | {fraction:.3f}% |"
        )
    lines += [
        "",
        "The recovery column measures the remaining same-population, same-seed gap to0.608486435. It is not the original0.574751 nominal recovery formula.",
        "",
        "## Seed confirmation",
        "",
        "| Seed | Reference TUNE | Raw210 TUNE | Reference HOLD | Raw210 HOLD | Delta HOLD |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for r in chosen:
        rr = ref[str(r["seed"])]
        lines.append(
            f"| {r['seed']} | {rr['TUNE_PD']:.9f} | {r['tune_PD']:.9f} | {rr['HOLD_PD']:.9f} | {r['step03_hold_PD']:.9f} | {r['step03_hold_PD'] - rr['HOLD_PD']:+.9f} |"
        )
    lines += [
        f"| Mean | {prior['metrics']['mean_TUNE']:.9f} | {mean_tune:.9f} | {prior['metrics']['mean_HOLD']:.9f} | {mean_hold:.9f} | {dh:+.9f} |",
        "",
        "The canonical TUNE winner was chosen before the extra-seed runs. Final selection compares paired three-seed mean TUNE. Individual student seeds were not selected by HOLD. Raw210 is a small mean gain, not a canonical HOLD gain and not evidence of a precise population-level improvement. The changed coordinate frame and normalization are bundled in this input-contract intervention; their individual contributions remain unseparated.",
        "",
        "## Coupled effects and stopping decisions",
        "",
    ]
    for key, metric in [("TUNE", "tune_PD"), ("HOLD", "step03_hold_PD")]:
        root = prior["metrics"]["canonical_" + key]
        interaction = (
            by["historical_objective48"][metric]
            - by["historical_objective10"][metric]
            - by["current_objective48"][metric]
            + root
        )
        combined = (
            by["full_contract48"][metric]
            - by["full_inputs_current10"][metric]
            - by["historical_objective48"][metric]
            + root
        )
        lines.append(
            f"{key}: objective×duration interaction **{interaction:+.9f}**; full-input×historical-training-recipe interaction **{combined:+.9f}**. These are measured difference-in-differences, not sums of standalone gains."
        )
    lines += [
        "",
        f"Historical response40 loses TUNE. The old loss, longer training, their combination, and the full reconstructed recipe also lose TUNE. The final clean historical constructor diagnostic reaches TUNE **{by['full_contract_clean_historical_rng']['tune_PD']:.9f}**, HOLD **{by['full_contract_clean_historical_rng']['step03_hold_PD']:.9f}**; it does not rescue the recipe. Those branches are closed without further sweeps.",
        "",
        "The control-response SVD tail and appended cell-control20 have small positive canonical signals, but neither wins TUNE. They have not received seed confirmation. No claim of a reliable gain is made for them, and the full-input joint arm does not isolate every possible pair of positive components.",
        "",
        "The results are conditional on the current student learning, coefficient memory, scorer and controls. A negative restored-teacher intervention does not invalidate the archived historical system or prove that all teacher/memory/student interactions have been exhausted.",
        "",
        "## What the teacher loss diagnostics show",
        "",
        "At the last training epoch, the promoted response210 teacher has gene MSE0.001778753 and retrieval correlation loss0.250716484. The full reconstructed historical recipe lowers gene MSE to0.001163899 but raises retrieval correlation loss to0.433274594. The historical loss improves its coefficient/gene head while its identity vectors are less useful for donor retrieval under the current stack. These are weighted last-epoch FIT training averages with lagged donor keys, not independent validation or final frozen-key retrieval metrics. Raw versus standardized coefficient MSE must not be compared as if they shared a scale. See [teacher training terms](teacher_contract_training_terms.json); full histories are in Viper.",
        "",
        "## Contract fidelity and legality",
        "",
        "The archived selected YAML specifies additive four-head attention, cell-response coefficients plus cell controls, core83+response40 conditioning, raw coefficient MSE plus gene MSE, and teacher48. The source hashes and selected YAML are preserved in this repository. The block called soft semantic16 was actually one-hot in the archived selected artifact. The rebuild preserves its raw-hard16 / rotated-semantic16 / rotated-spectral8 application rather than substituting a40-D PCA.",
        "",
        "The strict counterpart uses current control20 rather than historical control19, so its complete query has124 columns. Control-coefficient SVD, varimax and response-block graphs fit only FIT. Existing predicted controls remain unchanged; matched-control coefficient SVD is privileged FIT teacher context only. TUNE/HOLD do not receive response-cell teacher embeddings. The student, donor responses, decoder and gene shift retain their pinned current contracts.",
        "",
        "Reconstructing raw cell coordinates used every coordinate of the complete210-D orthogonal basis. The measured orthogonality error is7.002805824107838e-08; complete round-trip maximum error is2.002716064453125e-05 and relative error4.7531955260637915e-07. These are recorded floating-point errors in an invertible frame change, not a lossy inverse of64-D data. Cell IDs/masks match the pinned bags.",
        "",
        "The nine controlled arms share the current deterministic initial state and batch RNG. The final additional diagnostic uses the historical cell-first constructor and recorded batch seed with deterministic seeding; it does not reintroduce the student constructor bug. Historical FIT+TUNE feature fitting and privileged-TUNE teacher checkpoint selection are replaced by FIT-only feature fitting and fixed endpoints scored through the deployable student. This completes the tested strict analogue of the teacher recipe, not a byte-identical replay of historical upstream inputs that fall outside the current fitting contract.",
        "",
        "For every fitted arm: FIT fitting=yes; TUNE fitting=no; FIT+TUNE refit=no; HOLD fitting=no; new-arm HOLD predictions are hashed before truth is opened. All teachers and students passed fresh-process replay at maximum absolute error0.0. Extending the current teacher to48 also reproduced the pinned epoch10 parameters exactly before continuing.",
        "",
        "## Diagnostics for every completed arm",
        "",
        "| Arm | FIT coefficient r | TUNE coefficient r | FIT teacher cosine | FIT query stable rank | FIT pair cosine | Query-only HOLD |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        diag = r["collapse"]["student_query"]
        lines.append(
            f"| {r['arm']} | {r['coefficient_row_correlation']['fit']:.6f} | {r['coefficient_row_correlation']['tune']:.6f} | {r['teacher_alignment_fit']:.6f} | {diag['centered_stable_rank']:.6f} | {diag['pairwise_cosine_mean']:.6f} | {r['query_only_hold_PD']:.9f} |"
        )
    lines += [
        "",
        "| Arm | HOLD effective donors | Entropy | Top1 mass | Top10 mass | Family logit mean / SD | Response logit mean / SD |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for r in rows:
        d = r["retrieval"]["hold"]
        lines.append(
            f"| {r['arm']} | {d['mean_effective_donors_entropy']:.3f} | {d['mean_entropy']:.6f} | {d['mean_top1_mass']:.6f} | {d['mean_top10_mass']:.6f} | {d['family_logit_mean']:.6f} / {d['family_logit_std']:.6f} | {d['response_logit_mean']:.6f} / {d['response_logit_std']:.6f} |"
        )
    lines += [
        "",
        "FIT and TUNE per-term student loss histories, additional donor diagnostics and all artifact hashes are in the JSON records. TUNE student-to-teacher cosine is unavailable because no privileged TUNE teacher embeddings were constructed.",
        "",
        "## Original-truth accounting, separately",
        "",
        "| Canonical arm | Original-truth HOLD | Delta vs0.574751 | Nominal recovered fraction |",
        "|---|---:|---:|---:|",
    ]
    for r in canonical:
        value = r["original_truth_hold_PD"]
        lines.append(
            f"| {r['arm']} | {value:.9f} | {value - 0.574751:+.9f} | {100 * (value - 0.574751) / (0.6025499489 - 0.574751):.3f}% |"
        )
    lines += [
        "",
        "## Provenance",
        "",
        "| Actions run | Source commit | Viper revision | Verified files | Records |",
        "|---|---|---|---:|---|",
    ]
    for run in runs:
        cloud = read(BASE / run / "cloud_results.ref.json")
        verify = read(BASE / run / "runner_verification.json")
        lines.append(
            f"| [{run}](https://github.com/pvd232/rico-rebuild/actions/runs/{run}) | `{verify['source_commit']}` | `{cloud['snapshot']['revision']}` | {cloud['files']} | [JSON](crossfit/{run}/results.json) |"
        )
    lines += [
        "",
        "Each record includes the teacher and student checkpoint/key hashes, bag/query input hashes, HOLD prediction hash, exact component changes, fixed epoch settings and split-fitting flags. The initial response210 candidate and all prior selection records remain unchanged.",
        "",
    ]
    (ROOT / "TEACHER_RESTORATION_RESULTS.md").write_text("\n".join(lines))
    (ROOT / "teacher_restoration_accounting.json").write_text(
        json.dumps(
            {
                "selected_config": str(DEST),
                "mean_TUNE": mean_tune,
                "mean_HOLD": mean_hold,
                "delta_mean_TUNE": dt,
                "delta_mean_HOLD": dh,
                "rows": rows,
            },
            indent=2,
        )
        + "\n"
    )
    for name in ("RESULTS.md", "TEACHER_PROBE_RESULTS.md", "CROSSFIT_RESULTS.md"):
        p = ROOT / name
        text = "\n".join(
            line
            for line in p.read_text().split("\n")
            if not line.startswith("> Teacher restoration completed:")
        )
        parts = text.splitlines(keepends=True)
        notice = f"> Teacher restoration completed: [full contract screen and confirmed raw210 follow-up](TEACHER_RESTORATION_RESULTS.md). Canonical HOLD **{cr['step03_hold_PD']:.9f}**; mean HOLD **{mean_hold:.9f}**. Prior checkpoints remain pinned.\n\n"
        p.write_text("".join(parts[:2]) + notice + "".join(parts[2:]))
    print("PINNED", DEST)
    print("MEAN", mean_tune, mean_hold, "DELTA", dt, dh)


if __name__ == "__main__":
    main()
