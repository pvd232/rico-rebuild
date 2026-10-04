"""Format recorded Actions metrics only; never evaluate models locally."""

import argparse
import json
import statistics
from pathlib import Path

ROOT = Path("archive/reports/direct_mil_gap")
BASE = ROOT / "crossfit"
TARGET = 0.6084864347447181


def read(p):
    return json.loads(p.read_text())


def mean(rows, key):
    return statistics.mean(r[key] for r in rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--normalization-run")
    args = p.parse_args()
    screen = "36337302608"
    confirm = "36337643480"
    runs = [screen, confirm]
    rows = []
    for run in runs:
        z = read(BASE / run / "results.json")
        for r in z:
            r["run"] = run
        rows.extend(z)
    freeze = read(BASE / confirm / "tune_freeze.json")
    selected = freeze["selected"]
    refs = [r for r in rows if r["mode"] == "reference"]
    win = [r for r in rows if r["mode"] == "OOF_lower_shrink"]
    report = [
        "# FIT cross-fitting and teacher-input probes",
        "",
        "All experiments ran through GitHub Actions on `mantra-rico-l4` (NVIDIA L4). Metrics here use the adopted historical-treated/current-controls evaluation population unless explicitly marked otherwise. The cluster control predictor, control descriptors, control-program bank, and alpha10000 gene shift remained frozen.",
        "",
        "## Cross-fitted calibration result",
        "",
        f"The seven-variant canonical screen selected `OOF_lower_shrink` on TUNE (+{read(BASE / screen / 'tune_freeze.json')['best_delta_TUNE']:.9f}). Only that arm and the immutable reference were confirmed across the other two seeds. The final paired mean-TUNE winner is **`{selected}`**.",
        "",
        "| Three-seed comparison | Mean TUNE | Mean HOLD | Delta TUNE | Delta HOLD |",
        "|---|---:|---:|---:|---:|",
        f"| Frozen reference | {mean(refs, 'TUNE_PD'):.9f} | {mean(refs, 'Step03_HOLD_PD'):.9f} | — | — |",
        f"| OOF lower shrink | {mean(win, 'TUNE_PD'):.9f} | {mean(win, 'Step03_HOLD_PD'):.9f} | {mean(win, 'TUNE_PD') - mean(refs, 'TUNE_PD'):+.9f} | {mean(win, 'Step03_HOLD_PD') - mean(refs, 'Step03_HOLD_PD'):+.9f} |",
        "",
        "The historical-strength residual corrections failed TUNE. Adding route16 did not rescue them. The lower-shrink result is the predeclared alpha1400/shrink0.20/no-slope readout over coefficient210 plus the existing control20. Selection never used HOLD. A small TUNE advantage is not evidence that the historical HOLD gap has been recovered.",
        "",
        "## Every completed calibration arm",
        "",
        "Each arm retains the exact full-FIT selected production student. Calibration arms additionally trained fold-specific students to produce their FIT readout-training predictions. The delta is paired against the same frozen seed.",
        "",
        "| Arm | Changed from frozen current | Retrained? | TUNE PD | Step02 HOLD | Step03 HOLD | Paired delta HOLD | Run |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        report.append(
            f"| {r['arm']} | {r['spec'] or 'none'} | OOF only: {r['OOF_students_retrained']} | {r['TUNE_PD']:.9f} | {r['Step02_HOLD_PD']:.9f} | {r['Step03_HOLD_PD']:.9f} | {r['delta_HOLD']:+.9f} | [{r['run']}](https://github.com/pvd232/rico-rebuild/actions/runs/{r['run']}) |"
        )
    report += [
        "",
        "## Cross-fitting scope and limitations",
        "",
        "Three balanced perturbation folds were fixed with seed20260927. Each fold rebuilt response210 SVD/decoder/targets, teacher response64 projection, current Family64 conditioning/similarity, modern supervised shared encoder and student descriptor, teacher10, and student16 without that fold’s response labels. All treated cells of a perturbation remained together. Each held-out FIT prediction was decoded with that fold’s decoder before mapping to the calibrator’s common full-FIT coefficient frame. No common-frame information fed back into a fold model.",
        "",
        "The existing control system and fixed gene axis were conditioned on throughout. This is response-path cross-fitting conditional on that fixed control system, not a fully cross-fitted control pipeline. Fold models have951 or952 donors; the deployed frozen model has1427. That training-size and distribution mismatch remains. A failure of this readout recipe does not exclude all possible cross-fitting methods.",
        "",
        "Raw FIT cell projections used the restored202537 treated cells, the unchanged10576 controls, and frozen transport/mean anchors. The maximum projected mean consistency error was3.4347176551818848e-06. There was no lossy inverse reconstruction of210-D cells from saved64-D bags.",
        "",
        "All three original students replayed byte-exactly (maximum prediction error0.0) before the first intervention. Every fold student and fitted readout also passed fresh-process exact prediction replay. The canonical screen’s144 cloud files were verified; fold states, preprocessing, cell IDs, and source hashes are pinned.",
        "",
        "## Every completed fold model",
        "",
        "These are diagnostic OOF generators, not production candidates. All fold HOLD predictions were frozen before the calibration screen opened new-arm HOLD truth.",
        "",
        "| Fold | Seed | Training donors | Held-out FIT PD | TUNE PD | HOLD PD | Query-only HOLD |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    folds = []
    for run in runs:
        folds += read(BASE / run / "fold_results.json")
    for r in folds:
        report.append(
            f"| {r['fold']} | {r['seed']} | {r['donor_count']} | {r['OOF_PD']:.9f} | {r['TUNE_PD']:.9f} | {r['Step02_HOLD_PD']:.9f} | {r['query_only_HOLD_PD']:.9f} |"
        )
    report += [
        "",
        "Student identity rank/cosine/alignment, per-term losses, coefficient correlations and donor concentration/logit diagnostics are in each run’s JSON. For fold-training histories, the internal `tune` batch concatenates held-out FIT and external TUNE rows; those combined loss/correlation diagnostics must not be called external-TUNE-only. The table’s TUNE PD uses external TUNE alone. Calibration-arm student diagnostics are inherited unchanged from the frozen full-FIT upstream model.",
        "",
        "## Original scoring truth, kept separate",
        "",
        "This table applies the originally requested nominal recovery formula against0.574751 and0.6025499489 using original scoring truth. It must not be mixed with the adopted-population table above. Only canonical arms are included.",
        "",
        "| Arm | Original-truth HOLD | Delta vs0.574751 | Nominal recovered fraction |",
        "|---|---:|---:|---:|",
    ]
    for r in rows:
        if r["seed"] != 123460:
            continue
        value = r["original_truth_HOLD_PD"]
        delta = value - 0.574751
        report.append(
            f"| {r['arm']} | {value:.9f} | {delta:+.9f} | {100 * delta / (0.6025499489 - 0.574751):.3f}% |"
        )
    if args.normalization_run:
        run = args.normalization_run
        nrows = read(BASE / run / "results.json")
        nf = read(BASE / run / "tune_freeze.json")
        report += [
            "",
            "## Teacher normalization screen",
            "",
            "Only the current64-D teacher cell-input normalization changed. Response information, Family64 conditioning, architecture/objective, teacher10/student16, student descriptor, donors, scorer and control branch remained fixed. The full-FIT current teacher was first reconstructed exactly as a code-path gate. This does not claim to reconstruct the full historical teacher.",
            "",
            f"TUNE gate outcome: `{nf['selected']}`; promotion gate passed: `{nf['promotion_gate_passed']}`.",
            "",
            "| Arm | TUNE PD | HOLD PD | Delta HOLD vs frozen canonical | Query-only HOLD |",
            "|---|---:|---:|---:|---:|",
        ]
        for r in nrows:
            report.append(
                f"| {r['arm']} | {r['tune_PD']:.9f} | {r['step03_hold_PD']:.9f} | {r['step03_hold_PD'] - 0.5856209257676315:+.9f} | {r['query_only_hold_PD']:.9f} |"
            )
        runs.append(run)
    report += [
        "",
        "## Provenance and legality",
        "",
        "For fitted interventions: FIT used for fitting=yes; TUNE used for selection only=yes; FIT+TUNE refit=no; new-arm HOLD response truth accessed before prediction/configuration freeze=no. The source commit, checkpoint/readout hashes, input hashes, chosen epoch/config and HOLD prediction hash are recorded per arm in JSON. All cloud revisions below are verified.",
        "",
        "| Actions run | Source commit | Viper revision | Verified files |",
        "|---|---|---|---:|",
    ]
    for run in runs:
        cloud = read(BASE / run / "cloud_results.ref.json")
        verification = read(BASE / run / "runner_verification.json")
        commit = verification["source_commit"]
        report.append(
            f"| [{run}](https://github.com/pvd232/rico-rebuild/actions/runs/{run}) | `{commit}` | `{cloud['snapshot']['revision']}` | {cloud['files']} |"
        )
    report += [
        "",
        "The first readiness Action completed its GPU/artifact check but hit GitHub’s artifact quota during upload. The first restore attempt failed because the empty cache root had not yet been created; that was fixed before successful exact replay. Neither was a completed numerical arm. Results were persisted through the existing ViperCloud path.",
        "",
    ]
    (ROOT / "CROSSFIT_RESULTS.md").write_text("\n".join(report))
    (ROOT / "crossfit_accounting.json").write_text(
        json.dumps(
            {
                "selected": selected,
                "reference_mean_TUNE": mean(refs, "TUNE_PD"),
                "reference_mean_HOLD": mean(refs, "Step03_HOLD_PD"),
                "calibration_mean_TUNE": mean(win, "TUNE_PD"),
                "calibration_mean_HOLD": mean(win, "Step03_HOLD_PD"),
                "rows": rows,
                "folds": folds,
            },
            indent=2,
        )
        + "\n"
    )
    print("REPORT_WRITTEN", ROOT / "CROSSFIT_RESULTS.md")


if __name__ == "__main__":
    main()
