"""Summarize already recorded L4 metrics; no local model execution."""

import argparse
import json
import statistics
from pathlib import Path

ROOT = Path("archive/reports/direct_mil_gap")
BASE = ROOT / "crossfit"
PIN = Path("configs/frozen_direct_mil_teacher_response210_candidate_2026-09-27.json")
TARGET = 0.6084864347447181
read = lambda path: json.loads(path.read_text())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--response-confirmation", required=True)
    p.add_argument("--conditioning-confirmation", required=True)
    args = p.parse_args()
    baseline = read(
        Path("configs/frozen_direct_mil_modern_family_candidate_2026-09-27.json")
    )
    pin = read(PIN)
    runs = [
        "36337723199",
        "36338248321",
        "36338641213",
        args.response_confirmation,
        args.conditioning_confirmation,
    ]
    rows = []
    for run in runs:
        for r in read(BASE / run / "results.json"):
            r = dict(r, run=run)
            if run == "36338248321":
                r["recorded_changed_components"] = r["changed_components"]
                r["changed_components"] = ["teacher.cell_information." + r["variant"]]
            rows.append(r)
    refs = baseline["per_seed"]
    mean = lambda group, key: statistics.mean(r[key] for r in group)
    promoted = [r for r in rows if r["variant"] == "response_complement146"]
    conditioning = [r for r in rows if r["variant"] == "conditioning_control20"]
    assert len(promoted) == len(conditioning) == 3
    canonical = next(r for r in promoted if r["seed"] == 123460)
    ref = refs["123460"]
    lines = [
        "# Teacher-input probes and promoted response210 candidate",
        "",
        f"Promoted candidate: [`response_complement146:none`](../../{PIN}). The teacher receives the full210-D cell-response information; the student retains its current176-D descriptor and is retrained against the resulting teacher keys. Canonical HOLD is **{canonical['step03_hold_PD']:.9f}**, versus **{ref['HOLD_PD']:.9f}** for the paired frozen reference.",
        "",
        f"Canonical TUNE also increases: {ref['TUNE_PD']:.12f} → {canonical['tune_PD']:.12f}, delta **{canonical['tune_PD'] - ref['TUNE_PD']:+.12f}**. The user waived the original+0.0002 screening cutoff and approved promotion of this TUNE-positive A/B. Both canonical TUNE and HOLD had been reported by that point. The original screening freeze remains unchanged; the promotion decision is recorded separately in the candidate config. This is a paired acceptance versus the reference, not a claim that this arm maximizes TUNE across all probes.",
        "",
        "The two extra student seeds used the same exact selected teacher checkpoint and fixed16 epochs. Their configurations were fixed before their HOLD scores were opened. They are a robustness check, with no new hyperparameter or checkpoint selection.",
        "",
        "All numerical work ran in GitHub Actions on `mantra-rico-l4` (NVIDIA L4). The adopted evaluation contract is `historical_treated_current_controls_v1`. No control predictor, control program, ctrl19/control20 prediction, matched-control anchor or gene-shift regression was refitted.",
        "",
        "## Paired three-seed results",
        "",
        "| Configuration | Mean TUNE | Mean HOLD | Delta TUNE | Delta HOLD |",
        "|---|---:|---:|---:|---:|",
        f"| Frozen reference | {baseline['metrics']['mean_TUNE']:.9f} | {baseline['metrics']['mean_HOLD']:.9f} | — | — |",
    ]
    for name, group in [
        ("Response210 (promoted)", promoted),
        ("Frozen control20 in teacher conditioning", conditioning),
    ]:
        lines.append(
            f"| {name} | {mean(group, 'tune_PD'):.9f} | {mean(group, 'step03_hold_PD'):.9f} | {mean(group, 'tune_PD') - baseline['metrics']['mean_TUNE']:+.9f} | {mean(group, 'step03_hold_PD') - baseline['metrics']['mean_HOLD']:+.9f} |"
        )
    lines += [
        "",
        "## Every completed teacher arm",
        "",
        "Step02 and Step03 scores coincide here because these arms add no Step03 calibration. Deltas are paired by seed. The recovery column is the incremental fraction of the same-seed gap between the frozen reference and0.608486435; it is not the original-population nominal formula.",
        "",
        "| Arm | Changed from current | Retrained? | TUNE PD | Step02 HOLD PD | Step03 HOLD PD | Paired delta HOLD | Incremental recovered gap |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    changes = {
        "sampled_valid_cells": "Teacher normalization over valid sampled cells",
        "historical_padding_inclusive": "Teacher normalization including sampled padding",
        "response_complement146": "Cell response64 →210; same first64 coordinates",
        "frozen_cell_control20": "Append frozen cell control20 to response64 bags",
        "conditioning_route16": "Append FIT observed response routes16 to teacher query",
        "conditioning_control20": "Append frozen predicted control20 to teacher query",
        "conditioning_route16_control20": "Append routes16 and frozen control20 to query",
        "conditioning_response64": "Append continuous FIT observed response64 to query",
    }
    lines.append(
        f"| Frozen canonical | None | No | {ref['TUNE_PD']:.9f} | {ref['HOLD_PD']:.9f} | {ref['HOLD_PD']:.9f} | +0.000000000 | 0.000% |"
    )
    for r in rows:
        rb = refs[str(r["seed"])]
        delta = r["step03_hold_PD"] - rb["HOLD_PD"]
        retrained = (
            "Student; exact teacher reused"
            if r["seed"] != 123460
            else "Teacher + student"
        )
        lines.append(
            f"| {r['arm']} | {changes[r['variant']]} | {retrained} | {r['tune_PD']:.9f} | {r['step02_hold_PD']:.9f} | {r['step03_hold_PD']:.9f} | {delta:+.9f} | {100 * delta / (TARGET - rb['HOLD_PD']):.3f}% |"
        )
    delta = canonical["step03_hold_PD"] - ref["HOLD_PD"]
    lines += [
        "",
        "## What the interventions establish",
        "",
        f"The response210 intervention recovers **{100 * delta / (TARGET - ref['HOLD_PD']):.2f}%** of the canonical remaining gap from0.585620926 to0.608486435. The remaining canonical gap is **{TARGET - canonical['step03_hold_PD']:.9f}**. This measures the effect of making the omitted146 response coordinates available to the teacher under the current training recipe. It does not establish that the remaining historical differences are irrelevant.",
        "",
        "The existing64 coordinates were retained byte-for-byte. The other146 coordinates were projected from restored raw FIT cells into the orthogonal complement of the same FIT response210 basis, using the frozen matching/control anchors. Maximum projected mean consistency error was8.717179298400879e-07. Existing teacher weights were copied and added input columns started at zero. Teacher10, student16, objectives, coefficient donors, student descriptor, Family64 similarity, inference scorer, decoder and shift were held fixed.",
        "",
        "Normalization-only alternatives both lost TUNE and were stopped. Route16 conditioning, alone or combined with frozen control20, also lost TUNE and was stopped. The conditioning screen selected the control20-query arm on canonical TUNE and confirmed that single configuration on two more student seeds. These probes reuse existing control predictions; they do not rebuild the control system.",
        "",
        "The historical core83+response40 conditioning contract is not exactly reproduced by these probes. In particular, the old control-coefficient SVD tail and rotated soft/spectral response40 mapping remain separate untested contract pieces. No arbitrary40-D PCA is labeled as the historical response40.",
        "",
        "The [cross-fitted calibration screen](CROSSFIT_RESULTS.md) was completed separately. Its selected lower-shrink readout improved mean TUNE by0.000587178 but lowered mean HOLD by0.000147938. It is not added to the response210 candidate without an interaction experiment.",
        "",
        "## Diagnostics",
        "",
        "FIT identity diagnostics below refer to the student query, not the unchanged Family64 descriptor. Donor/logit summaries use HOLD predictions. Privileged teacher alignment on TUNE is not applicable: the experiment did not construct teacher embeddings from TUNE response cells.",
        "",
        "| Arm | FIT coefficient r | TUNE coefficient r | FIT teacher cosine | FIT query stable rank | FIT mean pair cosine | Query-only HOLD PD |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        x = r["collapse"]["student_query"]
        lines.append(
            f"| {r['arm']} | {r['coefficient_row_correlation']['fit']:.6f} | {r['coefficient_row_correlation']['tune']:.6f} | {r['teacher_alignment_fit']:.6f} | {x['centered_stable_rank']:.6f} | {x['pairwise_cosine_mean']:.6f} | {r['query_only_hold_PD']:.9f} |"
        )
    lines += [
        "",
        "| Arm | Effective donors (entropy) | Entropy | Top1 mass | Top10 mass | Family logits mean / SD | Response logits mean / SD |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for r in rows:
        x = r["retrieval"]["hold"]
        lines.append(
            f"| {r['arm']} | {x['mean_effective_donors_entropy']:.3f} | {x['mean_entropy']:.6f} | {x['mean_top1_mass']:.6f} | {x['mean_top10_mass']:.6f} | {x['family_logit_mean']:.6f} / {x['family_logit_std']:.6f} | {x['response_logit_mean']:.6f} / {x['response_logit_std']:.6f} |"
        )
    lines += [
        "",
        "All FIT/TUNE loss terms and epoch histories, as well as FIT/TUNE donor summaries, are retained in the raw per-run JSON linked below. Calibration does not change the upstream identity diagnostics.",
        "",
        "## Original-truth accounting, kept separate",
        "",
        "This is the originally requested nominal formula against0.574751 and0.6025499489, using the original evaluation truth. It must not be combined with the adopted-population table above.",
        "",
        "| Canonical arm | Original-truth HOLD | Delta vs0.574751 | Nominal recovered fraction |",
        "|---|---:|---:|---:|",
    ]
    for r in rows:
        if r["seed"] == 123460:
            value = r["original_truth_hold_PD"]
            lines.append(
                f"| {r['arm']} | {value:.9f} | {value - 0.574751:+.9f} | {100 * (value - 0.574751) / (0.6025499489 - 0.574751):.3f}% |"
            )
    lines += [
        "",
        "## Provenance and fitting contract",
        "",
        "Every fitted arm uses FIT only. TUNE is used for evaluation/selection, not fitting. FIT+TUNE refit=no. HOLD responses are not used for fitting, and all new-arm HOLD predictions are hashed before their scores are opened. The canonical promotion exception to the minimum-effect screen is explicitly recorded above; original screen decisions are not rewritten.",
        "",
        "| Actions run | Source commit | Viper revision | Verified files | Result records |",
        "|---|---|---|---:|---|",
    ]
    for run in runs:
        cloud = read(BASE / run / "cloud_results.ref.json")
        verification = read(BASE / run / "runner_verification.json")
        assert (
            cloud["all_cloud_files_verified"]
            and verification["maximum_absolute_error"] == 0.0
        )
        lines.append(
            f"| [{run}](https://github.com/pvd232/rico-rebuild/actions/runs/{run}) | `{verification['source_commit']}` | `{cloud['snapshot']['revision']}` | {cloud['files']} | [JSON](crossfit/{run}/results.json) |"
        )
    lines += [
        "",
        "Each JSON row records input artifact hashes, teacher checkpoint/key hashes, student checkpoint hash, HOLD prediction hash, fixed epoch and exact component changes. Every completed student and teacher passed fresh-process replay with maximum absolute error0.0. The original cell-information results inherited an incorrect `cell_normalization` metadata prefix; the derived accounting corrects that label to `cell_information` and retains the original label alongside it. No predictions or raw results were changed.",
        "",
        "The first response210 confirmation attempt (36339221788) failed before training because the variant metadata was a list where initialization expected a mapping. The wrapper was corrected; this failed run produced no numerical arm.",
        "",
    ]
    (ROOT / "TEACHER_PROBE_RESULTS.md").write_text("\n".join(lines))
    (ROOT / "teacher_probe_accounting.json").write_text(
        json.dumps(
            {
                "promoted_config": str(PIN),
                "rows": rows,
                "response210_mean_TUNE": mean(promoted, "tune_PD"),
                "response210_mean_HOLD": mean(promoted, "step03_hold_PD"),
                "conditioning_mean_TUNE": mean(conditioning, "tune_PD"),
                "conditioning_mean_HOLD": mean(conditioning, "step03_hold_PD"),
            },
            indent=2,
        )
        + "\n"
    )
    for name in ("RESULTS.md", "CROSSFIT_RESULTS.md"):
        path = ROOT / name
        text = path.read_text()
        notice = f"> September27 teacher-input continuation: [all probes, seed confirmations and promoted response210 candidate](TEACHER_PROBE_RESULTS.md). Canonical HOLD **{canonical['step03_hold_PD']:.9f}**; three-seed mean HOLD **{mean(promoted, 'step03_hold_PD'):.9f}**.\n\n"
        text = "\n".join(
            line
            for line in text.split("\n")
            if not line.startswith("> September27 teacher-input continuation:")
        )
        lines = text.splitlines(keepends=True)
        text = "".join(lines[:2]) + notice + "".join(lines[2:])
        if name == "RESULTS.md":
            text = text.replace(
                "All model fitting, prediction, scoring and replay ran through GitHub Actions on **mantra-rico-l4-regular-2, NVIDIA L4**. New-arm selection is TUNE-only.",
                "For the original panel below, model fitting, prediction, scoring and replay ran through GitHub Actions on **mantra-rico-l4-regular-2, NVIDIA L4**. That original panel used TUNE-only selection. Later continuations document their runners and selection records separately.",
            )
        path.write_text(text)
    print(
        "Response210 means:",
        mean(promoted, "tune_PD"),
        mean(promoted, "step03_hold_PD"),
    )
    print(
        "Conditioning means:",
        mean(conditioning, "tune_PD"),
        mean(conditioning, "step03_hold_PD"),
    )


if __name__ == "__main__":
    main()
