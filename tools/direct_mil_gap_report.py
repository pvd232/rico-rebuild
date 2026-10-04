"""Aggregate saved Actions results. Never execute models or experiments locally."""

import json
import re
from pathlib import Path

ROOT = Path("archive/reports/direct_mil_gap")
CURRENT = 0.574751385138619
HISTORICAL = 0.6025499488874759
FOLDERS = (
    "frozen",
    "learning",
    "extra",
    "readout",
    "control",
    "requested",
    "teacher",
    "restoration",
    "rng",
    "target_closure",
    "memory_closure",
    "key_closure",
    "runtime",
    "post_readout",
    "final_seed_panel",
    "finalization",
)


def read(p):
    return json.loads(p.read_text())


rows = []
runs = []
for folder in FOLDERS:
    for path in sorted((ROOT / folder).rglob("results.json")):
        if any("baseline" in part for part in path.parts):
            continue
        record = read(path)
        if not isinstance(record, list):
            continue
        cp = path.parent / "cloud_results.ref.json"
        cloud = read(cp) if cp.exists() else None
        match = re.search(r"(36\d{9})", str(path))
        run = match.group(1) if match else None
        runs.append({"panel": folder, "run": run, "cloud": cloud})
        rows.extend(
            {
                **r,
                "panel": folder,
                "result_path": str(path),
                "evaluation_run_id": run,
                "viper_results": cloud,
            }
            for r in record
            if "step03_hold_PD" in r
        )
current = next(r for r in rows if r["arm"] == "CURRENT")
ap = list((ROOT / "archived").glob("*/historical_diagnostics.json"))
archived = read(ap[0]) if ap else {}
fields = (
    "coefficient_row_correlation",
    "teacher_alignment_fit",
    "teacher_alignment_tune",
    "collapse",
    "retrieval",
    "query_only_hold_PD",
)
for r in rows:
    if r["panel"] == "readout":
        src = current if r["upstream"] == "current" else archived
        for k in fields:
            if r.get(k) is None and k in src:
                r[k] = src[k]
        r["diagnostic_inheritance"] = (
            "Unchanged Step02 coefficients and identities; query-only PD before calibration, current shift"
        )
        r["diagnostic_source_run"] = src.get("github_run_id")
        if not r.get("checkpoint_sha256"):
            r["checkpoint_sha256"] = src.get("checkpoint_sha256")
        p = read(Path(r["result_path"]).parent / "protocol.json")
        r["input_artifact_hashes"] = p.get("input_artifact_hashes", {})
        r["archival_input_hashes"] = {
            x["role"]: x["sha256"] for x in p["archival_inputs"]["files"]
        }
    if r["arm"].startswith("memory_"):
        r.setdefault("legality", {})["FIT_used_for_fitting"] = True
        r["fitting_scope"] = (
            "FIT-only donor-memory moment/covariance/neighborhood transform; no student refit"
        )
    missing = {
        k: (
            "Frozen current archive has no TUNE teacher keys"
            if k == "teacher_alignment_tune"
            else "Unavailable in original panel"
        )
        for k in fields
        if r.get(k) is None
    }
    r["unavailable_diagnostics"] = {**r.get("unavailable_diagnostics", {}), **missing}
    if r.get("historical_diagnostic"):
        r.setdefault("legality", {})["upstream_strict_certified"] = False
        r["legality"]["archived_upstream_FIT_plus_TUNE"] = (
            "No response-dependent archived input: random initial state only"
            if r["arm"] == "initial_archived"
            else "Not identified in raw interaction append; kept diagnostic pending full source certification"
            if r["arm"] == "interaction32_student"
            else "Present in basis/completion/shift; see source evidence"
        )
    r["new_FIT_plus_TUNE_refit"] = False
    if r["arm"] == "control_archived_shift":
        r["FIT_plus_TUNE_refit_scope"] = (
            "Archived upstream shift-model refit; no new fit in this counterfactual"
        )
    r["hold_truth_access_scope"] = (
        "No new-arm HOLD scores before its freeze; immutable baseline replay is a separate required prior gate"
    )
(ROOT / "ALL_ARMS.json").write_text(json.dumps(rows, indent=2) + "\n")


def get(name, epoch=None):
    return next(
        (
            r
            for r in rows
            if r["arm"] == name and (epoch is None or r.get("epoch") == epoch)
        ),
        None,
    )


notes = ROOT / "FINDINGS.md"
lines = [
    notes.read_text() if notes.exists() else "# Direct-MIL gap decomposition",
    "",
    "## Main A/B table",
    "",
    "R=(arm−0.574751385138619)/(0.6025499488874759−0.574751385138619). Single-factor recovery is relative to CURRENT, not additive attribution. † denotes historical diagnostics; * marks each arm's TUNE-selected checkpoint. All completed checkpoints are shown. C19 changes evaluation truth. For current identity readout, Step02=Step03.",
    "",
    "| Arm | Changed from current | Retrained? | TUNE PD | Step02 HOLD PD | Step03 HOLD PD | Δ HOLD vs 0.574751 | Cumulative recovered gap |",
    "|---|---|---|---:|---:|---:|---:|---:|",
]
for r in rows:
    name = r["arm"] + ("@" + str(r["epoch"]) if "epoch" in r else "")
    name += (" †" if r.get("historical_diagnostic") else "") + (
        " *" if r.get("selected") else ""
    )
    changed = ", ".join(r.get("changed_components", [])) or "none"
    trained = (
        "Readout only"
        if r.get("readout_FIT_fitted")
        else "Yes"
        if r.get("retrained", r.get("retrained_student", False))
        else "No"
    )
    pd = r["step03_hold_PD"]
    lines.append(
        f"| {name} | {changed} | {trained} | {r['tune_PD']:.9f} | {r['step02_hold_PD']:.9f} | {pd:.9f} | {pd - CURRENT:+.9f} | {100 * (pd - CURRENT) / (HISTORICAL - CURRENT):.2f}% |"
    )
pairs = [
    (
        "descriptor + teacher",
        "I_descriptor_teacher",
        "descriptor_exact",
        "teacher_archived",
    ),
    (
        "teacher + memory",
        "I_teacher_memory",
        "teacher_archived",
        "memory_whiten_smooth",
    ),
    (
        "descriptor + scorer",
        "I_descriptor_scorer",
        "descriptor_exact",
        "scorer_historical",
    ),
    (
        "similarity + scorer",
        "I_similarity_scorer",
        "family_similarity_exact",
        "scorer_historical",
    ),
    (
        "memory + readout",
        "I_memory_readout",
        "memory_whiten_smooth",
        "current_historical_readout",
    ),
    (
        "descriptor + readout",
        "I_descriptor_readout",
        "descriptor_exact",
        "current_historical_readout",
    ),
]
lines += [
    "",
    "## Measured interactions",
    "",
    "Difference-in-differences = joint − first single − second single + CURRENT. This quantifies non-additivity.",
    "",
    "| Interaction | Joint HOLD | HOLD difference-in-differences |",
    "|---|---:|---:|",
]
for label, j, a, b in pairs:
    joint, ra, rb = get(j), get(a), get(b)
    if joint and ra and rb:
        d = (
            joint["step03_hold_PD"]
            - ra["step03_hold_PD"]
            - rb["step03_hold_PD"]
            + CURRENT
        )
        lines.append(f"| {label} | {joint['step03_hold_PD']:.9f} | {d:+.9f} |")
lines += [
    "",
    "## Declared cumulative restoration path",
    "",
    "Component order was committed before cumulative HOLD. Duration/RNG rows below use the predeclared historical epoch-96 endpoint; these diagnostic checkpoints are not promoted when TUNE selects another epoch. All TUNE-selected results are in the main table. An archived-state bridge is a residual, not a causal attribution.",
    "",
    "| Added component, conditional on preceding row | HOLD | Conditional Δ | Nominal gap recovered |",
    "|---|---:|---:|---:|",
    f"| Frozen CURRENT | {CURRENT:.9f} | — | 0.00% |",
]
path = [
    ("Archived descriptor", "C01_descriptor", 16),
    ("Training scorer", "C02_training_scorer", 16),
    ("Correlation weight 0", "C03_corr_weight", 16),
    ("Identity MSE", "C04_identity_MSE", 16),
    ("Teacher keys", "C05_teacher", 16),
    ("Response basis / inference values", "C06_response_basis", 16),
    ("Training memory transform", "C07_training_memory", 16),
    ("Inference memory transform", "C08_inference_memory", 16),
    ("Inference scorer", "C09_inference_scorer", 16),
    ("Similarity representation", "C10_similarity", 16),
    ("Fixed historical duration 96", "C11_duration", 96),
    ("Batch seed offset", "C12_batch_seed", 96),
    ("Unused RNG draws", "C13_batch_draws", 96),
    ("Numerical objective order", "C14_numerical_order", 96),
    ("Actual historical training target", "C15_training_targets", 96),
    ("Original training row order", "C16_batch_row_order", 96),
    ("Historical memory arithmetic", "C17_memory_numerics", 96),
    ("Historical memory key normalization", "C18_memory_key_normalization", 96),
    ("NumPy1.26 memory arithmetic (measured no-op)", "runtime_old_numpy_memory", 96),
    ("PyTorch2.10 / CUDA12.9 runtime", "runtime_old_torch_cuda", 96),
    (
        "Exact archived selected state: unresolved residual bridge",
        "C15_archived_selected_state",
        None,
    ),
    ("Historical readout on common FIT truth", "C16_common_FIT_readout", None),
    ("Native historical control-shift route", "C17_native_shift_route", None),
    ("Historical FIT readout target", "C18_native_FIT_truth", None),
    ("Historical evaluation truth", "C19_historical_evaluation", None),
]
previous = CURRENT
for label, name, epoch in path:
    r = get(name, epoch)
    if r:
        pd = r["step03_hold_PD"]
        lines.append(
            f"| {label} | {pd:.9f} | {pd - previous:+.9f} | {100 * (pd - CURRENT) / (HISTORICAL - CURRENT):.2f}% |"
        )
        previous = pd
lines += [
    "",
    "## Strict TUNE-selected three-seed confirmation",
    "",
    "Selection was committed before confirmation. Only training scorer changes: T=0.06, family weight=0. Inference remains current 0.2/4; current descriptors, teacher, memory, decoder, shift, loss and epoch 16 remain fixed. Historical RNG bugs and archived inputs are excluded.",
    "",
    "| Seed | CURRENT HOLD | Candidate HOLD | Paired Δ HOLD | Candidate TUNE |",
    "|---|---:|---:|---:|---:|",
]
baseholds = {123460: CURRENT, 123461: 0.5736351177612425, 123462: 0.5757164993304604}
candidates = [r for r in rows if r["panel"] == "final_seed_panel"]
for r in candidates:
    seed = r["seed"]
    pd = r["step03_hold_PD"]
    lines.append(
        f"| {seed} | {baseholds[seed]:.9f} | {pd:.9f} | {pd - baseholds[seed]:+.9f} | {r['tune_PD']:.9f} |"
    )
if candidates:
    mean = sum(r["step03_hold_PD"] for r in candidates) / len(candidates)
    bm = sum(baseholds.values()) / 3
    lines += [
        "",
        f"Mean HOLD **{mean:.9f}** vs CURRENT **{bm:.9f}**, change **{mean - bm:+.9f}**. Canonical recovery is 1.62%; mean recovery is 0.29% of the nominal gap. This is small and seed-sensitive.",
    ]
lines += [
    "",
    "## Provenance and diagnostics",
    "",
    "[ALL_ARMS.json](ALL_ARMS.json) retains source commits, training/evaluation Actions runs, Viper references, input/checkpoint/HOLD prediction hashes, TUNE selection and legality, FIT/TUNE coefficient correlations, alignment, learned-query and fixed-family collapse, query-only HOLD, entropy/effective support, concentration and response/family logit contributions. Readout arms inherit unchanged Step02 diagnostics with explicit source receipts. Missing TUNE teacher keys are labeled.",
    "",
    "Baseline stable rank 20.415960 and pair cosine 0.017576 refer to fixed Family64. Learned queries have rank 6.941823 and pair cosine 0.167390. Canonical query-only HOLD is 0.535505839; 0.534435317 is the three-seed mean.",
    "",
    "The strict candidate crossed seed/perturbation bootstrap 95% interval is [-0.000654686,+0.000795892]; it includes zero. This is descriptive and omits model-selection uncertainty.",
    "",
    "See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for dispatch, restoration, contracts and remaining equivalence limits.",
    "",
    "| Panel | Actions run | ViperCloud revision | Verified cloud files |",
    "|---|---|---|---|",
]
for r in runs:
    c = r["cloud"] or {}
    run = r["run"]
    lines.append(
        f"| {r['panel']} | [{run}](https://github.com/pvd232/rico-rebuild/actions/runs/{run}) | {c.get('snapshot', {}).get('revision', 'not published')} | {c.get('files', '—')} |"
    )
(ROOT / "RESULTS.md").write_text("\n".join(lines) + "\n")
print("Recorded", len(rows), "completed arms/checkpoints")
